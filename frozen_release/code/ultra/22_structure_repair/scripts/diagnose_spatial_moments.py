"""Fit-only probe of information lost by same-side residual means.

No adapter optimization or tune/audit access. A fixed image-space gradient step
uses source intensities and is an oracle diagnostic, never a deployable model.
The independent contour operator is only used AFTER forming all probe images.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import torch.nn.functional as F
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, roi_mean
from server_diagnosis import dump, sha, build_anatomical_support
from independent_boundary_metrics import otsu_contour, compare_contours
from diagnose_edge_position import FIT_INDICES, summarize


def offset_average(x, kernel, axis):
    """Local E[(offset/radius)*x], with the same replicate padding as means."""
    radius = kernel//2
    coordinate = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)/radius
    shape = [1, 1, 1]; shape[axis] = kernel
    weight = coordinate.reshape(shape).expand(kernel, kernel, kernel)/(kernel**3)
    return F.conv3d(F.pad(x, (radius,)*6, mode='replicate'), weight[None, None])


def same_side_moments(prediction, target, boundary, gate):
    """Conditional first residual moments; constant side errors cancel exactly.

    Subtract E[offset|side] E[residual|side] so truncation at a boundary does not
    turn a uniform intensity error into a false spatial slope. No contour or
    threshold is used. Terms average equally across widths and spatial axes.
    """
    region = boundary*(gate != 0).to(prediction.dtype)
    denominator = region.sum().clamp_min(1.)
    terms = []
    for kernel in (3, 5):
        for axis in (0, 1, 2):
            term = prediction.sum()*0
            for side in (gate > 0, gate < 0):
                mask = side.to(prediction.dtype)
                mass = generated.local_average(mask, kernel).clamp_min(1e-8)
                residual = (prediction-target)*mask
                mean = generated.local_average(residual, kernel)/mass
                moment = offset_average(residual, kernel, axis)/mass
                moment = moment-offset_average(mask, kernel, axis)/mass*mean
                term = term+(moment.abs()*region*mask).sum()/denominator
            terms.append(term)
    return sum(terms)/len(terms)


def projected_probe(prediction, baseline, gate, gradient):
    """One fixed normalized step; original permission, protection and cap held."""
    editable = gate != 0
    scale = gradient[editable].abs().mean().clamp_min(1e-12)
    step = -.01*gate.abs()*(gradient/scale).clamp(-2, 2)
    delta = (prediction+step-baseline).clamp(-.15*gate.abs(), .15*gate.abs())
    return torch.where(editable, (baseline+delta).clamp(-1, 1), baseline)


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False); separated.install(a.trial)
    spec = protocol(a.trial)
    dump(a.out/'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_FIT_SPATIAL_MOMENT_DIAGNOSTIC',
        'implementation_sha256': sha(Path(__file__)),
        'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES],
        'generated_variant': 0, 'optimizer_updates': 0,
        'arms': ['B0', 'repair07', 'mean_probe', 'mean_plus_moment_probe'],
        'probe': 'One image-space step from repair07 with each objective gradient normalized by its editable mean absolute value, clipped +/-2 and multiplied by -0.01*gate strength; cumulative baseline cap remains 0.15*strength.',
        'objectives': {'mean_probe': 'editable outer L1 + same-side normalized local residual mean L1',
            'mean_plus_moment_probe': 'mean_probe + 1.0 same-side centered first residual moment L1, averaged over widths 3/5 and three axes'},
        'limits': 'Source-intensity oracle, eight fit sources, no predictor learning or candidate promotion. Finite-step improvement does not establish attainable model efficacy or independent anatomy. No hyperparameter selection.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Registration changed')
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources']: raise RuntimeError('Scope mismatch')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in reg['arms']} for kind in ['paired', 'generated']}
    gradients = {kind: [] for kind in rows}
    for n, source in enumerate(sources, 1):
        item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
        target = item['target'][None].float().cuda()
        outer = item['outer_band'][None, None].float().cuda(); boundary = item['boundary'][None].float().cuda()
        target_np = target[0, 0].cpu().numpy(); lesion = item['lesion'][0].numpy().astype(bool)
        ref, _ = otsu_contour(target_np); ref_support = build_anatomical_support(target_np, lesion)[0].astype(bool)
        gi = generated.generated_item(a, spec, source, records)
        for kind, feature in [('paired', item['features']), ('generated', gi['features'][0])]:
            with torch.no_grad():
                f = feature[None].cuda(); base = torch.tanh(model.base(f)); current = model(f, gate)
            prediction = current.detach().requires_grad_(True)
            background, structure = separated.separated_losses(prediction, target, outer, boundary, gate)
            moments = same_side_moments(prediction, target, boundary, gate)
            objectives = {'mean_probe': background+structure, 'mean_plus_moment_probe': background+structure+moments}
            candidates = {'B0': base, 'repair07': current}; diagnostic = {'mean_loss': float(structure.detach()), 'moment_loss': float(moments.detach())}
            for name, loss in objectives.items():
                grad = torch.autograd.grad(loss, prediction, retain_graph=True)[0]
                if not torch.isfinite(grad).all() or torch.count_nonzero(grad[gate != 0]) == 0:
                    raise RuntimeError('Invalid diagnostic gradient')
                if torch.count_nonzero(grad[gate == 0]): raise RuntimeError('Loss reached protection')
                candidates[name] = projected_probe(current, base, gate, grad).detach()
                desired = target-current; editable = gate != 0
                diagnostic[name+'_descent_opposes_residual_fraction'] = float(((grad*desired)[editable] > 0).float().mean())
            # Evaluate only after every image is fixed; contour never feeds loss.
            baseline_values = None
            for arm, tensor in candidates.items():
                if not torch.equal(tensor[gate == 0], base[gate == 0]) or float((abs(tensor-base)-.15*gate.abs()).max()) > 1e-6:
                    raise RuntimeError('Protection/cap failed')
                array = tensor[0, 0].cpu().numpy(); contour, _ = otsu_contour(array)
                values = {'boundary_l1': float(abs(array-target_np)[item['boundary'][0].numpy().astype(bool)].mean()),
                    'outer_l1': float(abs(array-target_np)[item['outer_band'].numpy().astype(bool)].mean()),
                    'asd': compare_contours(contour, ref)['independent_asd_vox'],
                    'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-ref_support.mean()))}
                if arm == 'B0': baseline_values = values.copy()
                values.update({k+'_ratio_vs_B0': v/max(baseline_values[k], 1e-8) for k, v in values.copy().items()})
                rows[kind][arm].append(values)
            gradients[kind].append(diagnostic)
        dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows, 'gradients': gradients})
        print(f'SPATIAL MOMENTS {n}/8', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_SPATIAL_MOMENT_ORACLE_DIAGNOSTIC', 'n_fit_sources': len(sources),
        'optimizer_updates': 0, 'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'gradient_diagnostics': {kind: summarize(v) for kind, v in gradients.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
