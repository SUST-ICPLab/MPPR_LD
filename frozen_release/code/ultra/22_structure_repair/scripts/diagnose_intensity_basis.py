"""Matched fit-only ridge ablation of decoded-intensity/geometry interactions.

Both models fit exactly the same oracle targets and sampled voxels. No tune or
audit reads, optimizer training, knot search, or candidate promotion occurs.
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
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from diagnose_linear_capacity import design_rows, inverse_target, solve_system, SAMPLE_PER_SIDE, RIDGE
from diagnose_edge_position import summarize
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

KNOTS = (-.75, -.5, -.25, 0., .25, .5, .75)
EXTRA_DIM = 16


def intensity_basis(base, gate):
    """Fixed continuous linear splines, then interaction with permission strength.

    Knots are uniformly spaced over the decoder range, not contour thresholds.
    This is derived from frozen output, with no source intensity at inference.
    """
    splines = torch.cat([base]+[F.relu(base-knot) for knot in KNOTS], dim=1)
    return torch.cat([splines, splines*gate.abs()], dim=1)


def augmented_rows(linear_rows, extras):
    return np.concatenate([linear_rows[:, :-1], extras.astype(np.float64), linear_rows[:, -1:]], axis=1)


def predict_raw(feature, gate, base, weights):
    dim = weights.shape[1]
    kernel = torch.as_tensor(weights[:, :675].reshape(2, 25, 3, 3, 3), device=feature.device, dtype=feature.dtype)
    bias = torch.as_tensor(weights[:, -1], device=feature.device, dtype=feature.dtype)
    raw = F.conv3d(torch.cat([feature, gate], 1), kernel, bias, padding=1)
    if dim == 676+EXTRA_DIM:
        extra = torch.as_tensor(weights[:, 675:-1, None, None, None], device=feature.device, dtype=feature.dtype)
        raw = raw+F.conv3d(intensity_basis(base, gate), extra)
    elif dim != 676:
        raise RuntimeError('Unknown analytic design')
    return raw


def decode_raw(raw, base, gate):
    selected = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])
    return torch.where(gate != 0, (base+gate.abs()*.15*torch.tanh(selected/.15)).clamp(-1, 1), base)


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False); separated.install(a.trial); spec = protocol(a.trial)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_MATCHED_INTENSITY_BASIS_DIAGNOSIS',
        'implementation_sha256': sha(Path(__file__)),
        'linear_helper_sha256': sha(Path(__file__).with_name('diagnose_linear_capacity.py')),
        'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'fit_solve': spec['splits']['fit'][::2], 'fit_check': spec['splits']['fit'][1::2],
        'seed': 20260921, 'generated_variant': 0, 'samples_per_side_per_branch_per_source': SAMPLE_PER_SIDE,
        'ridge': RIDGE, 'knots': list(KNOTS), 'optimizer_updates': 0,
        'models': ['B0', 'repair07', 'matched_linear', 'intensity_basis'],
        'designs': {'matched_linear': 676, 'intensity_basis': 676+EXTRA_DIM},
        'targets': 'Same finite inverse-tanh source residual target as earlier linear diagnostic; squared gate weighting, RMS feature scaling, unpenalized intercept.',
        'selection': 'One prespecified equally spaced basis and ridge; paired/generated samples identical between analytic models; evaluate all sixteen odd-position fit sources.',
        'limits': 'Oracle targets include editable inner texture. Not a repair candidate or anatomical proof. Analytic arms matched in sources/targets/samples; repair07 already trained on all32 and is descriptive only. No global capacity bound.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or reg['linear_helper_sha256'] != sha(Path(__file__).with_name('diagnose_linear_capacity.py')):
        raise RuntimeError('Registration changed')
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope changed')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rng = np.random.default_rng(reg['seed'])
    grams = {arm: [np.zeros((dim, dim), np.float64) for _ in range(2)] for arm, dim in reg['designs'].items()}
    cross = {arm: [np.zeros(dim, np.float64) for _ in range(2)] for arm, dim in reg['designs'].items()}
    sums = [0., 0.]; counts = [0, 0]
    with torch.no_grad():
        for n, source in enumerate(reg['fit_solve'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gate_np = gate[0, 0].cpu().numpy()
            target = item['target'][0].numpy(); gen = generated.generated_item(a, spec, source, records)
            for feature in [item['features'], gen['features'][0]]:
                base = torch.tanh(model.base(feature[None].cuda())); extra = intensity_basis(base, gate)[0].cpu().numpy()
                response = inverse_target(target, base[0, 0].cpu().numpy(), gate_np)
                for side in (0, 1):
                    coords = np.argwhere(gate_np > 0 if side == 0 else gate_np < 0)
                    size = min(len(coords), SAMPLE_PER_SIDE); coords = coords[rng.choice(len(coords), size, replace=False)]
                    ix = tuple(coords.T); x = design_rows(feature.numpy(), gate_np, coords)
                    designs = {'matched_linear': x, 'intensity_basis': augmented_rows(x, extra[:, ix[0], ix[1], ix[2]].T)}
                    strength = abs(gate_np[ix]).astype(np.float64); y = response[ix].astype(np.float64)*strength
                    for arm, design in designs.items():
                        design = design*strength[:, None]
                        grams[arm][side] += design.T@design; cross[arm][side] += design.T@y
                    sums[side] += float((strength**2).sum()); counts[side] += size
            print(f'INTENSITY BASIS SOLVE {n}/16', flush=True)
    weights = {}; residuals = {}
    for arm in grams:
        solved = [solve_system(grams[arm][side], cross[arm][side], sums[side]) for side in (0, 1)]
        weights[arm] = np.stack([x[0] for x in solved]); residuals[arm] = [x[1] for x in solved]
    torch.save({'status': 'FIT_ONLY_DIAGNOSTIC_NOT_CANDIDATE', 'weights': weights,
                'protocol_sha256': sha(a.out/'PROTOCOL.json')}, a.out/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    rows = {kind: {arm: [] for arm in reg['models']} for kind in ['paired', 'generated']}
    with torch.no_grad():
        for n, source in enumerate(reg['fit_check'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gate_np = gate[0, 0].cpu().numpy()
            target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            ref, _ = otsu_contour(target); rs = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(model.base(f))
                images = {'B0': base, 'repair07': model(f, gate)}
                images.update({arm: decode_raw(predict_raw(f, gate, base, w), base, gate) for arm, w in weights.items()})
                bvalues = None
                for arm, tensor in images.items():
                    if not torch.equal(tensor[gate == 0], base[gate == 0]) or float((abs(tensor-base)-.15*gate.abs()).max()) > 1e-6:
                        raise RuntimeError('Protection or cap failed')
                    array = tensor[0, 0].cpu().numpy(); contour, _ = otsu_contour(array)
                    values = {'boundary_l1': float(abs(array-target)[item['boundary'][0].numpy().astype(bool)].mean()),
                        'outer_l1': float(abs(array-target)[item['outer_band'].numpy().astype(bool)].mean()),
                        'asd': compare_contours(contour, ref)['independent_asd_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-rs.mean()))}
                    if arm == 'B0': bvalues = values.copy()
                    values.update({k+'_ratio_vs_B0': v/max(bvalues[k], 1e-8) for k, v in values.copy().items()})
                    rows[kind][arm].append(values)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['fit_check'][:n], 'metrics': rows})
            print(f'INTENSITY BASIS CHECK {n}/16', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_MATCHED_INTENSITY_BASIS_DIAGNOSTIC',
        'n_fit_solve':16, 'n_fit_check':16, 'samples_per_side':counts, 'optimizer_updates':0,
        'solve_relative_residuals':residuals,
        'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
