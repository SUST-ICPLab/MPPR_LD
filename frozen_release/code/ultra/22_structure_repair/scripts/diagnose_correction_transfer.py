"""Fit-only counterfactual transfer of paired reconstruction corrections.

Paired-feature and source-intensity corrections are diagnostic oracles, not
deployable inference methods. No parameter optimization or tune/audit reads.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from server_diagnosis import dump, sha, upsample_blocks, build_anatomical_support
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from repair_gated_trial import setup, base_model, cache_item
from repair_sideaware_trial import signed_gate
from repair_geometry_trial import GeometryAdapter
from independent_boundary_metrics import otsu_contour, compare_contours
from diagnose_edge_position import FIT_INDICES, summarize


def apply_bounded_delta(base, delta, strength):
    correction = np.clip(delta, -.15*strength, .15*strength)
    changed = np.clip(base+correction, -1., 1.)
    return np.where(strength > 0, changed, base).astype(np.float32)


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False)
    spec = protocol(a.trial)
    dump(a.out/'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_COUNTERFACTUAL_TRANSFER_COMPUTATION',
        'implementation_sha256': sha(Path(__file__)),
        'helper_sha256': sha(Path(__file__).with_name('diagnose_edge_position.py')),
        'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES],
        'arms': ['B0', 'native_geometry', 'paired_predicted_delta', 'paired_true_residual', 'generated_true_residual'],
        'definitions': {
            'paired_predicted_delta': 'Apply adapter(AE paired features)-AE paired output to generated baseline, same gate/cap.',
            'paired_true_residual': 'Apply source MRI-AE paired output to generated baseline, same gate/cap.',
            'generated_true_residual': 'Apply source MRI-generated baseline, same gate/cap; nondeployable intensity oracle.'},
        'scope': 'Same eight fixed fit sources; one conditioned variant; no optimization, tune/audit image reads, or candidate selection.',
        'limits': 'Paired features and source MRI are extra oracle information. Results do not establish a deployable solution or unique causal decomposition; native automatic contour is not anatomical truth.'})


def run(a):
    setup(); private_path(a.out)
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['helper_sha256'] != sha(Path(__file__).with_name('diagnose_edge_position.py')):
        raise RuntimeError('Diagnostic implementation changed')
    if reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Trial changed')
    spec = protocol(a.trial)
    if sha(Path(__file__).with_name('repair_geometry_trial.py')) != spec['geometry_implementation_sha256']:
        raise RuntimeError('Geometry implementation changed')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources']: raise RuntimeError('Source scope mismatch')
    ae = base_model(a); model = GeometryAdapter(tail_model(ae)).eval()
    checkpoint = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(checkpoint)
    done = json.loads((checkpoint.parent/'TRAIN_COMPLETE.json').read_text())
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(checkpoint) != done['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state'])
    base = a.asset_root/'code/ultra'
    gp = base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    complete = json.loads((a.trial/'evaluation_tune_seed20260920/COMPLETE.json').read_text())
    if sha(gp) != complete['generated_payload_sha256']: raise RuntimeError('Generated asset mismatch')
    g = torch_read(gp)
    if g['test_used'] is not False or any(m['split'] != 'train' for m in g['metadata']): raise RuntimeError('Generated scope violation')
    lookup = {str(m['subject_id']): i for i, m in enumerate(g['metadata'])}
    lp = base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(lp) != spec['hashes']['latent']: raise RuntimeError('Latent asset mismatch')
    p = torch_read(lp)
    mean = torch.as_tensor(p['normalization']['parent']['channel_mean'], device='cuda').view(1, 2, 1, 1, 1)
    std = torch.as_tensor(p['normalization']['parent']['channel_std'], device='cuda').view(1, 2, 1, 1, 1); del p
    rows = {arm: [] for arm in reg['arms']}
    with torch.no_grad():
        for n, source in enumerate(sources, 1):
            item = cache_item(spec, source, 'fit'); gate = signed_gate(item)
            strength = gate[0, 0].abs().cpu().numpy(); protected = strength == 0
            target = item['target'][0].numpy(); ref, _ = otsu_contour(target)
            lesion = item['lesion'][0].numpy().astype(bool); boundary = item['boundary'][0].numpy().astype(bool)
            outer = item['outer_band'].numpy().astype(bool)
            ref_support = build_anatomical_support(target, lesion)[0].astype(bool)
            f = item['features'][None].cuda()
            paired = torch.tanh(ae.decoder[-2](f))[0, 0].cpu().numpy()
            paired_changed = model(f, gate)[0, 0].cpu().numpy()
            i = lookup[source]
            latent = (upsample_blocks(g['lesion_generated_low'][i, 0:1])+g['lesion_generated_residual'][i, 0:1]).cuda()*std+mean
            gf = ae.decoder[:-2](ae.conv_decode(latent))
            b = torch.tanh(ae.decoder[-2](gf))[0, 0].cpu().numpy()
            arrays = {'B0': b, 'native_geometry': model(gf, gate)[0, 0].cpu().numpy(),
                'paired_predicted_delta': apply_bounded_delta(b, paired_changed-paired, strength),
                'paired_true_residual': apply_bounded_delta(b, target-paired, strength),
                'generated_true_residual': apply_bounded_delta(b, target-b, strength)}
            baseline = None
            for arm, array in arrays.items():
                if not np.array_equal(array[protected], b[protected]) or np.max(abs(array-b)-.15*strength) > 1e-6:
                    raise RuntimeError('Protection or cap failed')
                mask, _ = otsu_contour(array); metrics = compare_contours(mask, ref)
                support = build_anatomical_support(array, lesion)[0].astype(bool)
                values = {'asd_vox': metrics['independent_asd_vox'], 'hd95_vox': metrics['independent_hd95_vox'],
                    'boundary_l1': float(abs(array-target)[boundary].mean()),
                    'outer_absolute_error': float(abs(array-target)[outer].mean()),
                    'support_absdelta': float(abs(support.mean()-ref_support.mean()))}
                if arm == 'B0': baseline = values.copy()
                values.update({key+'_ratio': value/max(baseline[key], 1e-8) for key, value in values.copy().items()})
                rows[arm].append(values)
            dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'measurements': rows})
            print(f'CORRECTION TRANSFER {n}/{len(sources)}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_COUNTERFACTUAL_NOT_CANDIDATE',
        'n_fit_sources': len(sources), 'generated_variants_per_source': 1,
        'arms': {arm: summarize(values) for arm, values in rows.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); (register if args.mode == 'register' else run)(args)
