"""Fit-only normalized normal-profile alignment oracle, never a model candidate.

Source intensities construct diagnostic displacements. No evaluation contour is
used by alignment. All output arms share the original smooth cumulative cap.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy import ndimage
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from diagnose_edge_position import normal_field, FIT_INDICES, summarize
from diagnose_transport_cap import raw_sum_output
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

OFFSETS = (-2., -1., 0., 1., 2.)
# Prefer zero, then smaller shifts; equal-magnitude signs have a fixed order.
SHIFTS = (0., -.5, .5, -1., 1.)
MIN_RMS = .01
SCORE_TOL = 1e-6
ARMS = ['B0', 'control07', 'residual_transport_only', 'profile_transport_only',
        'control07_residual_transport', 'control07_profile_transport']


def normalized_profile(profile):
    centered = np.asarray(profile, np.float64)-np.mean(profile, axis=0)
    rms = np.sqrt(np.mean(centered**2, axis=0))
    return centered/np.maximum(rms, 1e-12), rms


def select_shifts(target_profile, base_profiles):
    """Arrays: target [offset, point], base [shift, offset, point]."""
    target_profile = np.asarray(target_profile)
    base_profiles = np.asarray(base_profiles)
    if (target_profile.ndim != 2 or target_profile.shape[0] != len(OFFSETS)
            or base_profiles.shape != (len(SHIFTS),)+target_profile.shape
            or not np.isfinite(target_profile).all() or not np.isfinite(base_profiles).all()):
        raise ValueError('Invalid profile arrays')
    target, target_rms = normalized_profile(target_profile)
    initial, initial_rms = normalized_profile(base_profiles[0])
    valid = (target_rms > MIN_RMS) & (initial_rms > MIN_RMS)
    zero_score = np.mean((initial-target)**2, axis=0)
    best = zero_score.copy()
    displacement = np.zeros(target_rms.shape, np.float32)
    for index, shift in enumerate(SHIFTS[1:], 1):
        normalized, rms = normalized_profile(base_profiles[index])
        score = np.mean((normalized-target)**2, axis=0)
        choose = valid & (rms > MIN_RMS) & (score < best-SCORE_TOL)
        displacement[choose] = shift
        best[choose] = score[choose]
    return displacement, valid, zero_score-best


def profile_displacement(base, target, normal, editable, chunk_size=65536):
    """Match along a fixed center normal, using only editable centers."""
    if (base.shape != target.shape or editable.shape != base.shape
            or normal.shape != (3,)+base.shape or not editable.any()):
        raise ValueError('Invalid alignment geometry')
    coords = np.array(np.nonzero(editable), dtype=np.float32)
    directions = normal[:, editable]
    displacement = np.zeros(base.shape, np.float32)
    selected = np.empty(coords.shape[1], np.float32)
    valid_parts = []
    improvements = []
    for start in range(0, coords.shape[1], chunk_size):
        stop = min(start+chunk_size, coords.shape[1])
        centers = coords[:, start:stop]; normals = directions[:, start:stop]
        def sample(array, offset):
            return ndimage.map_coordinates(array, centers+offset*normals,
                                          order=1, mode='nearest', prefilter=False)
        reference = np.stack([sample(target, t) for t in OFFSETS])
        # Half-voxel positions repeat across profiles; sample each only once.
        samples = {t: sample(base, t) for t in sorted({o+s for o in OFFSETS for s in SHIFTS})}
        profiles = np.stack([np.stack([samples[o+s] for o in OFFSETS]) for s in SHIFTS])
        shifts, valid, gain = select_shifts(reference, profiles)
        selected[start:stop] = shifts
        valid_parts.append(valid); improvements.append(gain)
    displacement[editable] = selected
    valid = np.concatenate(valid_parts); gain = np.concatenate(improvements)
    details = {'informative_fraction': float(valid.mean()),
               'nonzero_fraction': float((selected != 0).mean()),
               'positive_fraction': float((selected > 0).mean()),
               'displacement_absmean': float(abs(selected).mean()),
               'normalized_score_improvement_mean': float(gain.mean())}
    return displacement, details


def warp_difference(base, normal, displacement):
    grid = np.indices(base.shape, dtype=np.float32)
    return ndimage.map_coordinates(base, grid+normal*displacement,
                                  order=1, mode='nearest', prefilter=False)-base


def hashes(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
             'normal_helper': Path(__file__).with_name('diagnose_edge_position.py'),
             'cap_helper': Path(__file__).with_name('diagnose_transport_cap.py'),
             'evaluation': Path(__file__).with_name('independent_boundary_metrics.py'),
             'control_head': a.trial/'B3_boundary_seed20260920/head.pt'}
    return {k: sha(v) for k, v in paths.items()}


def register(a):
    private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_PROFILE_ALIGNMENT_ORACLE', 'hashes': hashes(a),
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES], 'generated_variant': 0,
        'arms': ARMS, 'optimizer_updates': 0, 'offsets': OFFSETS, 'shifts_tie_order': SHIFTS,
        'min_profile_rms': MIN_RMS, 'score_tolerance': SCORE_TOL,
        'alignment': 'At each editable center, sample five source and shifted B0 values along the fixed center support normal. Subtract each profile mean and divide by RMS; choose smallest normalized squared difference. Target and zero-shift B0 RMS must exceed0.01; candidate RMS must exceed0.01. Ties within1e-6 keep earlier shift. No smoothing, fit, metric feedback or parameter search.',
        'residual_benchmark': 'Original source-B0 times B0 normal half-voxel derivative divided by derivative squared plus0.01 squared, clipped +/-1 voxel.',
        'composition': 'All arms: B0 + abs(original signed gate)*0.15*tanh((repair07 raw intensity if present + original B0 warp difference if present)/0.15), clipped[-1,1]; exact original protected voxels.',
        'limits': 'Both displacement methods use source MRI at evaluation and are diagnostic oracles, not deployable models or success evidence. Fixed eight fit sources, no tune/audit or expert contours. Single generated variant cannot establish diversity, condition response or generalization. Evaluation contour is scoring-only.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != hashes(a) or (a.out/'RESULT.json').exists():
        raise RuntimeError('Registration changed or existing result')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources'] or reg['arms'] != ARMS: raise RuntimeError('Scope changed')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)).eval(); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if (ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']):
        raise RuntimeError('Control identity changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in ARMS} for kind in ['paired', 'generated']}
    details = {kind: [] for kind in rows}
    with torch.no_grad():
        for n, source in enumerate(sources, 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
            strength = gate[0, 0].abs().cpu().numpy(); editable = strength > 0
            target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            envelope = item['envelope'].numpy().astype(bool); normal = normal_field(envelope)
            boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            interior = item['interior'][0].numpy().astype(bool)
            ref, _ = otsu_contour(target); rs = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(model.base(f))[0, 0].cpu().numpy()
                control = model(f, gate)[0, 0].cpu().numpy()
                raw = model.delta(torch.cat([f, gate], 1))
                intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])[0, 0].cpu().numpy()
                if np.max(abs(control-raw_sum_output(base, intensity, np.zeros_like(base), strength, 'tanh'))) > 2e-7:
                    raise RuntimeError('Control decomposition mismatch')
                derivative = warp_difference(base, normal, .5)-warp_difference(base, normal, -.5)
                residual = np.clip((target-base)*derivative/(derivative**2+.01**2), -1, 1)
                profile, detail = profile_displacement(base, target, normal, editable)
                detail['residual_displacement_absmean'] = float(abs(residual[editable]).mean())
                detail['profile_residual_sign_agreement_editable'] = float(np.mean(
                    np.sign(profile[editable]) == np.sign(residual[editable])))
                details[kind].append(detail)
                residual_delta = warp_difference(base, normal, residual)
                profile_delta = warp_difference(base, normal, profile)
                images = {'B0': base, 'control07': control,
                    'residual_transport_only': raw_sum_output(base, 0., residual_delta, strength, 'tanh'),
                    'profile_transport_only': raw_sum_output(base, 0., profile_delta, strength, 'tanh'),
                    'control07_residual_transport': raw_sum_output(base, intensity, residual_delta, strength, 'tanh'),
                    'control07_profile_transport': raw_sum_output(base, intensity, profile_delta, strength, 'tanh')}
                metrics = {}
                for arm, array in images.items():
                    if (not np.isfinite(array).all() or not np.array_equal(array[~editable], base[~editable])
                            or np.max(abs(array-base)-.15*strength) > 1e-6):
                        raise RuntimeError('Protection/cap/finite failed')
                    contour, _ = otsu_contour(array); geometry = compare_contours(contour, ref)
                    metrics[arm] = {'global_l1': float(abs(array-target).mean()),
                        'lesion_l1': float(abs(array-target)[lesion].sum()/max(int(lesion.sum()), 1)),
                        'interior_l1': float(abs(array-target)[interior].sum()/max(int(interior.sum()), 1)),
                        'boundary_l1': float(abs(array-target)[boundary].mean()),
                        'outer_l1': float(abs(array-target)[outer].mean()),
                        'asd': geometry['independent_asd_vox'], 'hd95': geometry['independent_hd95_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-rs.mean()))}
                for arm, values in metrics.items():
                    row = dict(values)
                    for ref_arm in ['B0', 'control07']:
                        row.update({k+'_ratio_vs_'+ref_arm: v/max(metrics[ref_arm][k], 1e-8) for k, v in values.items()})
                    rows[kind][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows, 'details': details})
            print(f'PROFILE ALIGNMENT {n}/{len(sources)}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_PROFILE_ALIGNMENT_ORACLE', 'n_fit_sources': len(sources),
        'optimizer_updates': 0, 'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'details': {kind: summarize(v) for kind, v in details.items()}, 'protection_and_cap': 'PASS',
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); (register if args.mode == 'register' else run)(args)
