"""Matched fit-only prediction of normalized local-profile displacement labels."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy import ndimage
import diagnose_transport_prediction as predictor
import diagnose_profile_alignment as profile
from diagnose_transport_cap import raw_sum_output
from diagnose_linear_capacity import design_rows, solve_system, SAMPLE_PER_SIDE, RIDGE
from diagnose_edge_position import summarize
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

ARMS = ['B0', 'control07', 'baseline_target', 'profile_target']


def dependencies(a):
    return {key: sha(path) for key, path in {
        'implementation': Path(__file__), 'trial_protocol': a.trial/'PROTOCOL.json',
        'control': a.trial/'B3_boundary_seed20260920/head.pt', 'predictor': Path(predictor.__file__),
        'normal_helper': Path(__file__).with_name('diagnose_edge_position.py'),
        'linear_helper': Path(__file__).with_name('diagnose_linear_capacity.py'),
        'cap_helper': Path(__file__).with_name('diagnose_transport_cap.py'),
        'profile_helper': Path(profile.__file__),
        'profile_oracle_protocol': a.profile/'PROTOCOL.json',
        'profile_oracle_result': a.profile/'RESULT.json',
        'baseline_diagnostic_protocol': a.transport/'PROTOCOL.json',
        'baseline_diagnostic_weights': a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt'}.items()}


def register(a):
    private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    old = json.loads((a.transport/'PROTOCOL.json').read_text())
    if old['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Control scope mismatch')
    oracle = json.loads((a.profile/'PROTOCOL.json').read_text())
    evidence = json.loads((a.profile/'RESULT.json').read_text())
    if (oracle['hashes']['trial'] != sha(a.trial/'PROTOCOL.json')
            or oracle['hashes']['implementation'] != sha(Path(profile.__file__))
            or evidence['protocol_sha256'] != sha(a.profile/'PROTOCOL.json')
            or evidence['protection_and_cap'] != 'PASS'):
        raise RuntimeError('Profile oracle identity mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_MATCHED_PROFILE_TRANSPORT',
        'hashes': dependencies(a), 'fit_solve': spec['splits']['fit'][::2], 'fit_check': spec['splits']['fit'][1::2],
        'seed': 20260921, 'ridge': RIDGE, 'sample_per_side_per_branch_per_source': SAMPLE_PER_SIDE,
        'arms': ARMS, 'generated_variant': 0, 'optimizer_updates': 0,
        'target_baseline': 'Existing (source-B0)*normal_derivative/(derivative^2+0.01^2), clipped +/-1.',
        'target_profile': 'Exactly the registered five-point normalized profile alignment oracle, fixed0/+-0.5/+-1 shifts, RMS>0.01 and score tolerance1e-6; uninformative or tied points have zero shift. No evaluation contour enters labels.',
        'matched': 'Identical16fit sources, paired/generated variant0, same sampled2048 voxels/side,25channel3cubed design, original strength^2*(B0 derivative^2+0.01^2) weights and fixed ridge. Only displacement label differs. Both predict into same fixed repair07 intensity plus raw-sum tanh cap.',
        'limits': 'Adaptive fit diagnosis, not candidate. Control07 sawall32fit sources; both labels use source MRI in solve only. Held-out predictions receive features, gate and derived geometry, never source MRI intensities or profiles. Positive-affine normalization is a descriptor, not expert anatomy. No tune/audit, metric-derived targets, hyperparameter search, diversity screen or model promotion.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope mismatch')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    cp = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(cp)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(cp) != json.loads((cp.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']: raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rng = np.random.default_rng(reg['seed']); grams = [np.zeros((676, 676), np.float64) for _ in range(2)]
    crosses = {arm: [np.zeros(676, np.float64) for _ in range(2)] for arm in ARMS[2:]}
    sums = [0., 0.]; counts = [0, 0]
    def decoded_inputs(feature, gate, envelope):
        f = feature[None].cuda(); base = torch.tanh(model.base(f))[0, 0].cpu().numpy()
        raw = model.delta(torch.cat([f, gate], 1))
        intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])[0, 0].cpu().numpy()
        extras, normal, derivative = predictor.geometry_inputs(base, envelope)
        return f, base, intensity, extras, normal, derivative
    with torch.no_grad():
        for n, source in enumerate(reg['fit_solve'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gn = gate[0, 0].cpu().numpy()
            target = item['target'][0].numpy(); envelope = item['envelope'].numpy().astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for feature in [item['features'], gen['features'][0]]:
                _, base, _, _, normal, derivative = decoded_inputs(feature, gate, envelope)
                labels = {'baseline_target': predictor.displacement_label(base, target, derivative),
                          'profile_target': profile.profile_displacement(base, target, normal, gn != 0)[0]}
                for side in (0, 1):
                    coords = np.argwhere(gn > 0 if side == 0 else gn < 0); size = min(len(coords), SAMPLE_PER_SIDE)
                    coords = coords[rng.choice(len(coords), size, replace=False)]; ix = tuple(coords.T)
                    x = design_rows(feature.numpy(), gn, coords)
                    strength = abs(gn[ix]).astype(np.float64)*np.sqrt(derivative[ix].astype(np.float64)**2+.01**2)
                    x = x*strength[:, None]; grams[side] += x.T@x
                    for arm, label in labels.items(): crosses[arm][side] += x.T@(label[ix].astype(np.float64)*strength)
                    sums[side] += float((strength**2).sum()); counts[side] += size
            print(f'PROFILE TRANSPORT SOLVE {n}/16', flush=True)
    weights = {}; residuals = {}
    for arm, crossing in crosses.items():
        solutions = [solve_system(grams[side], crossing[side], sums[side]) for side in (0, 1)]
        weights[arm] = np.stack([x[0] for x in solutions]); residuals[arm] = [x[1] for x in solutions]
    previous = torch_read(a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if previous['protocol_sha256'] != sha(a.transport/'PROTOCOL.json'): raise RuntimeError('Old weights identity mismatch')
    difference = float(abs(weights['baseline_target']-previous['weights']['linear_transport']).max())
    if difference > 1e-7: raise RuntimeError(f'Baseline solve did not reproduce: {difference}')
    torch.save({'status': 'FIT_DIAGNOSTIC_NOT_CANDIDATE', 'weights': weights, 'protocol_sha256': sha(a.out/'PROTOCOL.json')}, a.out/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    rows = {kind: {arm: [] for arm in ARMS} for kind in ['paired', 'generated']}
    with torch.no_grad():
        for n, source in enumerate(reg['fit_check'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gn = gate[0, 0].cpu().numpy(); strength = abs(gn)
            target = item['target'][0].numpy(); envelope = item['envelope'].numpy().astype(bool)
            lesion = item['lesion'][0].numpy().astype(bool); boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            ref, _ = otsu_contour(target); rs = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f, base, intensity, extras, normal, derivative = decoded_inputs(feature, gate, envelope)
                images = {'B0': base, 'control07': model(f, gate)[0, 0].cpu().numpy()}
                for arm, beta in weights.items():
                    displacement = predictor.predict_displacement(f, gate, extras, beta)
                    sampled = ndimage.map_coordinates(base, np.indices(base.shape, dtype=np.float32)+normal*displacement, order=1, mode='nearest', prefilter=False)
                    images[arm] = raw_sum_output(base, intensity, sampled-base, strength, 'tanh')
                values = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[strength == 0], base[strength == 0]) or np.max(abs(array-base)-.15*strength) > 1e-6: raise RuntimeError('Protection/cap/finite failed')
                    contour, _ = otsu_contour(array)
                    values[arm] = {'boundary_l1': float(abs(array-target)[boundary].mean()),
                        'outer_l1': float(abs(array-target)[outer].mean()), 'asd': compare_contours(contour, ref)['independent_asd_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-rs.mean()))}
                for arm, value in values.items():
                    row = dict(value)
                    for reference in ['B0', 'control07']:
                        row.update({k+'_ratio_vs_'+reference: v/max(values[reference][k], 1e-8) for k, v in value.items()})
                    rows[kind][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['fit_check'][:n], 'metrics': rows})
            print(f'PROFILE TRANSPORT CHECK {n}/16', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_MATCHED_PROFILE_TRANSPORT', 'n_fit_solve': 16, 'n_fit_check': 16,
        'optimizer_updates': 0, 'samples_per_side': counts, 'baseline_weights_maxabs_difference': difference,
        'solve_relative_residuals': residuals,
        'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'protection_and_cap': 'PASS', 'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'transport', 'profile', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
