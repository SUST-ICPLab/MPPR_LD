"""Fit-only shared versus branch-specific displacement regression diagnostic.

Separating paired/generated mappings doubles coefficients. This tests a possible
shared-mapping compromise; it is neither a fair capacity comparison nor a new
deployment contract. Source intensities enter labels and scoring only.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy import ndimage
import diagnose_transport_prediction as predictor
from diagnose_transport_cap import raw_sum_output
from diagnose_transport_fit import fit_statistics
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

KINDS = ['paired', 'generated']
ARMS = ['B0', 'control07', 'pooled_transport', 'matched_branch_transport', 'swapped_branch_transport']


def empty_system(dim=676):
    return {'gram': [np.zeros((dim, dim), np.float64) for _ in range(2)],
            'cross': [np.zeros(dim, np.float64) for _ in range(2)],
            'label_square': [0., 0.], 'weight_sum': [0., 0.], 'count': [0, 0]}


def accumulate(systems, side, design, label, strength):
    """Compute a batch once, add identical moments to pooled and own branch."""
    x = design*strength[:, None]; y = label*strength
    gram = x.T@x; cross = x.T@y
    for system in systems:
        system['gram'][side] += gram; system['cross'][side] += cross
        system['label_square'][side] += float(y@y)
        system['weight_sum'][side] += float((strength**2).sum())
        system['count'][side] += len(label)


def solve_models(systems):
    weights = {}; residuals = {}
    for name, system in systems.items():
        solutions = [solve_system(system['gram'][side], system['cross'][side], system['weight_sum'][side])
                     for side in (0, 1)]
        weights[name] = np.stack([v[0] for v in solutions]); residuals[name] = [v[1] for v in solutions]
    return weights, residuals


def moment_mse(system, beta):
    """Unclipped linear training MSE; separate from clipped held-out metrics."""
    values = []
    for side, b in enumerate(beta):
        squared = float(b@system['gram'][side]@b-2*b@system['cross'][side]+system['label_square'][side])
        if squared < -1e-8*max(system['label_square'][side], 1.): raise RuntimeError('Negative moment loss')
        values.append(max(squared, 0.)/system['weight_sum'][side])
    return values


def dependencies(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
             'control': a.trial/'B3_boundary_seed20260920/head.pt', 'predictor': Path(predictor.__file__),
             'linear_helper': Path(__file__).with_name('diagnose_linear_capacity.py'),
             'normal_helper': Path(__file__).with_name('diagnose_edge_position.py'),
             'fit_helper': Path(__file__).with_name('diagnose_transport_fit.py'),
             'cap_helper': Path(__file__).with_name('diagnose_transport_cap.py'),
             'evaluation': Path(__file__).with_name('independent_boundary_metrics.py'),
             'transport_protocol': a.transport/'PROTOCOL.json',
             'transport_weights': a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt'}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    old = json.loads((a.transport/'PROTOCOL.json').read_text())
    if (old['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or old['fit_solve'] != spec['splits']['fit'][::2]
            or old['fit_check'] != spec['splits']['fit'][1::2]): raise RuntimeError('Original scope changed')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_BRANCH_TRANSFER_DIAGNOSTIC', 'hashes': dependencies(a),
        'fit_solve': old['fit_solve'], 'fit_check': old['fit_check'], 'seed': 20260921,
        'ridge': RIDGE, 'sample_per_side_per_branch_per_source': SAMPLE_PER_SIDE,
        'arms': ARMS, 'generated_variant': 0, 'optimizer_updates': 0,
        'target': 'Original source-B0 times B0 normal derivative /(derivative squared +0.01 squared), clipped +/-1.',
        'matched': 'Same25channel3cubed design, samples, original gate squared*(derivative squared+0.01 squared) weights and fixed ridge. Pooled moments accumulate in original order and must reproduce original weights to1e-7. Branch solves use their own moments with identical RMS normalization and ridge rule.',
        'composition': 'All transport predictions share fixed repair07 raw intensity and original single0.15tanh cumulative cap. Apply pooled, own-branch, and other-branch weights in both paired/generated paths.',
        'fits': 'Report unclipped linear weighted training MSE from moments, and clipped displacement fit statistics on held-out fit sources. Source intensities only form labels/score, never enter prediction.',
        'parameters': {'shared_total': 1352, 'separate_total': 2704, 'per_branch': 1352},
        'limits': 'Adaptive16/16fit diagnosis, not candidate or independent generalization. Separate mappings double parameters and halve observations per predictor; any gain does not isolate conflict from capacity/regularization. Branch mode selects weights only in this diagnostic; deployment contract unchanged. No tune/audit, diversity screen, parameter search or model promotion.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope mismatch')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)).eval(); del ae
    cp = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(cp)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(cp) != json.loads((cp.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']: raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rng = np.random.default_rng(reg['seed']); systems = {name: empty_system() for name in ['pooled']+KINDS}
    def decode(feature, gate, envelope):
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
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                _, base, _, _, _, derivative = decode(feature, gate, envelope)
                label = predictor.displacement_label(base, target, derivative)
                for side in (0, 1):
                    coords = np.argwhere(gn > 0 if side == 0 else gn < 0); size = min(len(coords), SAMPLE_PER_SIDE)
                    coords = coords[rng.choice(len(coords), size, replace=False)]; ix = tuple(coords.T)
                    design = design_rows(feature.numpy(), gn, coords)
                    strength = abs(gn[ix]).astype(np.float64)*np.sqrt(derivative[ix].astype(np.float64)**2+.01**2)
                    accumulate([systems['pooled'], systems[kind]], side, design, label[ix].astype(np.float64), strength)
            print(f'BRANCH TRANSFER SOLVE {n}/16', flush=True)
    weights, residuals = solve_models(systems)
    previous = torch_read(a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if previous['protocol_sha256'] != sha(a.transport/'PROTOCOL.json'): raise RuntimeError('Old weights identity mismatch')
    difference = float(abs(weights['pooled']-previous['weights']['linear_transport']).max())
    if difference > 1e-7: raise RuntimeError(f'Pooled baseline did not reproduce: {difference}')
    train_fits = {kind: {name: moment_mse(systems[kind], beta) for name, beta in weights.items()} for kind in KINDS}
    torch.save({'status': 'FIT_DIAGNOSTIC_NOT_CANDIDATE', 'weights': weights, 'protocol_sha256': sha(a.out/'PROTOCOL.json')}, a.out/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    rows = {kind: {arm: [] for arm in ARMS} for kind in KINDS}
    fits = {kind: {arm: [] for arm in ARMS[2:]} for kind in KINDS}
    with torch.no_grad():
        for n, source in enumerate(reg['fit_check'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gn = gate[0, 0].cpu().numpy(); strength = abs(gn)
            target = item['target'][0].numpy(); envelope = item['envelope'].numpy().astype(bool)
            lesion = item['lesion'][0].numpy().astype(bool); boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            ref, _ = otsu_contour(target); rs = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f, base, intensity, extras, normal, derivative = decode(feature, gate, envelope)
                control = model(f, gate)[0, 0].cpu().numpy()
                if np.max(abs(control-raw_sum_output(base, intensity, np.zeros_like(base), strength, 'tanh'))) > 2e-7: raise RuntimeError('Control decomposition changed')
                images = {'B0': base, 'control07': control}
                mapping = {'pooled_transport': 'pooled', 'matched_branch_transport': kind,
                           'swapped_branch_transport': KINDS[1-KINDS.index(kind)]}
                # Reference intensity enters scoring labels only, not any prediction.
                label = predictor.displacement_label(base, target, derivative)
                for arm, key in mapping.items():
                    displacement = predictor.predict_displacement(f, gate, extras, weights[key])
                    sampled = ndimage.map_coordinates(base, np.indices(base.shape, dtype=np.float32)+normal*displacement, order=1, mode='nearest', prefilter=False)
                    images[arm] = raw_sum_output(base, intensity, sampled-base, strength, 'tanh')
                    score = {}
                    for side, mask in [('inner', gn > 0), ('outer', gn < 0)]:
                        score.update({side+'_'+k: v for k, v in fit_statistics(displacement, label, derivative, strength, mask).items()})
                    fits[kind][arm].append(score)
                metrics = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[strength == 0], base[strength == 0]) or np.max(abs(array-base)-.15*strength) > 1e-6: raise RuntimeError('Protection/cap/finite failed')
                    contour, _ = otsu_contour(array); geometric = compare_contours(contour, ref)
                    metrics[arm] = {'boundary_l1': float(abs(array-target)[boundary].mean()),
                        'outer_l1': float(abs(array-target)[outer].mean()), 'asd': geometric['independent_asd_vox'],
                        'hd95': geometric['independent_hd95_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-rs.mean()))}
                for arm, values in metrics.items():
                    row = dict(values)
                    for reference in ['B0', 'control07']:
                        row.update({k+'_ratio_vs_'+reference: v/max(metrics[reference][k], 1e-8) for k, v in values.items()})
                    rows[kind][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['fit_check'][:n], 'metrics': rows, 'label_fits': fits})
            print(f'BRANCH TRANSFER CHECK {n}/16', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_BRANCH_TRANSFER_DIAGNOSTIC', 'n_fit_solve': 16, 'n_fit_check': 16,
        'optimizer_updates': 0, 'samples_per_side': {name: system['count'] for name, system in systems.items()},
        'baseline_weights_maxabs_difference': difference, 'solve_relative_residuals': residuals,
        'training_unclipped_weighted_mse_by_side': train_fits,
        'heldout_label_fits': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in fits.items()},
        'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'protection_and_cap': 'PASS', 'parameters': reg['parameters'],
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'transport', 'out']: parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); (register if args.mode == 'register' else run)(args)
