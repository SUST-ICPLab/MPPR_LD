"""Fixed side-selective branch transport, no refitting or new optimizer steps."""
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
from diagnose_edge_position import summarize
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

ARMS = ['B0', 'control07', 'pooled_transport', 'matched_branch_transport',
        'inner_branch_outer_pooled', 'inner_pooled_outer_branch']


def dependencies(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
        'control': a.trial/'B3_boundary_seed20260920/head.pt', 'predictor': Path(predictor.__file__),
        'cap_helper': Path(__file__).with_name('diagnose_transport_cap.py'),
        'normal_helper': Path(__file__).with_name('diagnose_edge_position.py'),
        'evaluation': Path(__file__).with_name('independent_boundary_metrics.py'),
        'branch_protocol': a.branch/'PROTOCOL.json', 'branch_result': a.branch/'RESULT.json',
        'branch_weights': a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt', 'branch_cases': a.branch/'CASES_PRIVATE.json',
        'gradient_protocol': a.gradient/'PROTOCOL.json', 'gradient_result': a.gradient/'RESULT.json'}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.branch/'PROTOCOL.json').read_text()); result = json.loads((a.branch/'RESULT.json').read_text())
    gradient = json.loads((a.gradient/'RESULT.json').read_text())
    if (reg['fit_check'] != spec['splits']['fit'][1::2] or reg['hashes']['trial'] != sha(a.trial/'PROTOCOL.json')
            or result['protocol_sha256'] != sha(a.branch/'PROTOCOL.json')
            or result['baseline_weights_maxabs_difference'] > 1e-7
            or gradient['protocol_sha256'] != sha(a.gradient/'PROTOCOL.json')
            or gradient['status'] != 'FIT_ONLY_ACTUAL_BRANCH_GRADIENT_AUDIT'):
        raise RuntimeError('Prior diagnostic identity/scope mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_BRANCH_SIDE_COMPOSITION',
        'hashes': dependencies(a), 'sources': reg['fit_check'], 'arms': ARMS,
        'generated_variant': 0, 'optimizer_updates': 0, 'new_fits': 0,
        'composition': 'Reuse stored pooled and paired/generated residual-transport weights. Inner-only selects own-branch displacement where signed gate>0 and pooled elsewhere; outer-only reverses roles. All arms use same repair07 intensity, original normal, single0.15tanh cap and protection.',
        'displacement_coefficients': {'pooled': 1352, 'both_sides_separate': 2704, 'one_side_separate': 2028},
        'reproduction': 'Reproduce prior per-source B0/control07/pooled/full-branch image metrics to2e-7 before interpreting new combinations; verify unchanged opposite-side output exactly equals its pooled counterpart.',
        'limits': 'Adaptive16fit-check sources reused; branch kind selects diagnostic coefficients, not a changed deployed interface. No refit, weight search, new MRI input, tune/audit, diversity/condition screen, expert anatomy or candidate promotion. Gradient evidence concerns raw local directions, not Adam history.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['sources'] != spec['splits']['fit'][1::2]: raise RuntimeError('Fit scope changed')
    stored = torch_read(a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if stored['protocol_sha256'] != sha(a.branch/'PROTOCOL.json'): raise RuntimeError('Branch weights changed')
    weights = stored['weights']; previous = json.loads((a.branch/'CASES_PRIVATE.json').read_text())
    if previous['sources'] != reg['sources']: raise RuntimeError('Prior case order changed')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)).eval(); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']: raise RuntimeError('Control changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in ARMS} for kind in ['paired', 'generated']}; max_difference = 0.
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gn = gate[0, 0].cpu().numpy(); strength = abs(gn)
            target = item['target'][0].numpy(); envelope = item['envelope'].numpy().astype(bool)
            lesion = item['lesion'][0].numpy().astype(bool); boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            reference, _ = otsu_contour(target); support = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(model.base(f))[0, 0].cpu().numpy()
                raw = model.delta(torch.cat([f, gate], 1)); intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])[0, 0].cpu().numpy()
                extras, normal, _ = predictor.geometry_inputs(base, envelope)
                pooled = predictor.predict_displacement(f, gate, extras, weights['pooled'])
                own = predictor.predict_displacement(f, gate, extras, weights[kind])
                fields = {'pooled_transport': pooled, 'matched_branch_transport': own,
                    'inner_branch_outer_pooled': np.where(gn > 0, own, pooled),
                    'inner_pooled_outer_branch': np.where(gn < 0, own, pooled)}
                images = {'B0': base, 'control07': model(f, gate)[0, 0].cpu().numpy()}
                for arm, displacement in fields.items():
                    warped = ndimage.map_coordinates(base, np.indices(base.shape, dtype=np.float32)+normal*displacement, order=1, mode='nearest', prefilter=False)
                    images[arm] = raw_sum_output(base, intensity, warped-base, strength, 'tanh')
                for arm, unchanged in [('inner_branch_outer_pooled', gn <= 0), ('inner_pooled_outer_branch', gn >= 0)]:
                    if not np.array_equal(images[arm][unchanged], images['pooled_transport'][unchanged]):
                        raise RuntimeError('Unchanged opposite side differs')
                values = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[strength == 0], base[strength == 0]) or np.max(abs(array-base)-.15*strength) > 1e-6: raise RuntimeError('Protection/cap/finite failed')
                    contour, _ = otsu_contour(array); geometry = compare_contours(contour, reference)
                    values[arm] = {'boundary_l1': float(abs(array-target)[boundary].mean()),
                        'outer_l1': float(abs(array-target)[outer].mean()), 'asd': geometry['independent_asd_vox'],
                        'hd95': geometry['independent_hd95_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-support.mean()))}
                    if arm in ARMS[:4]:
                        expected = previous['metrics'][kind][arm][n-1]
                        difference = max(abs(v-expected[key]) for key, v in values[arm].items())
                        max_difference = max(max_difference, difference)
                        if difference > 2e-7: raise RuntimeError('Prior image metrics failed reproduction')
                for arm, value in values.items():
                    row = dict(value)
                    for ref in ['B0', 'control07']:
                        row.update({key+'_ratio_vs_'+ref: v/max(values[ref][key], 1e-8) for key, v in value.items()})
                    rows[kind][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows})
            print(f'BRANCH SIDE CHECK {n}/{len(reg["sources"])}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_FIXED_BRANCH_SIDE_COMPOSITION', 'n_fit_sources': len(reg['sources']),
        'optimizer_updates': 0, 'new_fits': 0, 'prior_metrics_maxabs_difference': max_difference,
        'protection_and_cap': 'PASS', 'unchanged_opposite_side_exact': True,
        'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'branch', 'gradient', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
