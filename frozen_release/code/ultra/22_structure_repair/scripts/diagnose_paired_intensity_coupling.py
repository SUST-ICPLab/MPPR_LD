"""Fixed trial14 head decomposition on original16 fit-check sources.

No optimization, new coefficient fitting, candidate selection, or tune/audit
images. Check residual contribution separately from shared-head co-adaptation.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_paired_intensity_trial as architecture
import repair_conditioned_transport_trial as previous_architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from independent_boundary_metrics import otsu_contour, compare_contours
from diagnose_edge_position import summarize
from server_diagnosis import dump, sha

ARMS = ['B0', 'control07', 'trial13', 'trial14', 'extra_zero14',
        'extra14_on13', 'shared_intensity13', 'transport13']


def recombine_states(state13, state14):
    def clone(state): return {key: value.clone() for key, value in state.items()}
    mapped = architecture.map_previous_state(state13)
    result = {'trial13': mapped, 'trial14': clone(state14), 'extra_zero14': clone(state14),
              'extra14_on13': clone(mapped), 'shared_intensity13': clone(state14), 'transport13': clone(state14)}
    for key in state14:
        if key.startswith('paired_intensity.'):
            result['extra_zero14'][key].zero_()
            result['extra14_on13'][key] = state14[key].clone()
        if key.startswith('intensity.'): result['shared_intensity13'][key] = mapped[key].clone()
        if key.startswith(('inner_transport.', 'outer_transport.')): result['transport13'][key] = mapped[key].clone()
    return result


def dependencies(a):
    paths = {'implementation': Path(__file__), 'architecture': Path(architecture.__file__),
             'previous_architecture': Path(previous_architecture.__file__),
             'decoder_objective': Path(__file__).with_name('repair_decoder_trial.py'),
             'contour': Path(__file__).with_name('independent_boundary_metrics.py'),
             'summarizer': Path(__file__).with_name('diagnose_edge_position.py')}
    for name, trial in [('current', a.trial), ('previous', a.previous)]:
        for filename in ['PROTOCOL.json', 'SELECTION.json', 'VERIFICATION.json', 'SUPPLEMENTAL_SAFETY.json',
                         'B3_boundary_seed20260920/head.pt', 'B1_original_seed20260920/head.pt']:
            paths[name+'_'+filename] = trial/filename
    paths['matched_comparison'] = a.trial/'PREVIOUS_TRIAL_COMPARISON.json'
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); previous_architecture.install(a.previous)
    spec = protocol(a.trial); prior = protocol(a.previous)
    select = json.loads((a.trial/'SELECTION.json').read_text())
    verified = json.loads((a.trial/'VERIFICATION.json').read_text())
    safety = json.loads((a.trial/'SUPPLEMENTAL_SAFETY.json').read_text())
    comparison = json.loads((a.trial/'PREVIOUS_TRIAL_COMPARISON.json').read_text())
    failed = [key for key, value in select['results']['B3_boundary']['checks'].items() if not value]
    if (spec['splits'] != prior['splits'] or select['selected'] is not None or failed != ['beats_equal_budget_control']
            or not select['expanded_checks']['pass'] or not verified['records_verified']
            or not verified['native_fold_recomputed_exact'] or not verified['paired_intensity_exclusion_verified']
            or verified['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or safety['checks']['every_source_whole_volume_diversity_preserved']
            or any(comparison['unchanged_metric_reproduction'].values())):
        raise RuntimeError('Completed trial14 identity/failure pattern required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_TRIAL14_INTENSITY_DECOMPOSITION',
        'hashes': dependencies(a), 'sources': spec['splits']['fit'][1::2], 'arms': ARMS,
        'generated_variants': [0, 1], 'optimizer_updates': 0, 'new_fits': 0,
        'replacements': {'extra_zero14': 'Trial14 with paired-only extra intensity set to zero; all other tensors fixed.',
            'extra14_on13': 'Mapped trial13 with only learned14 paired-only extra intensity copied in.',
            'shared_intensity13': 'Trial14 with shared inner/outer intensity tensors from13; retain14 extra and all transport.',
            'transport13': 'Trial14 with shared outer and both purpose inner transport tensors from13; all14 intensity fixed.'},
        'assertions': 'Original13 native forward/control mapping exact; extra-only changes leave gate<=0 and every generated output exact. All original protected output/single cumulative cap/finiteness checks. Original checkpoint tensors never modified.',
        'measurements': 'Paired original AE and AE+boundary objectives; global/boundary/outer error and inner/outer/protected boundary contributions. Both generated variants independently scored with automatic ASD/HD95 and background errors, then source median. Whole/band/interior two-variant diversity reported versus B0.',
        'decision': 'Determine whether learned14 extra intensity helps with fixed shared heads and whether shared intensity or transport drift contributes to paired regression/generated diversity loss. Fixed probes cannot isolate optimization causality or justify deployment.',
        'limits': 'Adaptive original16fit-check, all seen by13and14. No fitting, optimizer, mixture search, tune/audit images, formal acceptance, null-condition response screen, or candidate promotion. MRI supplies scoring only. Generated automatic contours are not expert anatomical truth.'})


def checkpoint(trial, arm):
    path = trial/f'{arm}_seed20260920/head.pt'; payload = torch_read(path)
    if (payload['protocol_sha256'] != sha(trial/'PROTOCOL.json')
            or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']):
        raise RuntimeError('Checkpoint identity changed')
    return payload['delta_state']


def measure(array, target, boundary, outer, gate, reference):
    error = abs(array-target); contour, _ = otsu_contour(array); geometry = compare_contours(contour, reference)
    result = {'global_l1': float(error.mean()), 'boundary_l1': float(error[boundary].mean()),
              'outer_l1': float(error[outer].mean()), 'asd': geometry['independent_asd_vox'],
              'hd95': geometry['independent_hd95_vox']}
    for name, region in [('inner', gate > 0), ('outer', gate < 0), ('protected', gate == 0)]:
        result[name+'_boundary_contribution'] = float(error[boundary & region].sum()/boundary.sum())
    if abs(sum(result[k+'_boundary_contribution'] for k in ['inner', 'outer', 'protected'])-result['boundary_l1']) > 2e-7:
        raise RuntimeError('Boundary partition inconsistent')
    return result


def run(a):
    shared.setup(); private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed/result exists')
    if reg['sources'] != spec['splits']['fit'][1::2] or reg['arms'] != ARMS: raise RuntimeError('Fit scope changed')
    ae = shared.base_model(a); head = tail_model(ae); del ae
    state13 = checkpoint(a.previous, 'B3_boundary'); state14 = checkpoint(a.trial, 'B3_boundary')
    states = recombine_states(state13, state14); states['control07'] = checkpoint(a.trial, 'B1_original')
    models = {}
    for name, state in states.items():
        models[name] = architecture.PairedIntensityAdapter(head).eval(); models[name].delta.load_state_dict(state)
    original13 = architecture.branch.BranchTransportAdapter(head).eval(); original13.delta.load_state_dict(state13)
    original_control = architecture.branch.BranchTransportAdapter(head).eval()
    original_control.delta.load_state_dict(checkpoint(a.previous, 'B1_original')); del head
    records = generated.cache_records(a); rows = {purpose: {arm: [] for arm in ARMS} for purpose in ['paired', 'generated']}
    parity = 0.
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
            gn = gate[0, 0].cpu().numpy(); target = item['target'][0].numpy()
            boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            inside = item['interior'][0].numpy().astype(bool); reference, _ = otsu_contour(target)
            batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
            gen = generated.generated_item(a, spec, source, records)
            arrays = {arm: [] for arm in ARMS}; generated_values = {arm: [] for arm in ARMS}
            pair_values = {}
            for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0]), ('generated', gen['features'][1])]:
                f = feature[None].cuda(); outputs = {'B0': torch.tanh(models['trial14'].base(f))}
                outputs.update({arm: model(f, gate, purpose=purpose) for arm, model in models.items()})
                for arm, original in [('trial13', original13), ('control07', original_control)]:
                    delta = float(abs(outputs[arm]-original(f, gate, purpose=purpose)).max()); parity = max(parity, delta)
                    if delta != 0: raise RuntimeError('Prior native forward/control mapping changed')
                for arm, anchor in [('extra_zero14', 'trial14'), ('extra14_on13', 'trial13')]:
                    if not torch.equal(outputs[arm][gate <= 0], outputs[anchor][gate <= 0]): raise RuntimeError('Extra head changed outer/protected')
                    if purpose == 'generated' and not torch.equal(outputs[arm], outputs[anchor]): raise RuntimeError('Extra head entered synthesis')
                for arm, output in outputs.items():
                    if (not torch.isfinite(output).all() or not torch.equal(output[gate == 0], outputs['B0'][gate == 0])
                            or float((abs(output-outputs['B0'])-.15*abs(gate)).max()) > 1e-6):
                        raise RuntimeError('Protection/finite/single cap failed')
                    array = output[0, 0].cpu().numpy(); values = measure(array, target, boundary, outer, gn, reference)
                    if purpose == 'paired':
                        loss, _ = full_loss(output, batch, 'B1_original')
                        values.update(paired_original_objective=float(loss),
                            paired_photometric_objective=float(loss+roi_mean(abs(output-batch['target']), batch['boundary'])))
                        pair_values[arm] = values
                    else:
                        arrays[arm].append(array); generated_values[arm].append(values)
            gen_values = {}
            for arm in ARMS:
                values = {key: float(np.median([v[key] for v in generated_values[arm]])) for key in generated_values[arm][0]}
                diff = abs(arrays[arm][0]-arrays[arm][1])
                values.update(whole_diversity=float(diff.mean()), band_diversity=float(diff[gn != 0].mean()), interior_diversity=float(diff[inside].mean()))
                gen_values[arm] = values
            for purpose, values in [('paired', pair_values), ('generated', gen_values)]:
                for arm, value in values.items():
                    row = dict(value)
                    for ref in ['B0', 'control07', 'trial13', 'trial14']:
                        row.update({key+'_ratio_vs_'+ref: v/max(values[ref][key], 1e-8) for key, v in value.items()})
                    rows[purpose][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows})
            print(f'PAIRED INTENSITY COUPLING {n}/{len(reg["sources"])}', flush=True)
    if reg['hashes'] != dependencies(a): raise RuntimeError('Frozen source records changed')
    comparisons = {}
    for purpose in rows:
        comparisons[purpose] = {arm: {key: {'better': sum(x[key] < y[key]-1e-8 for x, y in zip(values, rows[purpose]['trial14'])),
            'worse': sum(x[key] > y[key]+1e-8 for x, y in zip(values, rows[purpose]['trial14']))}
            for key in ['boundary_l1', 'global_l1', 'asd', 'outer_l1']} for arm, values in rows[purpose].items()}
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_FIXED_TRIAL14_INTENSITY_DECOMPOSITION',
        'n_fit_sources': len(reg['sources']), 'generated_variants': [0, 1], 'optimizer_updates': 0, 'new_fits': 0,
        'original13_and_control_mapping_maxabs': parity, 'extra_only_outer_and_generated_exact': True,
        'protection_and_cap': 'PASS', 'source_checkpoint_records_unchanged': True,
        'metrics': {purpose: {arm: summarize(values) for arm, values in arms.items()} for purpose, arms in rows.items()},
        'comparison_counts_vs14_lower_is_better': comparisons, 'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'previous', 'trial', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
