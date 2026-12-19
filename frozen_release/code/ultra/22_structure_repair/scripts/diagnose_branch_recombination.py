"""Fixed head replacements after trial12; fit-only, no optimization or refitting."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_branch_transport_trial as branch
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from diagnose_edge_position import summarize
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

ARMS = ['B0', 'control07', 'trial11', 'trial12', 'inner11', 'intensity11', 'intensity07', 'swapped_inner']


def dependencies(a):
    paths = {'implementation': Path(__file__), 'branch_implementation': Path(branch.__file__),
        'previous_protocol': a.previous/'PROTOCOL.json', 'trial_protocol': a.trial/'PROTOCOL.json',
        'previous_head': a.previous/'B3_boundary_seed20260920/head.pt',
        'trial_head': a.trial/'B3_boundary_seed20260920/head.pt', 'control_head': a.trial/'B1_original_seed20260920/head.pt',
        'trial_selection': a.trial/'SELECTION.json', 'trial_verification': a.trial/'VERIFICATION.json',
        'trial_safety': a.trial/'SUPPLEMENTAL_SAFETY.json', 'matched_comparison': a.trial/'PREVIOUS_COMPARISON.json',
        'contour_operator': Path(__file__).with_name('independent_boundary_metrics.py'),
        'summarizer': Path(__file__).with_name('diagnose_edge_position.py')}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); branch.install(a.trial); spec = protocol(a.trial)
    previous = protocol(a.previous); selection = json.loads((a.trial/'SELECTION.json').read_text())
    verification = json.loads((a.trial/'VERIFICATION.json').read_text())
    comparison = json.loads((a.trial/'PREVIOUS_COMPARISON.json').read_text())
    if (spec['splits'] != previous['splits'] or selection['selected'] is not None
            or not verification['records_verified'] or not verification['explicit_purpose_routing_verified']
            or comparison['status'] != 'DESCRIPTIVE_MATCHED_TRIAL_COMPARISON_NOT_PROMOTION'
            or any(comparison['unchanged_metric_reproduction'].values())):
        raise RuntimeError('Completed trial provenance/scope mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_TRIAL12_HEAD_REPLACEMENT',
        'hashes': dependencies(a), 'sources': spec['splits']['fit'][::4], 'arms': ARMS,
        'generated_variant': 0, 'optimizer_updates': 0, 'new_fits': 0,
        'replacements': {'inner11': 'Trial12 intensity/outer, inner transport replaced by trial11 shared inner.',
            'intensity11': 'Trial12 inner/outer transport, intensity replaced by trial11.',
            'intensity07': 'Trial12 inner/outer transport, intensity replaced by control07.',
            'swapped_inner': 'Trial12 shared intensity/outer unchanged; paired/generated inner weights exchange places. Caller still explicitly passes the actual purpose.'},
        'runtime_assertions': 'Mapped trial11 reproduces original forward to2e-7 on each input; inner-only replacements leave all gate<=0 outputs exactly unchanged from trial12; all protection/finite/single cumulative cap checks.',
        'boundary_decomposition': 'Each inner/outer/protected contribution is its absolute error sum divided by whole-boundary voxel count. Empty regions contribute0 with fraction0; these contributions sum to whole-boundary L1. Not an undefined empty-region mean.',
        'rationale': 'Trial12 reaches automatic generated ASD margin but paired boundary/control still fails; paired boundary worsens for7/12 tune sources versus11 while generated ASD improves12/12. Separate learned inner specialization from shared-intensity changes using new fixed heads, not a warm-start training route.',
        'limits': 'Same fixed8fit sources, all seen in training; no fit generalization claim. No tuning/selection, no new checkpoint, no optimizer, no audit/tune images or diversity screen. Replacements are mechanistic probes, not deployable candidates.'})


def checkpoint(trial, arm):
    path = trial/f'{arm}_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    return ck['delta_state']


def run(a):
    shared.setup(); private_path(a.out); branch.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Protocol changed or already completed')
    if reg['sources'] != spec['splits']['fit'][::4] or reg['arms'] != ARMS: raise RuntimeError('Fit scope changed')
    ae = shared.base_model(a); head = tail_model(ae)
    state12 = checkpoint(a.trial, 'B3_boundary'); state07 = checkpoint(a.trial, 'B1_original')
    old11 = checkpoint(a.previous, 'B3_boundary'); state11 = branch.map_shared_state(old11)
    original11 = branch.transport.TransportAdapter(head).eval(); original11.delta.load_state_dict(old11)
    states = {'control07': state07, 'trial11': state11, 'trial12': state12}
    for name, donor, prefix in [('inner11', state11, 'inner_transport.'), ('intensity11', state11, 'intensity.'), ('intensity07', state07, 'intensity.')]:
        state = copy.deepcopy(state12)
        for key in state:
            if key.startswith(prefix): state[key] = donor[key].clone()
        states[name] = state
    state = copy.deepcopy(state12)
    for purpose, other in [('paired', 'generated'), ('generated', 'paired')]:
        for suffix in ['weight', 'bias']:
            state['inner_transport.'+purpose+'.'+suffix] = state12['inner_transport.'+other+'.'+suffix].clone()
    states['swapped_inner'] = state
    models = {}
    for name, state in states.items():
        model = branch.BranchTransportAdapter(head).eval(); model.delta.load_state_dict(state); models[name] = model
    del ae, head
    records = generated.cache_records(a); rows = {p: {arm: [] for arm in ARMS} for p in branch.PURPOSES}; parity = 0.
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = branch.transport.transport_gate(item)
            gn = gate[0, 0].cpu().numpy(); strength = abs(gn); boundary = item['boundary'][0].numpy().astype(bool)
            target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            reference, _ = otsu_contour(target); support = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); images = {'B0': torch.tanh(models['trial12'].base(f))[0, 0].cpu().numpy()}
                for arm, model in models.items(): images[arm] = model(f, gate, purpose=purpose)[0, 0].cpu().numpy()
                difference = float(abs(images['trial11']-original11(f, gate)[0, 0].cpu().numpy()).max())
                parity = max(parity, difference)
                if difference > 2e-7: raise RuntimeError('Original11 forward failed reproduction')
                for arm in ['inner11', 'swapped_inner']:
                    if not np.array_equal(images[arm][gn <= 0], images['trial12'][gn <= 0]): raise RuntimeError('Opposite side changed')
                values = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[gn == 0], images['B0'][gn == 0]) or (abs(array-images['B0'])-.15*strength).max() > 1e-6:
                        raise RuntimeError('Protection/finite/cap failed')
                    contour, _ = otsu_contour(array); geometry = compare_contours(contour, reference); error = abs(array-target)
                    metrics = {'boundary_l1': float(error[boundary].mean()), 'outer_l1': float(error[outer].mean()),
                        'asd': geometry['independent_asd_vox'], 'hd95': geometry['independent_hd95_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-support.mean()))}
                    for name, region in [('inner', gn > 0), ('outer', gn < 0), ('protected', gn == 0)]:
                        mask = boundary & region
                        metrics[name+'_boundary_error_contribution'] = float(error[mask].sum()/boundary.sum())
                        metrics[name+'_boundary_fraction'] = float(mask.sum()/boundary.sum())
                    if abs(sum(metrics[name+'_boundary_error_contribution'] for name in ['inner', 'outer', 'protected'])-metrics['boundary_l1']) > 1e-7:
                        raise RuntimeError('Boundary error partition inconsistent')
                    values[arm] = metrics
                for arm, value in values.items():
                    row = dict(value)
                    for ref in ['B0', 'control07', 'trial12']:
                        row.update({key+'_ratio_vs_'+ref: v/max(values[ref][key], 1e-8) for key, v in value.items() if key in ['boundary_l1', 'outer_l1', 'asd', 'hd95', 'support_absdelta']})
                    rows[purpose][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows})
            print(f'BRANCH HEAD REPLACEMENT {n}/{len(reg["sources"])}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_FIXED_TRIAL12_HEAD_REPLACEMENT', 'n_fit_sources': len(reg['sources']),
        'optimizer_updates': 0, 'new_fits': 0, 'original11_forward_maxabs_difference': parity,
        'protection_and_cap': 'PASS', 'inner_replacements_opposite_side_exact': True,
        'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'previous', 'trial', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
