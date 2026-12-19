"""Fixed analytic inner coefficients: clamp versus actual model tanh, no fitting."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import torch.nn.functional as F
import repair_branch_transport_trial as architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
import diagnose_transport_prediction as predictor
from diagnose_branch_fit import compose, load_model
from diagnose_transport_fit import fit_statistics
from diagnose_edge_position import summarize
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

ARMS = ['B0', 'control07', 'trial12', 'clamp_inner', 'tanh_inner']


def dependencies(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
        'candidate': a.trial/'B3_boundary_seed20260920/head.pt', 'control': a.trial/'B1_original_seed20260920/head.pt',
        'branch_protocol': a.branch/'PROTOCOL.json', 'weights': a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt',
        'fit_protocol': a.fit/'PROTOCOL.json', 'fit_result': a.fit/'RESULT.json', 'fit_cases': a.fit/'CASES_PRIVATE.json',
        'composer': Path(__file__).with_name('diagnose_branch_fit.py'), 'predictor': Path(predictor.__file__),
        'fit_statistics': Path(__file__).with_name('diagnose_transport_fit.py'),
        'contour': Path(__file__).with_name('independent_boundary_metrics.py')}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    previous = json.loads((a.fit/'RESULT.json').read_text()); reg = json.loads((a.fit/'PROTOCOL.json').read_text())
    if (previous['status'] != 'FIT_ONLY_TRIAL12_VS_STORED_ANALYTIC_DISPLACEMENT'
            or previous['protocol_sha256'] != sha(a.fit/'PROTOCOL.json')
            or previous['actual12_forward_maxabs_difference'] != 0
            or reg['sources'] != spec['splits']['fit'][1::2]): raise RuntimeError('Prior scope/identity mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_INNER_ACTIVATION_COMPARISON',
        'hashes': dependencies(a), 'sources': reg['sources'], 'arms': ARMS, 'generated_variant': 0,
        'optimizer_updates': 0, 'new_fits': 0,
        'intervention': 'Use identical existing own-branch inner linear coefficients with clamp[-1,1] or tanh. Retain trial12 intensity, learned outer displacement, source normal/gate and original cumulative cap. Tanh arm must reproduce directly replacing only inner coefficients in trial12 architecture.',
        'numerical_audit': 'Compare canonical NumPy and formal torch residual displacement labels in editable boundary: max/p99/mean absolute difference, fractions over0.001/0.01, and difference weighted by original absolute-derivative supervision weight. Also report normalized weighted L1 for each fixed prediction against both labels using identical torch weights.',
        'reproduction': 'Four prior arms (B0/control07/trial12/analytic inner clamp) reproduce every previous per-source image metric to2e-7. Inner changes leave outer/protected output exact. Direct coefficient replacement parity to2e-7. All original finite/cap assertions.',
        'rationale': 'Analytic inner fields improve all16 per-source weighted MSE and formal supervision contributions, but prior comparison used different output bounds and observed label max difference0.03538. Isolate these confounds before a new training route.',
        'limits': 'Same adaptive16fit-check, variant0. Analytic fit16 other sources and current12 trainedall32; objective/regularization differences remain. No scaling sweep, optimizer step, coefficient refit, tune/audit or candidate promotion.'})


def run(a):
    shared.setup(); private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['sources'] != spec['splits']['fit'][1::2]: raise RuntimeError('Fit scope changed')
    stored = torch_read(a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if stored['protocol_sha256'] != sha(a.branch/'PROTOCOL.json'): raise RuntimeError('Weight identity changed')
    weights = stored['weights']; previous = json.loads((a.fit/'CASES_PRIVATE.json').read_text())
    if previous['sources'] != reg['sources']: raise RuntimeError('Prior cases/order mismatch')
    ae = shared.base_model(a); head = tail_model(ae); model = load_model(a, head, 'B3_boundary'); control = load_model(a, head, 'B1_original'); del ae, head
    replacement = copy.deepcopy(model)
    for purpose in architecture.PURPOSES:
        beta = np.asarray(weights[purpose])
        if beta.shape != (2, 676): raise RuntimeError('Unexpected design')
        with torch.no_grad():
            replacement.delta.inner_transport[purpose].weight.copy_(torch.as_tensor(beta[:1, :675].reshape(1, 25, 3, 3, 3), device='cuda', dtype=torch.float32))
            replacement.delta.inner_transport[purpose].bias.copy_(torch.as_tensor(beta[:1, -1], device='cuda', dtype=torch.float32))
    records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in ARMS} for kind in architecture.PURPOSES}
    scores = {kind: {arm: [] for arm in ARMS[2:]} for kind in architecture.PURPOSES}
    numerical = {kind: [] for kind in architecture.PURPOSES}; parity = 0.; metrics_parity = 0.
    old_names = {'B0': 'B0', 'control07': 'control07', 'trial12': 'trial12', 'clamp_inner': 'branch_inner_ridge'}
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
            gn = gate[0, 0].cpu().numpy(); normal = architecture.transport.TransportAdapter.normal(gate)
            target = item['target'][0].numpy(); target_t = item['target'][None].cuda()
            boundary = item['boundary'][0].numpy().astype(bool); boundary_t = item['boundary'][None].cuda().float()
            editable = boundary & (gn != 0); outer = item['outer_band'].numpy().astype(bool)
            envelope = item['envelope'].numpy().astype(bool); lesion = item['lesion'][0].numpy().astype(bool)
            reference, _ = otsu_contour(target); support = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); x = torch.cat([f, gate], 1); base_t = torch.tanh(model.base(f)); base = base_t[0, 0].cpu().numpy()
                raw_i = model.delta.intensity(x); intensity = torch.where(gate > 0, raw_i[:, :1], raw_i[:, 1:2])
                actual = model.delta.displacement(x, gate, purpose=purpose)
                beta = weights[purpose]; kernel = torch.as_tensor(beta[:, :675].reshape(2, 25, 3, 3, 3), device=f.device, dtype=f.dtype)
                bias = torch.as_tensor(beta[:, -1], device=f.device, dtype=f.dtype); raw = F.conv3d(x, kernel, bias, padding=1)[:, :1]
                fields = {'trial12': actual, 'clamp_inner': torch.where(gate > 0, raw.clamp(-1, 1), actual),
                          'tanh_inner': torch.where(gate > 0, raw.tanh(), actual)}
                images = {'B0': base, 'control07': control(f, gate, purpose=purpose)[0, 0].cpu().numpy()}
                _, _, derivative_np = predictor.geometry_inputs(base, envelope)
                label_np = predictor.displacement_label(base, target, derivative_np)
                derivative_t = architecture.supervised.normal_derivative(base_t, normal)
                label_t = architecture.supervised.displacement_target(base_t, target_t, derivative_t)
                canonical = torch.as_tensor(label_np[None, None], device=f.device, dtype=f.dtype)
                weight_t = gate.abs()*boundary_t*derivative_t.abs(); denominator = (boundary_t*(gate != 0)).sum().clamp_min(1.)
                difference = abs(label_np-label_t[0, 0].cpu().numpy()); eligible = difference[editable]
                numerical[purpose].append({'editable_label_maxabs': float(eligible.max()), 'editable_label_p99': float(np.quantile(eligible, .99)),
                    'editable_label_meanabs': float(eligible.mean()), 'fraction_over_0_001': float((eligible > .001).mean()),
                    'fraction_over_0_01': float((eligible > .01).mean()),
                    'formal_weighted_label_difference': float((weight_t*abs(canonical-label_t)).sum()/denominator)})
                for arm, field in fields.items():
                    output = compose(base_t, intensity, field, normal, gate); images[arm] = output[0, 0].cpu().numpy()
                    score = {}
                    for side, mask in [('inner', gn > 0), ('outer', gn < 0)]:
                        score.update({side+'_'+key: v for key, v in fit_statistics(field[0, 0].cpu().numpy(), label_np, derivative_np, abs(gn), mask).items()})
                        region = gate > 0 if side == 'inner' else gate < 0
                        for label_name, label in [('formal', label_t), ('canonical', canonical)]:
                            score[side+'_'+label_name+'_supervision_contribution'] = float((weight_t*abs(field-label)*region).sum()/denominator)
                    scores[purpose][arm].append(score)
                direct = replacement(f, gate, purpose=purpose)[0, 0].cpu().numpy()
                parity = max(parity, float(abs(direct-images['tanh_inner']).max()))
                if parity > 2e-7: raise RuntimeError('Direct inner coefficient replacement differs')
                for arm in ['clamp_inner', 'tanh_inner']:
                    if not np.array_equal(images[arm][gn <= 0], images['trial12'][gn <= 0]): raise RuntimeError('Outer side changed')
                values = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[gn == 0], base[gn == 0]) or (abs(array-base)-.15*abs(gn)).max() > 1e-6: raise RuntimeError('Protection/cap failed')
                    contour, _ = otsu_contour(array); geometry = compare_contours(contour, reference)
                    values[arm] = {'boundary_l1': float(abs(array-target)[boundary].mean()), 'outer_l1': float(abs(array-target)[outer].mean()),
                        'asd': geometry['independent_asd_vox'], 'hd95': geometry['independent_hd95_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-support.mean()))}
                    if arm in old_names:
                        old = previous['metrics'][purpose][old_names[arm]][n-1]
                        metrics_parity = max(metrics_parity, max(abs(v-old[k]) for k, v in values[arm].items()))
                        if metrics_parity > 2e-7: raise RuntimeError('Previous metrics failed reproduction')
                for arm, value in values.items():
                    row = dict(value)
                    for ref in ['B0', 'control07', 'trial12']: row.update({key+'_ratio_vs_'+ref: v/max(values[ref][key], 1e-8) for key, v in value.items()})
                    rows[purpose][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows, 'fit_scores': scores, 'label_numerics': numerical})
            print(f'INNER ACTIVATION CHECK {n}/{len(reg["sources"])}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_FIXED_INNER_ACTIVATION_AND_LABEL_NUMERICS', 'n_fit_sources': len(reg['sources']),
        'optimizer_updates': 0, 'new_fits': 0, 'direct_tanh_replacement_maxabs': parity, 'prior_metrics_maxabs_difference': metrics_parity,
        'unchanged_outer_side_exact': True, 'protection_and_cap': 'PASS',
        'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'fit_scores': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in scores.items()},
        'label_numerics': {kind: summarize(v) for kind, v in numerical.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'branch', 'fit', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
