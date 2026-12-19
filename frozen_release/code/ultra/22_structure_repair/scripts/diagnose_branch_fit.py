"""Trial12 versus stored analytic transport, fixed intensity and original fit check."""
import argparse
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
from diagnose_transport_fit import fit_statistics
from diagnose_edge_position import summarize
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

ARMS = ['B0', 'control07', 'trial12', 'intensity12_only', 'pooled_ridge', 'branch_ridge', 'branch_inner_ridge']
FIELDS = ARMS[2:]


def compose(base, intensity, displacement, normal, gate):
    """Same cumulative cap/warp arithmetic as trial12; displacement is explicit."""
    if base.shape != intensity.shape or base.shape != displacement.shape or base.shape != gate.shape:
        raise ValueError('Scalar fields must share a grid')
    b, _, d, h, w = base.shape
    if normal.shape != (b, 3, d, h, w) or min(d, h, w) < 2: raise ValueError('Invalid normal/grid')
    zz, yy, xx = torch.meshgrid(torch.arange(d, device=base.device), torch.arange(h, device=base.device), torch.arange(w, device=base.device), indexing='ij')
    grid = torch.stack([xx/(w-1)*2-1, yy/(h-1)*2-1, zz/(d-1)*2-1], -1)[None].expand(b, -1, -1, -1, -1)
    disp = displacement*normal
    offset = torch.stack([disp[:, 2]/(w-1)*2, disp[:, 1]/(h-1)*2, disp[:, 0]/(d-1)*2], -1)
    warped = F.grid_sample(base, grid+offset, mode='bilinear', padding_mode='border', align_corners=True)
    zero_warp = F.grid_sample(base, grid, mode='bilinear', padding_mode='border', align_corners=True)
    changed = (base+gate.abs()*.15*torch.tanh((intensity+(warped-zero_warp))/.15)).clamp(-1, 1)
    return torch.where(gate != 0, changed, base)


def dependencies(a):
    paths = {'implementation': Path(__file__), 'architecture': Path(architecture.__file__),
        'trial_protocol': a.trial/'PROTOCOL.json', 'trial_selection': a.trial/'SELECTION.json',
        'trial_head': a.trial/'B3_boundary_seed20260920/head.pt', 'control_head': a.trial/'B1_original_seed20260920/head.pt',
        'branch_protocol': a.branch/'PROTOCOL.json', 'branch_weights': a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt',
        'branch_result': a.branch/'RESULT.json', 'recombination_protocol': a.recombination/'PROTOCOL.json',
        'recombination_result': a.recombination/'RESULT.json', 'predictor': Path(predictor.__file__),
        'fit_statistics': Path(__file__).with_name('diagnose_transport_fit.py'),
        'normal_and_summarizer': Path(__file__).with_name('diagnose_edge_position.py'),
        'contour': Path(__file__).with_name('independent_boundary_metrics.py')}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    br = json.loads((a.branch/'PROTOCOL.json').read_text()); result = json.loads((a.branch/'RESULT.json').read_text())
    recombination = json.loads((a.recombination/'RESULT.json').read_text())
    if (br['fit_check'] != spec['splits']['fit'][1::2] or br['fit_solve'] != spec['splits']['fit'][::2]
            or result['protocol_sha256'] != sha(a.branch/'PROTOCOL.json')
            or result['baseline_weights_maxabs_difference'] != 0
            or recombination['protocol_sha256'] != sha(a.recombination/'PROTOCOL.json')
            or recombination['status'] != 'FIT_ONLY_FIXED_TRIAL12_HEAD_REPLACEMENT'
            or json.loads((a.trial/'SELECTION.json').read_text())['selected'] is not None):
        raise RuntimeError('Prior evidence/split mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_TRIAL12_DISPLACEMENT_FIT_COMPARISON',
        'hashes': dependencies(a), 'sources': br['fit_check'], 'arms': ARMS,
        'generated_variant': 0, 'optimizer_updates': 0, 'new_fits': 0,
        'composition': 'All displacement fields combined with the same trial12 raw intensity, normal, gate and single0.15tanh cap. Only B0/control07 are external references. Analytic predictions use stored676-coefficient heads and their original clamp[-1,1]; learned displacement keeps originaltanh.',
        'branch_inner_ridge': 'Own-branch analytic inner displacement with actual trial12 shared outer; exactly unchanged gate<=0 output compared with trial12.',
        'fit_statistics': 'Original B0 residual displacement target on editable inner/outer side, canonical ridge-weighted MSE, strength*abs(derivative)-weighted absolute error, amplitude, direction, saturation and signed error. Source intensities score only; no inference use or coefficient solve.',
        'formal_supervision': 'Additionally score the exact trial12 torch derivative/label and weighting for each fixed displacement; never use the evaluation contour as a target.',
        'reproduction': 'Explicit composition must reproduce actual trial12 forward exactly for every input. Normals match original analytic helper exactly. Protected output exact and cumulative cap/finite assertions.',
        'limits': 'Adaptive16fit-check only. Analytic coefficients fit16 other sources, trial12 trainedall32. Prediction bound/nonlinearity and optimization objectives differ, and full branch analytic outer is purpose-specific. Not equal-data generalization or isolated optimizer causality. No tune/audit, training, diversity screen or model promotion.'})


def load_model(a, head, arm):
    path = a.trial/f'{arm}_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model = architecture.BranchTransportAdapter(head).eval(); model.delta.load_state_dict(ck['delta_state']); return model


def run(a):
    shared.setup(); private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['sources'] != spec['splits']['fit'][1::2] or reg['arms'] != ARMS: raise RuntimeError('Fit scope changed')
    stored = torch_read(a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if stored['protocol_sha256'] != sha(a.branch/'PROTOCOL.json'): raise RuntimeError('Weights identity mismatch')
    weights = stored['weights']
    if set(weights) != {'pooled', 'paired', 'generated'} or any(w.shape != (2, 676) or not np.isfinite(w).all() for w in weights.values()):
        raise RuntimeError('Unexpected analytic design')
    ae = shared.base_model(a); head = tail_model(ae)
    model = load_model(a, head, 'B3_boundary'); control = load_model(a, head, 'B1_original'); del ae, head
    records = generated.cache_records(a)
    rows = {p: {arm: [] for arm in ARMS} for p in architecture.PURPOSES}
    scores = {p: {arm: [] for arm in FIELDS} for p in architecture.PURPOSES}
    forward_parity = 0.; label_difference = 0.
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
            gn = gate[0, 0].cpu().numpy(); strength = abs(gn); normal_t = architecture.transport.TransportAdapter.normal(gate)
            target = item['target'][0].numpy(); target_t = item['target'][None].cuda()
            envelope = item['envelope'].numpy().astype(bool); lesion = item['lesion'][0].numpy().astype(bool)
            boundary = item['boundary'][0].numpy().astype(bool); boundary_t = item['boundary'][None].cuda().float()
            outer = item['outer_band'].numpy().astype(bool); reference, _ = otsu_contour(target)
            support = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); x = torch.cat([f, gate], 1); base_t = torch.tanh(model.base(f)); base = base_t[0, 0].cpu().numpy()
                raw = model.delta.intensity(x); intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])
                extras, normal, derivative = predictor.geometry_inputs(base, envelope)
                if not np.array_equal(normal, normal_t[0].cpu().numpy()): raise RuntimeError('Normal convention changed')
                actual = model.delta.displacement(x, gate, purpose=purpose)
                pooled = torch.from_numpy(predictor.predict_displacement(f, gate, extras, weights['pooled']))[None, None].to(f.device)
                own = torch.from_numpy(predictor.predict_displacement(f, gate, extras, weights[purpose]))[None, None].to(f.device)
                fields = {'trial12': actual, 'intensity12_only': torch.zeros_like(actual), 'pooled_ridge': pooled,
                          'branch_ridge': own, 'branch_inner_ridge': torch.where(gate > 0, own, actual)}
                images = {'B0': base, 'control07': control(f, gate, purpose=purpose)[0, 0].cpu().numpy()}
                # Labels enter only the scores below, after all fields have been predicted.
                label = predictor.displacement_label(base, target, derivative)
                derivative_t = architecture.supervised.normal_derivative(base_t, normal_t)
                label_t = architecture.supervised.displacement_target(base_t, target_t, derivative_t)
                label_difference = max(label_difference, float(abs(label-label_t[0, 0].cpu().numpy()).max()))
                weight_t = gate.abs()*boundary_t*derivative_t.abs()
                for arm, field in fields.items():
                    if not torch.isfinite(field).all() or float(field.abs().max()) > 1.+1e-6: raise RuntimeError('Invalid displacement')
                    output = compose(base_t, intensity, field, normal_t, gate)
                    images[arm] = output[0, 0].cpu().numpy(); prediction = field[0, 0].cpu().numpy(); score = {}
                    for side, mask in [('inner', gn > 0), ('outer', gn < 0)]:
                        metrics = fit_statistics(prediction, label, derivative, strength, mask)
                        metrics.update(label_absmean=float(abs(label[mask]).mean()),
                            prediction_std=float(prediction[mask].std()), label_std=float(label[mask].std()),
                            prediction_saturated_fraction=float((abs(prediction[mask]) >= .95).mean()),
                            signed_error_mean=float((prediction-label)[mask].mean()))
                        region = gate > 0 if side == 'inner' else gate < 0
                        metrics['formal_supervision_contribution'] = float((weight_t*abs(field-label_t)*region).sum()/(boundary_t*(gate != 0)).sum().clamp_min(1.))
                        score.update({side+'_'+key: v for key, v in metrics.items()})
                    scores[purpose][arm].append(score)
                direct = model(f, gate, purpose=purpose)[0, 0].cpu().numpy()
                difference = float(abs(direct-images['trial12']).max()); forward_parity = max(forward_parity, difference)
                if difference != 0: raise RuntimeError('Actual12 forward not exactly reproduced')
                if not np.array_equal(images['branch_inner_ridge'][gn <= 0], images['trial12'][gn <= 0]): raise RuntimeError('Unchanged outer side differs')
                values = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[gn == 0], base[gn == 0]) or (abs(array-base)-.15*strength).max() > 1e-6: raise RuntimeError('Protection/cap/finite failed')
                    contour, _ = otsu_contour(array); geometry = compare_contours(contour, reference)
                    values[arm] = {'boundary_l1': float(abs(array-target)[boundary].mean()), 'outer_l1': float(abs(array-target)[outer].mean()),
                        'asd': geometry['independent_asd_vox'], 'hd95': geometry['independent_hd95_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-support.mean()))}
                for arm, value in values.items():
                    row = dict(value)
                    for ref in ['B0', 'control07', 'trial12']: row.update({key+'_ratio_vs_'+ref: v/max(values[ref][key], 1e-8) for key, v in value.items()})
                    rows[purpose][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows, 'fit_scores': scores})
            print(f'BRANCH FIT CHECK {n}/{len(reg["sources"])}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_TRIAL12_VS_STORED_ANALYTIC_DISPLACEMENT', 'n_fit_sources': len(reg['sources']),
        'optimizer_updates': 0, 'new_fits': 0, 'actual12_forward_maxabs_difference': forward_parity,
        'numpy_vs_formal_label_maxabs_difference': label_difference, 'normal_exact': True, 'unchanged_outer_side_exact': True,
        'protection_and_cap': 'PASS', 'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'fit_scores': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in scores.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'branch', 'recombination', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
