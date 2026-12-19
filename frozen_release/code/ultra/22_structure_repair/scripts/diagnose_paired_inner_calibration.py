"""Fit-only paired inner-intensity capacity with fixed trial13 transport.

One residual ridge fit on16 original fit-solve subjects and check on16 others.
This is a conditional-capacity diagnostic, not a new accepted generation model.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import torch.nn.functional as F
import repair_conditioned_transport_trial as conditioned
import repair_branch_transport_trial as branch
import repair_gated_trial as shared
from diagnose_branch_fit import compose, load_model
from diagnose_linear_capacity import design_rows, inverse_target, solve_system, SAMPLE_PER_SIDE, RIDGE
from diagnose_edge_position import summarize
from repair_decoder_trial import protocol, private_path, tail_model, full_loss, roi_mean
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha

ARMS = ['B0', 'control07', 'trial13', 'paired_inner_calibration']


def raw_transport_change(base, field, normal):
    b, _, d, h, w = base.shape
    zz, yy, xx = torch.meshgrid(torch.arange(d, device=base.device), torch.arange(h, device=base.device), torch.arange(w, device=base.device), indexing='ij')
    grid = torch.stack([xx/(w-1)*2-1, yy/(h-1)*2-1, zz/(d-1)*2-1], -1)[None].expand(b, -1, -1, -1, -1)
    disp = field*normal
    offset = torch.stack([disp[:, 2]/(w-1)*2, disp[:, 1]/(h-1)*2, disp[:, 0]/(d-1)*2], -1)
    return F.grid_sample(base, grid+offset, mode='bilinear', padding_mode='border', align_corners=True)-F.grid_sample(base, grid, mode='bilinear', padding_mode='border', align_corners=True)


def dependencies(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
        'candidate': a.trial/'B3_boundary_seed20260920/head.pt', 'control': a.trial/'B1_original_seed20260920/head.pt',
        'selection': a.trial/'SELECTION.json', 'verification': a.trial/'VERIFICATION.json',
        'supplemental': a.trial/'SUPPLEMENTAL_SAFETY.json', 'previous_comparison': a.trial/'PREVIOUS_TRIAL_COMPARISON.json',
        'architecture': Path(branch.__file__), 'conditioned_architecture': Path(conditioned.__file__),
        'linear_helper': Path(__file__).with_name('diagnose_linear_capacity.py'),
        'composer': Path(__file__).with_name('diagnose_branch_fit.py'),
        'decoder': Path(__file__).with_name('repair_decoder_trial.py'),
        'contour': Path(__file__).with_name('independent_boundary_metrics.py')}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); conditioned.install(a.trial); spec = protocol(a.trial)
    select = json.loads((a.trial/'SELECTION.json').read_text())
    verified = json.loads((a.trial/'VERIFICATION.json').read_text())
    supplemental = json.loads((a.trial/'SUPPLEMENTAL_SAFETY.json').read_text())
    comparison = json.loads((a.trial/'PREVIOUS_TRIAL_COMPARISON.json').read_text())
    failed = [k for k, value in select['results']['B3_boundary']['checks'].items() if not value]
    if (select['selected'] is not None or failed != ['beats_equal_budget_control'] or not select['expanded_checks']['pass']
            or not verified['records_verified'] or not verified['native_fold_recomputed_exact']
            or verified['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or not all(supplemental['checks'].values()) or any(comparison['unchanged_metric_reproduction'].values())):
        raise RuntimeError('Completed trial13 screen required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_PAIRED_INNER_INTENSITY_CAPACITY',
        'hashes': dependencies(a), 'fit_solve': spec['splits']['fit'][::2], 'fit_check': spec['splits']['fit'][1::2],
        'seed': 20260922, 'sample_per_source': SAMPLE_PER_SIDE, 'ridge': RIDGE, 'arms': ARMS,
        'optimizer_updates': 0, 'coefficient_fits': 1, 'fitted_coefficients': 676, 'purpose': 'paired_only',
        'predictor': 'Same existing25channel3cubed input plus intercept. Single paired residual linear ridge on inner gate>0 voxels;2048 samples/source without replacement, gate^2 weights, original feature RMS normalization/ridge0.001, unpenalized intercept.',
        'target': 'Inverse original0.15tanh cap with desired normalized correction clipped+/-0.95, minus fixed13 raw intensity and actual13 predicted warp change. MRI supplies fitting labels and scores only, never prediction input. All displacements and original outer intensity stay fixed.',
        'composition': 'Add one predicted raw intensity residual only at gate>0, then apply original single cumulative cap. Exact original13 forward/raw decomposition and gate<=0 output required; native total paired objective is also scored without using its evaluation contour as a target.',
        'decision': 'Test whether a separate paired inner-intensity mapping has remaining cross-source capacity with current transport fixed. Does not identify conflict versus conditioning or justify warm-start/deploying diagnostic weights.',
        'limits': 'Adaptive16/16fit diagnosis; base/trial13 sawall32, residual fit sees16. One fixed ridge, no search, tune/audit, generated inference or full model safety/promotion. This changes purpose capacity conceptually, not a registered new training trial. Generated diversity decline in13 remains relevant to any later full candidate.'})


def run(a):
    shared.setup(); private_path(a.out); conditioned.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope changed')
    ae = shared.base_model(a); head = tail_model(ae); model = load_model(a, head, 'B3_boundary'); control = load_model(a, head, 'B1_original'); del ae, head
    rng = np.random.default_rng(reg['seed']); gram = np.zeros((676, 676), np.float64); cross = np.zeros(676, np.float64)
    mass = 0.; samples = 0; parity = 0.; rows = {arm: [] for arm in ARMS}; fits = []; clipped = []
    def decode(item):
        nonlocal parity
        gate = branch.transport.transport_gate(item); normal = branch.transport.TransportAdapter.normal(gate)
        f = item['features'][None].cuda(); x = torch.cat([f, gate], 1); base = torch.tanh(model.base(f))
        raw = model.delta.intensity(x); intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])
        field = model.delta.displacement(x, gate, purpose='paired'); warp = raw_transport_change(base, field, normal)
        composed = compose(base, intensity, field, normal, gate)
        direct = model(f, gate, purpose='paired')
        reconstructed = torch.where(gate != 0, (base+abs(gate)*.15*torch.tanh((intensity+warp)/.15)).clamp(-1, 1), base)
        parity = max(parity, float(abs(composed-direct).max()), float(abs(reconstructed-direct).max()))
        if parity != 0: raise RuntimeError('Fixed13 raw/forward decomposition not exact')
        return f, x, gate, normal, base, intensity, field, warp, direct
    with torch.no_grad():
        for n, source in enumerate(reg['fit_solve'], 1):
            item = shared.cache_item(spec, source, 'fit')
            f, x, gate, normal, base, intensity, field, warp, _ = decode(item)
            gn = gate[0, 0].cpu().numpy(); bn = base[0, 0].cpu().numpy(); target = item['target'][0].numpy()
            coords = np.argwhere(gn > 0); chosen = coords[rng.choice(len(coords), min(SAMPLE_PER_SIDE, len(coords)), replace=False)]; ix = tuple(chosen.T)
            desired = (target-bn)/np.maximum(abs(gn)*.15, 1e-8)
            label = inverse_target(target, bn, gn)-intensity[0, 0].cpu().numpy()-warp[0, 0].cpu().numpy()
            design = design_rows(item['features'].numpy(), gn, chosen); strength = abs(gn[ix]).astype(np.float64)
            wx = design*strength[:, None]; wy = label[ix].astype(np.float64)*strength
            gram += wx.T@wx; cross += wx.T@wy; mass += float(strength@strength); samples += len(chosen)
            clipped.append({'inverse_target_clipped_fraction': float((abs(desired[gn > 0]) >= .95).mean())})
            print(f'PAIRED INNER INTENSITY SOLVE {n}/16', flush=True)
        beta, residual = solve_system(gram, cross, mass)
        torch.save({'status': 'PAIRED_FIT_DIAGNOSTIC_NOT_CANDIDATE', 'coefficients': beta,
                    'protocol_sha256': sha(a.out/'PROTOCOL.json')}, a.out/'CALIBRATION_WEIGHTS_PRIVATE.pt')
        kernel = torch.as_tensor(beta[:-1].reshape(1, 25, 3, 3, 3), device='cuda', dtype=torch.float32)
        bias = torch.as_tensor(beta[-1:], device='cuda', dtype=torch.float32)
        for n, source in enumerate(reg['fit_check'], 1):
            item = shared.cache_item(spec, source, 'fit')
            f, x, gate, normal, base, intensity, field, warp, direct = decode(item)
            delta = F.conv3d(x, kernel, bias, padding=1)
            changed_i = intensity+torch.where(gate > 0, delta, torch.zeros_like(delta))
            candidate = compose(base, changed_i, field, normal, gate)
            if not torch.equal(candidate[gate <= 0], direct[gate <= 0]): raise RuntimeError('Outer/protected output changed')
            batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
            target = item['target'][0].numpy(); reference, _ = otsu_contour(target)
            boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            gn = gate[0, 0].cpu().numpy(); editable_inner = boundary & (gn > 0)
            outputs = {'B0': base, 'control07': control(f, gate, purpose='paired'), 'trial13': direct, 'paired_inner_calibration': candidate}
            values = {}
            for arm, output in outputs.items():
                if not torch.isfinite(output).all() or not torch.equal(output[gate == 0], base[gate == 0]) or float((abs(output-base)-.15*abs(gate)).max()) > 1e-6:
                    raise RuntimeError('Finite/protection/cap failed')
                array = output[0, 0].cpu().numpy(); error = abs(array-target); contour, _ = otsu_contour(array)
                geometric = compare_contours(contour, reference)
                original, _ = full_loss(output, batch, 'B1_original')
                photo = original+roi_mean(abs(output-batch['target']), batch['boundary'])
                values[arm] = {'boundary_l1': float(error[boundary].mean()), 'outer_l1': float(error[outer].mean()),
                    'global_l1': float(error.mean()), 'inner_boundary_contribution': float(error[editable_inner].sum()/max(boundary.sum(), 1)),
                    'asd': geometric['independent_asd_vox'], 'hd95': geometric['independent_hd95_vox'],
                    'paired_original_objective': float(original), 'paired_photometric_objective': float(photo)}
            for arm, value in values.items():
                row = dict(value)
                for ref in ['B0', 'control07', 'trial13']: row.update({k+'_ratio_vs_'+ref: v/max(values[ref][k], 1e-8) for k, v in value.items()})
                rows[arm].append(row)
            bn = base[0, 0].cpu().numpy(); wn = abs(gn); mask = gn > 0
            label = inverse_target(target, bn, gn)-intensity[0, 0].cpu().numpy()-warp[0, 0].cpu().numpy()
            prediction = delta[0, 0].cpu().numpy(); denom = max(float((wn**2)[mask].sum()), 1e-12)
            fits.append({'zero_weighted_mse': float((wn**2*label**2)[mask].sum()/denom),
                'calibration_weighted_mse': float((wn**2*(prediction-label)**2)[mask].sum()/denom),
                'prediction_absmean': float(abs(prediction[mask]).mean()), 'label_absmean': float(abs(label[mask]).mean())})
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['fit_check'][:n], 'metrics': rows, 'residual_fits': fits})
            print(f'PAIRED INNER INTENSITY CHECK {n}/16', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_PAIRED_INNER_INTENSITY_CAPACITY', 'n_fit_solve': 16, 'n_fit_check': 16,
        'optimizer_updates': 0, 'coefficient_fits': 1, 'fitted_coefficients': 676, 'samples': samples,
        'solve_relative_residual': residual, 'actual13_raw_and_forward_maxabs': parity, 'unchanged_outer_exact': True,
        'protection_and_cap': 'PASS', 'training_target_clip': summarize(clipped), 'residual_fits': summarize(fits),
        'metrics': {arm: summarize(values) for arm, values in rows.items()},
        'calibration_better_counts': {key: sum(int(a[key] < b[key]) for a, b in zip(rows['paired_inner_calibration'], rows['trial13']))
                                      for key in ['boundary_l1', 'global_l1', 'asd', 'paired_original_objective', 'paired_photometric_objective']},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
