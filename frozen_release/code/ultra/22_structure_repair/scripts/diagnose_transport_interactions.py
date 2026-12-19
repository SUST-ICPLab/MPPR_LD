"""Matched fixed nonlinear response features for fit-only displacement prediction."""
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

EXTRA_DIM = 27
ARMS = ['B0', 'control07', 'linear_transport', 'response_interactions']


def response_features(feature, base, gate, derivative):
    """Inputs are exclusively decoder features/output and source-support geometry."""
    if feature.shape[0] != 24: raise RuntimeError('Expected24 decoder feature channels')
    sensitivity = derivative/(derivative**2+.01**2)
    centers = np.concatenate([feature, base[None], gate[None], np.ones_like(base)[None]], axis=0)
    return (centers*sensitivity[None]).astype(np.float32)


def augment(design, extras):
    return np.concatenate([design[:, :-1], extras.astype(np.float64), design[:, -1:]], axis=1)


def predict(feature, gate, extras, weights):
    device = feature.device
    kernel = torch.as_tensor(weights[:, :675].reshape(2, 25, 3, 3, 3), dtype=feature.dtype, device=device)
    bias = torch.as_tensor(weights[:, -1], dtype=feature.dtype, device=device)
    raw = torch.nn.functional.conv3d(torch.cat([feature, gate], 1), kernel, bias, padding=1)
    if weights.shape[1] == 676+EXTRA_DIM:
        tensor = torch.as_tensor(extras[None], device=device, dtype=feature.dtype)
        coefficients = torch.as_tensor(weights[:, 675:-1, None, None, None], device=device, dtype=feature.dtype)
        raw = raw+torch.nn.functional.conv3d(tensor, coefficients)
    elif weights.shape[1] != 676: raise RuntimeError('Unknown design')
    return torch.where(gate > 0, raw[:, :1], raw[:, 1:2]).clamp(-1, 1)[0, 0].cpu().numpy()


def hashes(a):
    return {key: sha(path) for key, path in {
        'implementation': Path(__file__), 'trial_protocol': a.trial/'PROTOCOL.json',
        'control': a.trial/'B3_boundary_seed20260920/head.pt', 'predictor': Path(predictor.__file__),
        'normal_helper': Path(__file__).with_name('diagnose_edge_position.py'),
        'linear_helper': Path(__file__).with_name('diagnose_linear_capacity.py'),
        'cap_helper': Path(__file__).with_name('diagnose_transport_cap.py'),
        'old_protocol': a.transport/'PROTOCOL.json',
        'old_weights': a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt'}.items()}


def register(a):
    private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    old = json.loads((a.transport/'PROTOCOL.json').read_text())
    if old['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Old diagnostic scope mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_RESPONSE_INTERACTION_DIAGNOSTIC',
        'hashes': hashes(a), 'fit_solve': spec['splits']['fit'][::2], 'fit_check': spec['splits']['fit'][1::2],
        'seed': 20260921, 'ridge': RIDGE, 'samples_per_side_per_branch': SAMPLE_PER_SIDE,
        'arms': ARMS, 'generated_variant': 0, 'optimizer_updates': 0,
        'designs': {'linear_transport': 676, 'response_interactions': 676+EXTRA_DIM},
        'extras': '27 fixed center features: [24 decoder features, baseline decoded intensity, signed original gate,1] each multiplied by d/(d^2+0.01^2), where d is original B0 half-voxel normal derivative. No extra learned layers, label-derived features or tuning.',
        'matched': 'Same original displacement labels, weights, samples, normalized ridge,16solve/16check and one common repair07 intensity plus original raw-sum tanh cap. Only design differs. Require original linear weights exact to1e-7.',
        'rationale': 'Additive geometry features previously failed. Test explicit interactions motivated by residual-to-displacement response, not width or training duration. Source MRI never enters feature construction.',
        'limits': 'Adaptive fit-only feasibility, no candidate selection, independent anatomy proof, tune/audit or diversity verification. Source intensity enters fit labels only; control intensity head sawall32fit sources.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != hashes(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope mismatch')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    cp = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(cp)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(cp) != json.loads((cp.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']: raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rng = np.random.default_rng(reg['seed'])
    grams = {arm: [np.zeros((dim, dim), np.float64) for _ in range(2)] for arm, dim in reg['designs'].items()}
    crosses = {arm: [np.zeros(dim, np.float64) for _ in range(2)] for arm, dim in reg['designs'].items()}
    sums = [0., 0.]; counts = [0, 0]
    with torch.no_grad():
        for n, source in enumerate(reg['fit_solve'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gn = gate[0, 0].cpu().numpy()
            target = item['target'][0].numpy(); envelope = item['envelope'].numpy().astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for feature in [item['features'], gen['features'][0]]:
                base = torch.tanh(model.base(feature[None].cuda()))[0, 0].cpu().numpy()
                _, _, derivative = predictor.geometry_inputs(base, envelope)
                extra = response_features(feature.numpy(), base, gn, derivative)
                label = predictor.displacement_label(base, target, derivative)
                for side in (0, 1):
                    coords = np.argwhere(gn > 0 if side == 0 else gn < 0); size = min(len(coords), SAMPLE_PER_SIDE)
                    coords = coords[rng.choice(len(coords), size, replace=False)]; ix = tuple(coords.T)
                    x = design_rows(feature.numpy(), gn, coords)
                    designs = {'linear_transport': x, 'response_interactions': augment(x, extra[:, ix[0], ix[1], ix[2]].T)}
                    strength = abs(gn[ix]).astype(np.float64)*np.sqrt(derivative[ix].astype(np.float64)**2+.01**2)
                    y = label[ix].astype(np.float64)*strength
                    for arm, design in designs.items():
                        design = design*strength[:, None]; grams[arm][side] += design.T@design; crosses[arm][side] += design.T@y
                    sums[side] += float((strength**2).sum()); counts[side] += size
            print(f'RESPONSE INTERACTION SOLVE {n}/16', flush=True)
    weights = {}; residuals = {}
    for arm in grams:
        solved = [solve_system(grams[arm][side], crosses[arm][side], sums[side]) for side in (0, 1)]
        weights[arm] = np.stack([s[0] for s in solved]); residuals[arm] = [s[1] for s in solved]
    old = torch_read(a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if old['protocol_sha256'] != sha(a.transport/'PROTOCOL.json'): raise RuntimeError('Old weight identity mismatch')
    difference = float(abs(weights['linear_transport']-old['weights']['linear_transport']).max())
    if difference > 1e-7: raise RuntimeError(f'Baseline solve mismatch: {difference}')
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
                f = feature[None].cuda(); base = torch.tanh(model.base(f))[0, 0].cpu().numpy()
                raw = model.delta(torch.cat([f, gate], 1)); intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])[0, 0].cpu().numpy()
                _, normal, derivative = predictor.geometry_inputs(base, envelope)
                extra = response_features(feature.numpy(), base, gn, derivative)
                images = {'B0': base, 'control07': model(f, gate)[0, 0].cpu().numpy()}
                for arm, beta in weights.items():
                    displacement = predict(f, gate, extra, beta)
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
            print(f'RESPONSE INTERACTION CHECK {n}/16', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_MATCHED_RESPONSE_INTERACTIONS', 'n_fit_solve': 16, 'n_fit_check': 16,
        'optimizer_updates': 0, 'samples_per_side': counts, 'baseline_weights_maxabs_difference': difference,
        'solve_relative_residuals': residuals,
        'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'protection_and_cap': 'PASS', 'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'transport', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
