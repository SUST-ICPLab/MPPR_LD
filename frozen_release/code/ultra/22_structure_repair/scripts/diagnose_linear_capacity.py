"""Bounded analytic ridge feasibility of the existing two-output linear adapter.

Only the 32 fit sources are used: even fit positions solve a single fixed ridge
system, odd positions check transfer. This uses source-intensity oracle targets
inside the gate and is NOT a registered repair candidate or promotion route.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from server_diagnosis import dump, sha, build_anatomical_support
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_generated_trial import verify_implementation, cache_records, generated_item
from independent_boundary_metrics import otsu_contour, compare_contours
from diagnose_edge_position import summarize

SAMPLE_PER_SIDE = 2048
RIDGE = .001


def design_rows(feature, gate, coordinates):
    """Conv3d channel-major kernel order, zero padding, appended intercept."""
    array = np.concatenate([feature, gate[None]], axis=0).astype(np.float32)
    padded = np.pad(array, ((0, 0), (1, 1), (1, 1), (1, 1)))
    blocks = [padded[:, coordinates[:, 0]+i, coordinates[:, 1]+j, coordinates[:, 2]+k].T
              for i, j, k in itertools.product(range(3), repeat=3)]
    rows = np.stack(blocks, axis=-1).reshape(len(coordinates), -1)
    return np.column_stack([rows, np.ones(len(rows), np.float32)]).astype(np.float64)


def inverse_target(target, base, gate):
    """Finite raw targets for the fixed 0.15 tanh cap; never used at inference."""
    desired = (target-base)/np.maximum(np.abs(gate)*.15, 1e-8)
    return .15*np.arctanh(np.clip(desired, -.95, .95))


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False); spec = verify_implementation(a.trial)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_ANALYTIC_CAPACITY_DIAGNOSTIC',
        'implementation_sha256': sha(Path(__file__)), 'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'fit_solve': spec['splits']['fit'][::2], 'fit_check': spec['splits']['fit'][1::2],
        'seed': 20260921, 'samples_per_side_per_branch_per_source': SAMPLE_PER_SIDE,
        'ridge_on_feature_rms_scaled_design': RIDGE, 'intercept_penalty': 0.,
        'target': 'Inverse tanh of clipped (source MRI-baseline)/(0.15*gate strength), clip at +/-0.95.',
        'sampling': 'Uniform without replacement among nonzero gate voxels per side; paired and generated variant0. Weight regression by squared gate strength.',
        'models': ['B0', 'repair06', 'analytic_ridge'],
        'selection': 'No hyperparameter, checkpoint or tune selection. One ridge coefficient, one solve; evaluate all 16 odd-position fit sources.',
        'limits': 'Diagnostic oracle intensity targets, including editable inner boundary texture. Not a deployable/accepted candidate or independent cohort. One analytic model does not establish global capacity bounds.'})


def solve_system(gram, cross, weight_sum):
    scales = np.sqrt(np.maximum(np.diag(gram)/weight_sum, 1e-12)); scales[-1] = 1.
    normalized = gram/scales[:, None]/scales[None, :]/weight_sum
    rhs = cross/scales/weight_sum
    penalty = np.eye(len(rhs))*RIDGE; penalty[-1, -1] = 0.
    beta = np.linalg.solve(normalized+penalty, rhs)/scales
    if not np.isfinite(beta).all(): raise RuntimeError('Nonfinite ridge solution')
    residual = float(np.linalg.norm((normalized+penalty)@(beta*scales)-rhs)/max(np.linalg.norm(rhs), 1e-12))
    if residual > 1e-8: raise RuntimeError('Inaccurate ridge solve')
    return beta, residual


def run(a):
    shared.setup(); private_path(a.out); spec = verify_implementation(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Registration changed')
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Split changed')
    records = cache_records(a); ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; checkpoint = torch_read(path)
    if checkpoint['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(checkpoint['delta_state']); rng = np.random.default_rng(reg['seed'])
    grams = [np.zeros((676, 676), np.float64) for _ in range(2)]
    crosses = [np.zeros(676, np.float64) for _ in range(2)]; sums = [0., 0.]; counts = [0, 0]
    with torch.no_grad():
        for n, source in enumerate(reg['fit_solve'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); gate_np = gate[0, 0].cpu().numpy()
            target = item['target'][0].numpy(); gen = generated_item(a, spec, source, records)
            for feature in [item['features'], gen['features'][0]]:
                base = torch.tanh(model.base(feature[None].cuda()))[0, 0].cpu().numpy()
                response = inverse_target(target, base, gate_np)
                for side in (0, 1):
                    coordinates = np.argwhere(gate_np > 0 if side == 0 else gate_np < 0)
                    size = min(len(coordinates), SAMPLE_PER_SIDE)
                    coordinates = coordinates[rng.choice(len(coordinates), size, replace=False)]
                    x = design_rows(feature.numpy(), gate_np, coordinates)
                    indices = tuple(coordinates.T); y = response[indices].astype(np.float64)
                    strength = abs(gate_np[indices]).astype(np.float64)
                    x *= strength[:, None]; y *= strength
                    grams[side] += x.T@x; crosses[side] += x.T@y
                    sums[side] += float((strength**2).sum()); counts[side] += size
            print(f'LINEAR SOLVE INPUT {n}/16', flush=True)
    beta = []; residuals = []
    for side in (0, 1):
        solution, residual = solve_system(grams[side], crosses[side], sums[side]); beta.append(solution); residuals.append(residual)
    analytic = GeometryAdapter(model.base)
    with torch.no_grad():
        analytic.delta.weight.copy_(torch.as_tensor(np.stack([v[:-1].reshape(25, 3, 3, 3) for v in beta]), device='cuda', dtype=torch.float32))
        analytic.delta.bias.copy_(torch.as_tensor([v[-1] for v in beta], device='cuda', dtype=torch.float32))
    torch.save({'status': 'FIT_ONLY_ANALYTIC_DIAGNOSTIC_NOT_CANDIDATE', 'delta_state': analytic.delta.cpu().state_dict(),
        'diagnostic_protocol_sha256': sha(a.out/'PROTOCOL.json')}, a.out/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt'); analytic.cuda()
    rows = {kind: {arm: [] for arm in reg['models']} for kind in ['paired', 'generated']}
    with torch.no_grad():
        for n, source in enumerate(reg['fit_check'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); protected = gate[0, 0].cpu().numpy() == 0
            target = item['target'][0].numpy(); boundary = item['boundary'][0].numpy().astype(bool)
            outer = item['outer_band'].numpy().astype(bool); lesion = item['lesion'][0].numpy().astype(bool)
            reference, _ = otsu_contour(target); reference_support = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); baseline = torch.tanh(model.base(f))[0, 0].cpu().numpy()
                arrays = {'B0': baseline, 'repair06': model(f, gate)[0, 0].cpu().numpy(), 'analytic_ridge': analytic(f, gate)[0, 0].cpu().numpy()}
                baseline_values = None
                for arm, array in arrays.items():
                    if not np.array_equal(array[protected], baseline[protected]) or np.max(abs(array-baseline)-.15*gate[0, 0].abs().cpu().numpy()) > 1e-6:
                        raise RuntimeError('Analytic protection/cap failed')
                    contour, _ = otsu_contour(array)
                    values = {'boundary_l1': float(abs(array-target)[boundary].mean()),
                              'outer_l1': float(abs(array-target)[outer].mean()),
                              'asd': compare_contours(contour, reference)['independent_asd_vox'],
                              'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-reference_support.mean()))}
                    if arm == 'B0': baseline_values = values.copy()
                    values.update({key+'_ratio': value/max(baseline_values[key], 1e-8) for key, value in values.copy().items()})
                    rows[kind][arm].append(values)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['fit_check'][:n], 'measurements': rows})
            print(f'LINEAR FIT CHECK {n}/16', flush=True)
    dump(a.out/'RESULT.json', {'status': 'ANALYTIC_FIT_CAPACITY_DIAGNOSTIC_NOT_CANDIDATE',
        'n_fit_solve': 16, 'n_fit_check': 16, 'samples_per_side': counts, 'linear_solve_relative_residuals': residuals,
        'metrics': {kind: {arm: summarize(values) for arm, values in arms.items()} for kind, arms in rows.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: parser.add_argument('--'+name, type=Path, required=True)
    a = parser.parse_args(); (register if a.mode == 'register' else run)(a)
