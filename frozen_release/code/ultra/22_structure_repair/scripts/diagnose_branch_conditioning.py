"""Fit-only feature covariance and normalized joint-gradient direction audit.

Estimate a fixed inner-head reparameterization from input/derivative moments,
without displacement labels. Do not update weights or select a step size.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_branch_transport_trial as architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
from diagnose_branch_fit import load_model
from diagnose_branch_objective import components
from diagnose_linear_capacity import design_rows, SAMPLE_PER_SIDE, RIDGE
from diagnose_edge_position import summarize
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from server_diagnosis import dump, sha


def feature_transform(gram, mass, ridge=RIDGE):
    """B with B.T@(G+ridge*diag(scales^2,unpenalized intercept))@B=I."""
    gram = np.asarray(gram, np.float64)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.shape[0] < 2:
        raise ValueError('Expected square feature-plus-intercept moment matrix')
    if not np.isfinite(gram).all() or not np.isfinite(mass) or mass <= 0 or ridge <= 0:
        raise ValueError('Invalid moments/regularization')
    if not np.allclose(gram, gram.T, atol=1e-10, rtol=1e-10): raise ValueError('Nonsymmetric moments')
    moment = gram/mass
    scales = np.sqrt(np.maximum(np.diag(moment), 1e-12)); scales[-1] = 1.
    normalized = moment/scales[:, None]/scales[None, :]
    penalty = np.eye(len(scales))*ridge; penalty[-1, -1] = 0.
    eigenvalues, vectors = np.linalg.eigh(normalized+penalty)
    if eigenvalues[0] <= 0: raise ValueError('Regularized feature moments not positive definite')
    transform = ((vectors/np.sqrt(eigenvalues)[None, :])@vectors.T)/scales[:, None]
    regularized = moment+penalty*scales[:, None]*scales[None, :]
    parity = float(abs(transform.T@regularized@transform-np.eye(len(scales))).max())
    if parity > 1e-6 or not np.isfinite(transform).all(): raise ValueError('Whitening parity failed')
    raw_eigenvalues = np.linalg.eigvalsh(normalized)
    rank = int((raw_eigenvalues > max(raw_eigenvalues[-1], 1.)*1e-8).sum())
    stats = {'dimension': len(scales), 'normalized_rank_tolerance1e8': rank,
        'normalized_min_eigenvalue': float(raw_eigenvalues[0]), 'normalized_max_eigenvalue': float(raw_eigenvalues[-1]),
        'regularized_condition_number': float(eigenvalues[-1]/eigenvalues[0]),
        'feature_rms_min': float(scales[:-1].min()), 'feature_rms_max': float(scales[:-1].max()),
        'whitening_maxabs': parity}
    return transform, moment, stats


def unit_functional_direction(direction, moment):
    direction = np.asarray(direction, np.float64)
    squared = float(direction@moment@direction)
    if squared <= 1e-24 or not np.isfinite(squared): raise ValueError('Degenerate prediction direction')
    return direction/np.sqrt(squared), float(np.sqrt(squared))


def alignment(first, second, moment):
    a, _ = unit_functional_direction(first, moment); b, _ = unit_functional_direction(second, moment)
    return {'parameter_cosine': float(first@second/(np.linalg.norm(first)*np.linalg.norm(second))),
            'sampled_raw_prediction_cosine': float(a@moment@b)}


def dependencies(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
        'candidate': a.trial/'B3_boundary_seed20260920/head.pt',
        'branch_protocol': a.branch/'PROTOCOL.json', 'branch_weights': a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt',
        'objective_protocol': a.objective/'PROTOCOL.json', 'objective_result': a.objective/'RESULT.json',
        'objective_cases': a.objective/'CASES_PRIVATE.json',
        'objective_helper': Path(__file__).with_name('diagnose_branch_objective.py'),
        'design_helper': Path(__file__).with_name('diagnose_linear_capacity.py'),
        'architecture': Path(architecture.__file__), 'generated': Path(generated.__file__),
        'supervision': Path(architecture.supervised.__file__),
        'separated': Path(__file__).with_name('repair_separated_trial.py'),
        'decoder': Path(__file__).with_name('repair_decoder_trial.py')}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    previous = json.loads((a.objective/'RESULT.json').read_text())
    reg = json.loads((a.objective/'PROTOCOL.json').read_text())
    if (previous['status'] != 'FIT_ONLY_FIXED_INNER_JOINT_OBJECTIVE_AUDIT'
            or previous['protocol_sha256'] != sha(a.objective/'PROTOCOL.json')
            or reg['sources'] != spec['splits']['fit'][1::2] or previous['n_fit_sources'] != 16
            or previous['protection_and_cap'] != 'PASS'):
        raise RuntimeError('Completed matched joint-objective comparison required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_INNER_FEATURE_CONDITIONING_AUDIT',
        'hashes': dependencies(a), 'fit_solve': spec['splits']['fit'][::2], 'fit_check': reg['sources'],
        'seed': 20260922, 'generated_variant': 0, 'sample_per_source_per_purpose': SAMPLE_PER_SIDE,
        'ridge': RIDGE, 'optimizer_updates': 0, 'coefficient_fits': 0, 'direction_steps': 0,
        'covariance': 'Only inner editable source-condition voxels. Sample2048 without replacement per source/purpose; input25channel3cubed+intercept moments weighted by gate^2*(formal B0 normal derivative^2+0.01^2). No target MRI or displacement labels enter moments. Use original feature-RMS scaling/ridge0.001, unpenalized intercept; symmetric inverse-square-root of standardized regularized moments.',
        'gradients': 'Exact full trial12 objective per purpose at unchanged final12. Average gradients across16fit-solve; compare negative raw mean gradient and B B^T preconditioned negative gradient. Normalize both to unit raw-inner-prediction RMS on the same unregularized solve moments before comparing objective directional derivatives on16fit-check.',
        'analytic_reference': 'Only report direction alignment toward the existing analytic inner coefficients, in parameter and sampled function metrics. Do not load these coefficients as model parameters, targets or initialization.',
        'checks': 'Prior per-source actual12 component losses reproduce to2e-7; matrix whitening identity to1e-6; original model parameters exact; protection/cap. Save matrices privately with protocol hash.',
        'decision': 'Assess input conditioning and direction transfer before any new fixed-budget reparameterization experiment. Per-source check derivatives and their mean determine whether preconditioning is supported; neither covariance spectrum nor positive-definite training descent alone proves quality gains.',
        'limits': 'Adaptive original16/16fit, generated variant0, current12 already sawall32. Input statistics are label-free, but formal gradient uses original supervised fit targets. No optimizer-state reconstruction or step-size tuning, actual parameter update, image quality/safety claim, tune/audit or promotion.'})


def run(a):
    shared.setup(); private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope changed')
    old = json.loads((a.objective/'CASES_PRIVATE.json').read_text())
    if old['sources'] != reg['fit_check']: raise RuntimeError('Prior source order changed')
    analytic = torch_read(a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if analytic['protocol_sha256'] != sha(a.branch/'PROTOCOL.json'): raise RuntimeError('Analytic identity changed')
    ae = shared.base_model(a); model = load_model(a, tail_model(ae), 'B3_boundary'); del ae
    model.requires_grad_(False)
    for head in model.delta.inner_transport.values(): head.requires_grad_(True)
    snapshot = {key: value.detach().clone() for key, value in model.state_dict().items()}
    records = generated.cache_records(a); rng = np.random.default_rng(reg['seed'])
    grams = {p: np.zeros((676, 676), np.float64) for p in architecture.PURPOSES}
    masses = {p: 0. for p in architecture.PURPOSES}
    gsum = {p: np.zeros(676, np.float64) for p in architecture.PURPOSES}
    samples = {p: 0 for p in architecture.PURPOSES}; matrices = {}; directions = {}; stats = {}; rows = {p: [] for p in architecture.PURPOSES}
    reproduction = 0.
    for split in ['fit_solve', 'fit_check']:
        for n, source in enumerate(reg[split], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
            gn = gate[0, 0].cpu().numpy(); coords = np.argwhere(gn > 0)
            batch = {key: item[key][None].cuda().float() for key in ['target', 'lesion', 'boundary', 'far', 'interior']}
            outer = item['outer_band'][None, None].cuda().float(); gen = generated.generated_item(a, spec, source, records)
            for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda()
                with torch.no_grad():
                    base = torch.tanh(model.base(f))
                    if split == 'fit_solve':
                        derivative = architecture.supervised.normal_derivative(base, architecture.transport.TransportAdapter.normal(gate))[0, 0].cpu().numpy()
                        chosen = coords[rng.choice(len(coords), min(SAMPLE_PER_SIDE, len(coords)), replace=False)]
                        ix = tuple(chosen.T); x = design_rows(feature.numpy(), gn, chosen)
                        strength = abs(gn[ix]).astype(np.float64)*np.sqrt(derivative[ix].astype(np.float64)**2+.01**2)
                        weighted = x*strength[:, None]; grams[purpose] += weighted.T@weighted
                        masses[purpose] += float(strength@strength); samples[purpose] += len(chosen)
                prediction, parts = components(model, f, gate, batch, outer, purpose); parts['total'] = sum(parts.values())
                if not torch.isfinite(prediction).all() or not torch.equal(prediction[gate == 0], base[gate == 0]) or float((abs(prediction-base)-.15*abs(gate)).max()) > 1e-6:
                    raise RuntimeError('Finite/protection/cap failed')
                parameters = tuple(model.delta.inner_transport[purpose].parameters())
                if split == 'fit_solve':
                    gs = torch.autograd.grad(parts['total'], parameters)
                    gsum[purpose] += np.concatenate([g.detach().cpu().double().numpy().ravel() for g in gs])
                else:
                    row = {}
                    for component, value in parts.items():
                        previous = old['metrics'][purpose][n-1]['trial12_'+component]
                        reproduction = max(reproduction, abs(float(value.detach())-previous))
                        if reproduction > 2e-7: raise RuntimeError('Joint loss reproduction failed')
                        gs = torch.autograd.grad(value, parameters, retain_graph=component != 'total')
                        vector = np.concatenate([g.detach().cpu().double().numpy().ravel() for g in gs])
                        for name, direction in directions[purpose].items(): row[name+'_'+component+'_derivative'] = float(vector@direction)
                    rows[purpose].append(row)
            dump(a.out/'PROGRESS_PRIVATE.json', {'stage': split, 'sources_completed': n, 'source_count': len(reg[split])})
            if split == 'fit_check': dump(a.out/'CASES_PRIVATE.json', {'sources': reg[split][:n], 'metrics': rows})
            print(f'INNER CONDITIONING {split} {n}/{len(reg[split])}', flush=True)
        if split == 'fit_solve':
            for purpose in architecture.PURPOSES:
                transform, moment, info = feature_transform(grams[purpose], masses[purpose], reg['ridge'])
                gradient = gsum[purpose]/len(reg[split]); raw = -gradient; conditioned = -(transform@(transform.T@gradient))
                head = model.delta.inner_transport[purpose]
                theta = np.concatenate([p.detach().cpu().double().numpy().ravel() for p in head.parameters()])
                reference = np.asarray(analytic['weights'][purpose][0], np.float64)-theta
                directions[purpose] = {}
                for name, direction in [('raw', raw), ('conditioned', conditioned)]:
                    direction, rms = unit_functional_direction(direction, moment); directions[purpose][name] = direction
                    info[name+'_unnormalized_prediction_rms'] = rms
                    info[name+'_normalized_solve_total_derivative'] = float(gradient@direction)
                    info.update({name+'_toward_analytic_'+key: value for key, value in alignment(direction, reference, moment).items()})
                matrices[purpose] = {'transform': transform, 'moment': moment, 'mean_gradient': gradient, 'directions': directions[purpose]}; stats[purpose] = info
            torch.save({'status': 'FIT_DIAGNOSTIC_NOT_CANDIDATE', 'matrices': matrices, 'protocol_sha256': sha(a.out/'PROTOCOL.json')}, a.out/'PRECONDITIONER_PRIVATE.pt')
    if any(not torch.equal(value, snapshot[key]) for key, value in model.state_dict().items()): raise RuntimeError('Original weights changed')
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_INNER_FEATURE_CONDITIONING_AUDIT', 'n_fit_solve': 16, 'n_fit_check': 16,
        'optimizer_updates': 0, 'coefficient_fits': 0, 'direction_steps': 0, 'sample_counts': samples,
        'input_moments': stats, 'check_directional_derivatives': {p: summarize(v) for p, v in rows.items()},
        'check_mean_derivatives': {p: {key: float(np.mean([row[key] for row in values])) for key in values[0]} for p, values in rows.items()},
        'check_negative_counts': {p: {key: sum(int(row[key] < 0) for row in values) for key in values[0]} for p, values in rows.items()},
        'conditioned_more_negative_counts': {p: {component: sum(int(row['conditioned_'+component+'_derivative'] < row['raw_'+component+'_derivative']) for row in values)
            for component in (['original', 'boundary', 'displacement', 'total'] if p == 'paired' else ['background', 'structure', 'displacement', 'total'])} for p, values in rows.items()},
        'component_loss_reproduction_maxabs': reproduction, 'fixed_parameters_exact': True, 'protection_and_cap': 'PASS',
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'branch', 'objective', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
