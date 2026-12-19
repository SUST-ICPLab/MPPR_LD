"""Fixed inner-weight endpoints and directional derivatives of trial12 losses.

This is not optimization or an Adam update reconstruction. The existing analytic
endpoint is compared under the exact current tanh architecture and joint losses.
"""
import argparse
import copy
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
from diagnose_edge_position import summarize
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha

ARMS = ['trial12', 'tanh_inner']


def direction_summary(gradients, directions):
    """Derivative for theta(t)=theta12+t*(theta_analytic-theta12)."""
    if len(gradients) != len(directions) or not gradients:
        raise ValueError('Gradient/direction groups must match')
    if any(g.shape != d.shape for g, d in zip(gradients, directions)):
        raise ValueError('Gradient/direction shapes must match')
    g = torch.cat([x.detach().cpu().double().flatten() for x in gradients])
    d = torch.cat([x.detach().cpu().double().flatten() for x in directions])
    if not torch.isfinite(g).all() or not torch.isfinite(d).all():
        raise ValueError('Nonfinite gradient or direction')
    gn = float(g.norm()); dn = float(d.norm()); dot = float(g@d)
    return {'derivative': dot, 'gradient_norm': gn, 'direction_norm': dn,
            'cosine': dot/max(gn*dn, 1e-30), 'cosine_defined': float(gn*dn > 1e-30)}


def dependencies(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
        'candidate': a.trial/'B3_boundary_seed20260920/head.pt',
        'weights': a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt', 'branch_protocol': a.branch/'PROTOCOL.json',
        'activation_protocol': a.activation/'PROTOCOL.json', 'activation_result': a.activation/'RESULT.json',
        'activation_cases': a.activation/'CASES_PRIVATE.json',
        'architecture': Path(architecture.__file__), 'generated': Path(generated.__file__),
        'supervision': Path(architecture.supervised.__file__),
        'separated': Path(__file__).with_name('repair_separated_trial.py'),
        'decoder': Path(__file__).with_name('repair_decoder_trial.py'),
        'loader': Path(__file__).with_name('diagnose_branch_fit.py'),
        'summarizer': Path(__file__).with_name('diagnose_edge_position.py')}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    previous = json.loads((a.activation/'RESULT.json').read_text())
    reg = json.loads((a.activation/'PROTOCOL.json').read_text())
    if (previous['status'] != 'FIT_ONLY_FIXED_INNER_ACTIVATION_AND_LABEL_NUMERICS'
            or previous['protocol_sha256'] != sha(a.activation/'PROTOCOL.json')
            or previous['n_fit_sources'] != 16 or reg['sources'] != spec['splits']['fit'][1::2]
            or previous['direct_tanh_replacement_maxabs'] > 2e-7
            or previous['prior_metrics_maxabs_difference'] > 2e-7
            or previous['protection_and_cap'] != 'PASS'):
        raise RuntimeError('Completed activation comparison required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_INNER_OBJECTIVE_AUDIT',
        'hashes': dependencies(a), 'sources': reg['sources'], 'arms': ARMS,
        'generated_variant': 0, 'optimizer_updates': 0, 'new_fits': 0,
        'endpoints': 'Actual trial12 versus same stored own-branch analytic inner coefficients in trial12 tanh architecture. Intensity, outer, normal, gate and cumulative cap fixed.',
        'objectives': 'Exact trial12 paired full_loss(B1_original)+boundary L1+displacement supervision, or generated editable outer L1+same-side coarse structure+displacement supervision. Decompose each component with its unchanged original coefficient.',
        'direction': 'At trial12 only, autograd directional derivative toward the existing analytic inner coefficients, separately for each component and summed joint loss. No step size selection, interpolation sweep, optimizer update or new fit.',
        'reproduction': 'Both endpoints reproduce prior boundary/outer L1 and formal supervision to2e-7 per source. Other heads and both original checkpoints unchanged; gate<=0 output exact; original protection/cap. Independently differentiate total and verify gradient sum to1e-6.',
        'decision': 'Establish whether the lower label error also reduces the actual joint objective, or if photometric components oppose it. Do not attribute a gap to epochs or an optimizer from magnitude alone.',
        'limits': 'Adaptive16fit-check, one generated variant. Analytic trained16 other fit sources while trial12 sawall32. Fixed endpoints differ in fit objectives/data/regularization. Raw local derivatives are not historical Adam updates; finite endpoint gains do not guarantee a gradient path or full quality/safety. No tune/audit or promotion.'})


def components(model, feature, gate, batch, outer, purpose):
    prediction = model(feature, gate, purpose=purpose)
    if purpose == 'paired':
        original, _ = full_loss(prediction, batch, 'B1_original')
        values = {'original': original, 'boundary': roi_mean(abs(prediction-batch['target']), batch['boundary'])}
    else:
        background, structure = generated.generated_losses(prediction, batch['target'], outer, batch['boundary'], gate)
        values = {'background': background, 'structure': structure}
    values['displacement'] = architecture.displacement_loss(model, feature, gate, batch['target'], batch['boundary'], purpose=purpose)
    return prediction, values


def run(a):
    shared.setup(); private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists():
        raise RuntimeError('Registration changed or result exists')
    if reg['sources'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope changed')
    old = json.loads((a.activation/'CASES_PRIVATE.json').read_text())
    if old['sources'] != reg['sources']: raise RuntimeError('Prior cases/order mismatch')
    stored = torch_read(a.branch/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if stored['protocol_sha256'] != sha(a.branch/'PROTOCOL.json'): raise RuntimeError('Weight identity changed')
    ae = shared.base_model(a); model = load_model(a, tail_model(ae), 'B3_boundary'); del ae
    model.requires_grad_(False); replacement = copy.deepcopy(model)
    directions = {}
    for purpose in architecture.PURPOSES:
        beta = np.asarray(stored['weights'][purpose])
        if beta.shape != (2, 676) or not np.isfinite(beta).all(): raise RuntimeError('Unexpected coefficients')
        old_head = model.delta.inner_transport[purpose]; new_head = replacement.delta.inner_transport[purpose]
        with torch.no_grad():
            new_head.weight.copy_(torch.as_tensor(beta[:1, :675].reshape(1, 25, 3, 3, 3), device='cuda', dtype=torch.float32))
            new_head.bias.copy_(torch.as_tensor(beta[:1, -1], device='cuda', dtype=torch.float32))
        directions[purpose] = tuple(new.detach()-previous.detach() for new, previous in zip(new_head.parameters(), old_head.parameters()))
        old_head.requires_grad_(True)
    snapshots = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in [model, replacement]]
    records = generated.cache_records(a); rows = {p: [] for p in architecture.PURPOSES}
    reproduction = 0.; gradient_sum_parity = 0.
    for n, source in enumerate(reg['sources'], 1):
        item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
        batch = {key: item[key][None].cuda().float() for key in ['target', 'lesion', 'boundary', 'far', 'interior']}
        outer = item['outer_band'][None, None].cuda().float()
        gen = generated.generated_item(a, spec, source, records)
        for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
            f = feature[None].cuda(); row = {}; outputs = {}; losses = {}
            with torch.no_grad(): base = torch.tanh(model.base(f))
            for arm, network in [('trial12', model), ('tanh_inner', replacement)]:
                with torch.set_grad_enabled(arm == 'trial12'):
                    output, parts = components(network, f, gate, batch, outer, purpose)
                    parts['total'] = sum(parts.values())
                outputs[arm] = output.detach(); losses[arm] = {k: float(v.detach()) for k, v in parts.items()}
                if not torch.isfinite(output).all() or not torch.equal(output[gate == 0], base[gate == 0]) or float((abs(output-base)-.15*abs(gate)).max()) > 1e-6:
                    raise RuntimeError('Finite/protection/cap failed')
                row.update({arm+'_'+key: value for key, value in losses[arm].items()})
                actual = {'boundary_l1': float(abs(output.detach()-batch['target'])[batch['boundary'].bool()].mean()),
                          'outer_l1': float(abs(output.detach()-batch['target'])[outer.bool()].mean())}
                prior = old['metrics'][purpose][arm][n-1]
                differences = [abs(value-prior[key]) for key, value in actual.items()]
                score = old['fit_scores'][purpose][arm][n-1]
                differences.append(abs(losses[arm]['displacement']-sum(score[side+'_formal_supervision_contribution'] for side in ['inner', 'outer'])))
                reproduction = max(reproduction, *differences)
                if reproduction > 2e-7: raise RuntimeError('Previous endpoint losses did not reproduce')
                if arm == 'trial12':
                    parameters = tuple(model.delta.inner_transport[purpose].parameters()); grads = {}
                    for component, value in parts.items():
                        grads[component] = torch.autograd.grad(value, parameters, retain_graph=component != 'total')
                        row.update({'direction_'+component+'_'+k: v for k, v in direction_summary(grads[component], directions[purpose]).items()})
                    summed = tuple(sum(grads[c][i] for c in parts if c != 'total') for i in range(len(parameters)))
                    gradient_sum_parity = max(gradient_sum_parity, max(float(abs(g-h).max()) for g, h in zip(grads['total'], summed)))
                    if gradient_sum_parity > 1e-6: raise RuntimeError('Component gradients differ from joint loss')
            if not torch.equal(outputs['trial12'][gate <= 0], outputs['tanh_inner'][gate <= 0]):
                raise RuntimeError('Outer/protected output changed')
            for component in losses['trial12']:
                row['endpoint_'+component+'_difference'] = losses['tanh_inner'][component]-losses['trial12'][component]
                row['endpoint_'+component+'_ratio'] = losses['tanh_inner'][component]/max(losses['trial12'][component], 1e-12)
            rows[purpose].append(row)
        dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows})
        print(f'INNER OBJECTIVE CHECK {n}/{len(reg["sources"])}', flush=True)
    for network, snapshot in zip([model, replacement], snapshots):
        if any(not torch.equal(v, snapshot[k]) for k, v in network.state_dict().items()):
            raise RuntimeError('Fixed parameters changed')
    counts = {purpose: {key: sum(int(row[key] < 0) for row in values) for key in values[0]
        if key.endswith('_difference') or key.endswith('_derivative')} for purpose, values in rows.items()}
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_FIXED_INNER_JOINT_OBJECTIVE_AUDIT',
        'n_fit_sources': len(reg['sources']), 'optimizer_updates': 0, 'new_fits': 0,
        'endpoint_reproduction_maxabs': reproduction, 'joint_gradient_sum_maxabs': gradient_sum_parity,
        'unchanged_outer_side_exact': True, 'fixed_parameters_exact': True, 'protection_and_cap': 'PASS',
        'metrics': {purpose: summarize(values) for purpose, values in rows.items()}, 'negative_counts': counts,
        'means': {purpose: {key: float(np.mean([row[key] for row in values])) for key in values[0]}
                  for purpose, values in rows.items()},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'branch', 'activation', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
