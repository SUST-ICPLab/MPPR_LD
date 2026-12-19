"""Fit-only raw gradient alignment of the actual trial11 branch objectives.

No optimizer step or Adam state reconstruction. All reported descent ratios are
local Euclidean-gradient diagnostics, not observed training gains.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_supervised_transport_trial as supervised
import repair_transport_trial as transport
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from diagnose_edge_position import FIT_INDICES, summarize
from server_diagnosis import dump, sha


def gradient_relation(paired, generated_gradient):
    p = paired.detach().cpu().double().flatten(); g = generated_gradient.detach().cpu().double().flatten()
    pp = float(p@p); gg = float(g@g); dot = float(p@g)
    return {'cosine': dot/max(np.sqrt(pp*gg), 1e-30),
            'cosine_defined': float(pp > 1e-30 and gg > 1e-30),
            'paired_norm': np.sqrt(pp), 'generated_norm': np.sqrt(gg),
            'opposed': float(dot < 0),
            'paired_joint_descent_ratio': (pp+dot)/max(pp, 1e-30),
            'generated_joint_descent_ratio': (gg+dot)/max(gg, 1e-30)}


def gradient_groups(named_parameters, gradients):
    tensors = {name: torch.zeros_like(parameter, device='cpu') if grad is None else grad.detach().cpu()
               for (name, parameter), grad in zip(named_parameters, gradients)}
    groups = {}
    for head in ['intensity', 'transport']:
        for side, index in [('inner', 0), ('outer', 1)]:
            groups[head+'_'+side] = torch.cat([tensors[head+'.weight'][index].flatten(), tensors[head+'.bias'][index:index+1]])
        groups[head] = torch.cat([groups[head+'_inner'], groups[head+'_outer']])
    return groups


def dependencies(a):
    return {key: sha(path) for key, path in {
        'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
        'checkpoint': a.trial/'B3_boundary_seed20260920/head.pt',
        'supervision': Path(supervised.__file__), 'transport': Path(transport.__file__),
        'generated': Path(generated.__file__), 'decoder': Path(__file__).with_name('repair_decoder_trial.py'),
        'separated_loss': Path(__file__).with_name('repair_separated_trial.py'),
        'branch_diagnostic_protocol': a.branch/'PROTOCOL.json',
        'branch_diagnostic_result': a.branch/'RESULT.json'}.items()}


def register(a):
    private_path(a.out); supervised.install(a.trial); spec = protocol(a.trial)
    evidence = json.loads((a.branch/'RESULT.json').read_text())
    if evidence['status'] != 'FIT_ONLY_BRANCH_TRANSFER_DIAGNOSTIC' or evidence['baseline_weights_maxabs_difference'] > 1e-7:
        raise RuntimeError('Matched branch diagnostic missing')
    branch_reg = json.loads((a.branch/'PROTOCOL.json').read_text())
    if (evidence['protocol_sha256'] != sha(a.branch/'PROTOCOL.json')
            or branch_reg['fit_solve'] != spec['splits']['fit'][::2]
            or branch_reg['fit_check'] != spec['splits']['fit'][1::2]):
        raise RuntimeError('Branch diagnostic scope changed')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_ACTUAL_BRANCH_GRADIENT_AUDIT', 'hashes': dependencies(a),
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES], 'states': ['zero', 'final11'],
        'generated_variants': [0, 1], 'optimizer_updates': 0,
        'paired_objective': 'Exact trial11 full_loss(B1_original)+boundary L1+displacement supervision.',
        'generated_objective': 'Exact trial11 generated outer L1+same-side coarse structure+displacement supervision.',
        'comparisons': 'Compare raw paired/generated parameter gradients for total, photometric, and displacement objectives; intensity/transport heads and their inner/outer output channels. Report both generated variants and their mean, per-source summaries and mean-source gradient alignment.',
        'ratios': 'For p and g, paired joint descent ratio=(p dot(p+g))/(p dot p), generated ratio analogously. A negative ratio means the infinitesimal negative sum-gradient increases that component when considering only this parameter group. Cosine uses raw gradients, not Adam preconditioning.',
        'limits': 'Fixed8 historical fit sources only, no optimizer step, tune/audit, independent anatomy, quality selection or new inference input. Checkpoint contains no optimizer state, so this is not a reconstruction of actual Adam updates or proof that interference caused metric failures. Mean of2 variants is descriptive; historical training alternates them.'})


def run(a):
    shared.setup(); private_path(a.out); supervised.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources']: raise RuntimeError('Fit scope changed')
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']: raise RuntimeError('Checkpoint changed')
    ae = shared.base_model(a); model = transport.TransportAdapter(tail_model(ae)).eval(); del ae
    records = generated.cache_records(a); rows = []; gradient_sums = {}
    named = list(model.delta.named_parameters()); parameters = tuple(p for _, p in named)
    def branch_gradients(feature, kind, batch, gate, outer):
        f = feature[None].cuda(); pred = model(f, gate)
        with torch.no_grad():
            base = torch.tanh(model.base(f))
            if not torch.equal(pred[gate == 0], base[gate == 0]) or float((abs(pred-base)-.15*abs(gate)).max()) > 1e-6:
                raise RuntimeError('Output protection/cap failed')
        if kind == 'paired':
            photo, _ = full_loss(pred, batch, 'B1_original')
            photo = photo+roi_mean(abs(pred-batch['target']), batch['boundary'])
        else:
            background, structure = generated.generated_losses(pred, batch['target'], outer, batch['boundary'], gate)
            photo = background+structure
        displacement = supervised.displacement_loss(model, f, gate, batch['target'], batch['boundary'])
        losses = {'photometric': photo, 'displacement': displacement, 'total': photo+displacement}
        result = {}; values = {}
        for component, loss in losses.items():
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            gradients = torch.autograd.grad(loss, parameters, retain_graph=component != 'total', allow_unused=True)
            groups = gradient_groups(named, gradients)
            if not all(torch.isfinite(g).all() for g in groups.values()): raise RuntimeError('Nonfinite gradient')
            if component == 'displacement': groups = {k: v for k, v in groups.items() if k.startswith('transport')}
            result[component] = groups; values[component] = float(loss.detach())
        return result, values
    for n, source in enumerate(sources, 1):
        item = shared.cache_item(spec, source, 'fit'); gate = transport.transport_gate(item)
        gen = generated.generated_item(a, spec, source, records)
        batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
        outer = item['outer_band'][None, None].cuda().float(); row = {}
        for state in reg['states']:
            model.delta.load_state_dict(ck['delta_state'])
            if state == 'zero':
                with torch.no_grad():
                    for parameter in parameters: parameter.zero_()
            branches = {}
            for kind, feature in [('paired', item['features']), ('generated0', gen['features'][0]), ('generated1', gen['features'][1])]:
                branch, losses = branch_gradients(feature, kind, batch, gate, outer); branches[kind] = branch
                row.update({state+'_'+kind+'_'+key+'_loss': value for key, value in losses.items()})
            branches['generated_mean'] = {component: {group: (vector+branches['generated1'][component][group])/2
                for group, vector in groups.items()} for component, groups in branches['generated0'].items()}
            for kind, branch in branches.items():
                for component, groups in branch.items():
                    for group, vector in groups.items():
                        key = (state, kind, component, group)
                        gradient_sums[key] = gradient_sums.get(key, torch.zeros_like(vector, dtype=torch.float64))+vector.double()
            for kind in ['generated0', 'generated1', 'generated_mean']:
                for component, groups in branches['paired'].items():
                    for group, vector in groups.items():
                        values = gradient_relation(vector, branches[kind][component][group])
                        prefix = state+'_'+kind+'_'+component+'_'+group+'_'
                        row.update({prefix+key: value for key, value in values.items()})
        rows.append(row)
        dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows})
        print(f'BRANCH GRADIENT AUDIT {n}/{len(sources)}', flush=True)
    mean_relations = {}
    for (state, kind, component, group), vector in gradient_sums.items():
        if kind == 'paired': continue
        paired = gradient_sums[(state, 'paired', component, group)]
        mean_relations['_'.join([state, kind, component, group])] = gradient_relation(paired/len(sources), vector/len(sources))
    counts = {key: sum(int(row[key] > .5) for row in rows) for key in rows[0] if key.endswith('_opposed')}
    harmed = {key: sum(int(row[key] < 0) for row in rows) for key in rows[0] if key.endswith('_joint_descent_ratio')}
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_ACTUAL_BRANCH_GRADIENT_AUDIT', 'n_fit_sources': len(sources),
        'optimizer_updates': 0, 'metrics': summarize(rows), 'opposed_source_counts': counts,
        'negative_joint_descent_source_counts': harmed, 'mean_source_gradient_relations': mean_relations,
        'protection_and_cap': 'PASS', 'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'branch', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
