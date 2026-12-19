"""Fit-only audit of actual transport gradients and local residual direction."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_transport_trial as transport
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha
from diagnose_edge_position import FIT_INDICES, summarize


def vector_comparison(direction, ideal, mask):
    d = direction[mask].double(); v = ideal[mask].double()
    dot = (d*v).sum(); denom = d.norm()*v.norm()
    mass = (d.abs()*v.abs()).sum()
    return {'cosine': float(dot/denom.clamp_min(1e-30)),
            'opposed_product_mass_fraction': float((d*v).abs()[d*v < 0].sum()/mass.clamp_min(1e-30)),
            'direction_absmean': float(d.abs().mean()),
            'ideal_absmean': float(v.abs().mean()),
            'direction_positive_fraction': float((d > 0).double().mean())}


def registered_hashes(a):
    return {name: sha(path) for name, path in {
        'implementation': Path(__file__), 'trial_protocol': a.trial/'PROTOCOL.json',
        'checkpoint': a.trial/'B3_boundary_seed20260920/head.pt'}.items()}


def register(a):
    private_path(a.out); transport.install(a.trial); spec = protocol(a.trial)
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_TRANSPORT_OBJECTIVE_AUDIT',
        'hashes': registered_hashes(a), 'sources': [spec['splits']['fit'][i] for i in FIT_INDICES],
        'states': ['zero', 'final10'], 'generated_variant': 0, 'optimizer_updates': 0,
        'finite_difference_raw_step': .01,
        'reference_direction': 'Per-voxel negative squared-error gradient proportional to (source-current_output) times central finite-difference output derivative w.r.t. raw transport, with frozen intensity head. Includes original gate and cumulative cap. Not a boundary metric or optimal displacement.',
        'losses': 'Original paired full loss plus boundary L1; generated editable outer L1; generated same-side structure; generated sum. Compare raw field and convolution-parameter directions without stepping.',
        'limits': 'Fixed eight historical fit sources, adaptive diagnosis only. Reference residual sees MRI for diagnosis. Gradient disagreement can reflect deliberate texture preservation; does not prove causality or justify pixelwise generated supervision. No evaluation contour, tune/audit or training.'})


def shifted_output(model, feature, gate, amount):
    handle = model.delta.transport.register_forward_hook(lambda m, args, output: output+amount)
    try:
        return model(feature, gate)
    finally:
        handle.remove()


def run(a):
    shared.setup(); private_path(a.out); transport.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != registered_hashes(a) or (a.out/'RESULT.json').exists():
        raise RuntimeError('Registration changed or result exists')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources']: raise RuntimeError('Scope mismatch')
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint identity mismatch')
    ae = shared.base_model(a); model = transport.TransportAdapter(tail_model(ae)).eval(); del ae
    records = generated.cache_records(a); rows = []
    for n, source in enumerate(sources, 1):
        item = shared.cache_item(spec, source, 'fit'); gate = transport.transport_gate(item)
        gen = generated.generated_item(a, spec, source, records)
        batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
        outer = item['outer_band'][None, None].cuda().float(); row = {}
        for state in reg['states']:
            model.delta.load_state_dict(ck['delta_state'])
            if state == 'zero':
                with torch.no_grad():
                    for parameter in model.delta.parameters(): parameter.zero_()
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda()
                with torch.no_grad():
                    base = model(f, gate)
                    step = reg['finite_difference_raw_step']
                    jac = (shifted_output(model, f, gate, step)-shifted_output(model, f, gate, -step))/(2*step)
                    ideal = (batch['target']-base)*jac
                captured = []
                handle = model.delta.transport.register_forward_hook(lambda m, args, output: captured.append(output))
                try: pred = model(f, gate)
                finally: handle.remove()
                if not torch.equal(pred.detach(), base): raise RuntimeError('Hook parity failed')
                raw = captured[0]
                if kind == 'paired':
                    loss, _ = full_loss(pred, batch, 'B1_original')
                    losses = {'paired_total': loss+roi_mean(abs(pred-batch['target']), batch['boundary'])}
                else:
                    background, structure = generated.generated_losses(pred, batch['target'], outer, batch['boundary'], gate)
                    losses = {'background': background, 'structure': structure, 'generated_total': background+structure}
                ideal_channels = torch.cat([torch.where(gate > 0, ideal, 0), torch.where(gate < 0, ideal, 0)], 1)
                # Project the same fixed local ideal field onto the actual learned convolution.
                parameters = tuple(model.delta.transport.parameters())
                projected = torch.autograd.grad(raw, parameters, grad_outputs=ideal_channels, retain_graph=True)
                projected_vector = torch.cat([x.flatten() for x in projected])
                for label, loss in losses.items():
                    grads = torch.autograd.grad(loss, (raw,)+parameters, retain_graph=True)
                    direction = -torch.where(gate > 0, grads[0][:, :1], grads[0][:, 1:2])
                    prefix = state+'_'+kind+'_'+label+'_'
                    for side, mask in [('inner', gate > 0), ('outer', gate < 0)]:
                        values = vector_comparison(direction, ideal, mask)
                        row.update({prefix+side+'_'+k: v for k, v in values.items()})
                    actual = -torch.cat([x.flatten() for x in grads[1:]])
                    values = vector_comparison(actual, projected_vector, torch.ones_like(actual, dtype=torch.bool))
                    row.update({prefix+'parameter_'+k: v for k, v in values.items()})
                    row[prefix+'loss'] = float(loss.detach())
                del pred, raw, captured, losses
        rows.append(row)
        dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows})
        print(f'OBJECTIVE AUDIT {n}/{len(sources)}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_TRANSPORT_OBJECTIVE_AUDIT',
        'n_fit_sources': len(sources), 'optimizer_updates': 0, 'metrics': summarize(rows),
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
