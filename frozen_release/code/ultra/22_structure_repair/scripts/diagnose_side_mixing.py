"""Fit-only output-channel and cross-boundary loss-gradient decomposition."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_generated_trial import verify_implementation, cache_records, generated_item, generated_losses, local_average
from diagnose_edge_position import FIT_INDICES, summarize
from diagnose_generated_conflict import cosine
from server_diagnosis import dump, sha


def coarse_loss(prediction, target, mask):
    return sum(roi_mean(abs(local_average(prediction, k)-local_average(target, k)), mask) for k in (3, 5))/2


def channel_gradient(loss, model):
    weight, bias = torch.autograd.grad(loss, tuple(model.delta.parameters()), retain_graph=True)
    return [torch.cat([weight[c].flatten(), bias[c:c+1]]).detach().cpu().numpy().astype(np.float64) for c in (0, 1)]


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False); spec = verify_implementation(a.trial)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_SIDE_MIXING_DIAGNOSIS',
        'implementation_sha256': sha(Path(__file__)), 'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES], 'generated_variant': 0,
        'comparisons': 'Split parameter gradients by inner/outer outputs; decompose mixed coarse loss into contributions centered on each side and measure editable gradients on opposite side.',
        'optimizer_updates': 0, 'limits': 'Local gradient decomposition on eight fit sources; no candidate selection, no tissue gold labels, and no proof of finite-step efficacy.'})


def run(a):
    shared.setup(); private_path(a.out); spec = verify_implementation(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Registration changed')
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources']: raise RuntimeError('Scope mismatch')
    records = cache_records(a); ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); before = {k: v.clone() for k, v in model.delta.state_dict().items()}; rows = []
    for n, source in enumerate(sources, 1):
        item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
        gen = generated_item(a, spec, source, records)
        batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
        paired = model(item['features'][None].cuda(), gate); pred = model(gen['features'][0:1].cuda(), gate)
        paired_loss = full_loss(paired, batch, 'B1_original')[0]+roi_mean(abs(paired-batch['target']), batch['boundary'])
        background, structure = generated_losses(pred, batch['target'], item['outer_band'][None, None].cuda().float(), batch['boundary'], gate)
        gp = channel_gradient(paired_loss, model); gg = channel_gradient(background+structure, model)
        masks = {'inner': gate > 0, 'outer': gate < 0}; row = {}
        for channel, side in enumerate(['inner', 'outer']):
            row[side+'_paired_vs_generated_cosine'] = cosine(gp[channel], gg[channel])
            row[side+'_paired_gradient_norm'] = float(np.linalg.norm(gp[channel]))
            row[side+'_generated_gradient_norm'] = float(np.linalg.norm(gg[channel]))
        # Multiplication by count fraction makes the two terms sum to the
        # original mixed coarse loss (the same editable boundary denominator).
        total_mask = batch['boundary']*(gate != 0).float()
        inner_mask = total_mask*masks['inner']; outer_mask = total_mask*masks['outer']
        side_losses = {'inner': coarse_loss(pred, batch['target'], inner_mask)*inner_mask.sum()/total_mask.sum(),
                       'outer': coarse_loss(pred, batch['target'], outer_mask)*outer_mask.sum()/total_mask.sum()}
        if not torch.allclose(side_losses['inner']+side_losses['outer'], structure, atol=1e-6):
            raise RuntimeError('Coarse decomposition mismatch')
        for centre, loss in side_losses.items():
            grad = torch.autograd.grad(loss, pred, retain_graph=True)[0]
            editable_norm = grad[gate != 0].abs().sum().clamp_min(1e-12)
            opposite = 'outer' if centre == 'inner' else 'inner'
            row[centre+'_centred_gradient_mass_on_opposite_side'] = float(grad[masks[opposite]].abs().sum()/editable_norm)
            for target_side, mask in masks.items():
                # Positive mean grad means descent would darken that side.
                row[centre+'_centred_mean_gradient_on_'+target_side] = float(grad[mask].mean())
        rows.append(row); dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows})
        print(f'SIDE MIXING {n}/8', flush=True)
    if any(not torch.equal(before[k], v) for k, v in model.delta.state_dict().items()): raise RuntimeError('Unexpected parameter update')
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_SIDE_MIXING_DIAGNOSIS', 'n_fit_sources': len(rows),
        'optimizer_updates': 0, 'metrics': summarize(rows),
        'negative_cosine_counts': {side: sum(r[side+'_paired_vs_generated_cosine'] < 0 for r in rows) for side in ['inner', 'outer']},
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); (register if args.mode == 'register' else run)(args)
