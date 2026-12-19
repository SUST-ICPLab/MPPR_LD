"""Fit-only paired/generated gradient conflict and saturation diagnosis.

No optimizer step; the same eight fixed fit sources and generated variant zero.
Gradient cosine is local evidence, not proof of a representational impossibility.
"""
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
from repair_generated_trial import verify_implementation, cache_records, generated_item, generated_losses
from diagnose_edge_position import FIT_INDICES, summarize
from server_diagnosis import dump, sha


def cosine(a, b):
    denominator = float(np.linalg.norm(a)*np.linalg.norm(b))
    if denominator < 1e-12: raise RuntimeError('Gradient cosine undefined')
    return float(np.dot(a, b)/denominator)


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False)
    spec = verify_implementation(a.trial)
    dump(a.out/'PROTOCOL.json', {'status': 'FIT_ONLY_CONFLICT_REGISTERED_BEFORE_COMPUTATION',
        'implementation_sha256': sha(Path(__file__)), 'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'helper_sha256': sha(Path(__file__).with_name('diagnose_edge_position.py')),
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES], 'variants': [0],
        'models': ['paired_only_control', 'generated_candidate'],
        'comparisons': ['paired_total_vs_generated_sum', 'paired_boundary_vs_generated_sum', 'background_vs_structure'],
        'optimizer_updates': 0,
        'limits': 'Local parameter gradients and correction saturation; neither global infeasibility nor independent anatomical validity follows. Fit-only diagnostic, no candidate or threshold selection.'})


def run(a):
    shared.setup(); private_path(a.out)
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    reg = json.loads((a.out/'PROTOCOL.json').read_text()); spec = verify_implementation(a.trial)
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or reg['helper_sha256'] != sha(Path(__file__).with_name('diagnose_edge_position.py')):
        raise RuntimeError('Diagnostic registration changed')
    records = cache_records(a); ae = shared.base_model(a); models = {}
    for label, arm in [('paired_only_control', 'B1_original'), ('generated_candidate', 'B3_boundary')]:
        path = a.trial/f'{arm}_seed20260920/head.pt'; ck = torch_read(path)
        done = json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())
        if done['head_sha256'] != sha(path) or ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Checkpoint changed')
        model = GeometryAdapter(tail_model(ae)); model.delta.load_state_dict(ck['delta_state']); models[label] = model
    del ae
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources']: raise RuntimeError('Source scope mismatch')
    rows = {label: [] for label in models}; gradients = {label: [] for label in models}
    for n, source in enumerate(sources, 1):
        item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
        gen = generated_item(a, spec, source, records); f = item['features'][None].cuda(); gf = gen['features'][0:1].cuda()
        batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
        outer = item['outer_band'][None, None].cuda().float()
        for label, model in models.items():
            paired = model(f, gate); generated = model(gf, gate)
            original, _ = full_loss(paired, batch, 'B1_original')
            boundary = roi_mean(abs(paired-batch['target']), batch['boundary'])
            background, structure = generated_losses(generated, batch['target'], outer, batch['boundary'], gate)
            loss_values = {'paired_total': original+boundary, 'paired_boundary': boundary,
                           'generated_background': background, 'generated_structure': structure}
            grads = {}
            for name, loss in loss_values.items():
                tensors = torch.autograd.grad(loss, tuple(model.delta.parameters()), retain_graph=True)
                grads[name] = torch.cat([g.flatten() for g in tensors]).detach().cpu().numpy().astype(np.float64)
                if not np.isfinite(grads[name]).all(): raise RuntimeError('Nonfinite gradient')
            grads['generated_sum'] = grads['generated_background']+grads['generated_structure']; gradients[label].append(grads)
            row = {'paired_total_vs_generated_sum': cosine(grads['paired_total'], grads['generated_sum']),
                   'paired_boundary_vs_generated_sum': cosine(grads['paired_boundary'], grads['generated_sum']),
                   'background_vs_structure': cosine(grads['generated_background'], grads['generated_structure'])}
            for name, loss in loss_values.items(): row[name+'_loss'] = float(loss.detach())
            with torch.no_grad():
                for branch, features, pred in [('paired', f, paired), ('generated', gf, generated)]:
                    base = torch.tanh(model.base(features)); correction = pred-base
                    editable = gate != 0
                    scaled = correction[editable]/gate.abs()[editable]
                    row[branch+'_cap_fraction'] = float((abs(scaled) > .1425).float().mean())
                    for side, mask in [('inner', gate > 0), ('outer', gate < 0)]:
                        row[branch+'_'+side+'_correction_mean'] = float(correction[mask].mean())
                        row[branch+'_'+side+'_signed_remaining_error'] = float((pred-batch['target'])[mask].mean())
            rows[label].append(row)
        dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows})
        print(f'GENERATED CONFLICT {n}/8', flush=True)
    aggregate = {}
    for label, values in rows.items():
        average = {k: np.mean([r[k] for r in gradients[label]], axis=0) for k in gradients[label][0]}
        aggregate[label] = {'metrics': summarize(values),
            'negative_cosine_source_counts': {k: sum(r[k] < 0 for r in values) for k in reg['comparisons']},
            'cosine_of_mean_gradients': {
                'paired_total_vs_generated_sum': cosine(average['paired_total'], average['generated_sum']),
                'paired_boundary_vs_generated_sum': cosine(average['paired_boundary'], average['generated_sum']),
                'background_vs_structure': cosine(average['generated_background'], average['generated_structure'])}}
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_LOCAL_GRADIENT_DIAGNOSIS', 'n_fit_sources': len(sources),
        'optimizer_updates': 0, 'models': aggregate, 'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); (register if args.mode == 'register' else run)(args)
