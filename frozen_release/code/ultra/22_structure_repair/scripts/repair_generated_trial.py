"""Generated-branch background and coarse boundary constraints, fixed budget.

The frozen source-assisted geometry adapter is unchanged. Generated images are
supervised only in the outer band and through 3/5-voxel local averages in the
editable boundary band; there is no full-image generated texture regression.
"""
import argparse
import copy
import functools
import json
import shutil
import time
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import repair_gated_trial as shared
import repair_geometry_trial as geometry
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha, AE_HASH, upsample_blocks, downsample_blocks


def local_average(x, kernel):
    radius = kernel//2
    return F.avg_pool3d(F.pad(x, (radius,)*6, mode='replicate'), kernel, stride=1)


def generated_losses(prediction, target, outer, boundary, gate):
    editable = (gate != 0).to(prediction.dtype)
    outer_mask = outer*editable; boundary_mask = boundary*editable
    background = roi_mean((prediction-target).abs(), outer_mask)
    structure = sum(roi_mean((local_average(prediction, k)-local_average(target, k)).abs(), boundary_mask)
                    for k in (3, 5))/2
    return background, structure


def verify_implementation(trial):
    spec = protocol(trial)
    for path, key in [(Path(__file__), 'generated_implementation_sha256'),
                      (Path(geometry.__file__), 'geometry_implementation_sha256'),
                      (Path(shared.__file__), 'implementation_sha256')]:
        if sha(path) != spec[key]: raise RuntimeError('Registered implementation changed: '+key)
    geometry.install(None)
    return spec


def prepare(a):
    private_path(a.trial); old = protocol(a.previous_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:
        raise RuntimeError('Previous branch not failed')
    a.trial.mkdir(exist_ok=False); spec = copy.deepcopy(old)
    source = a.previous_trial/'B3_boundary_seed20260920'
    spec.update(status='REGISTERED_BEFORE_GENERATED_BRANCH_CACHE_OR_TRAINING',
        generated_implementation_sha256=sha(Path(__file__)),
        arm_meaning={'B1_original': 'Paired-only geometry control, original paired loss plus boundary L1; reused repair05 B3',
                     'B3_boundary': 'Same paired loss, plus generated outer L1 and editable-boundary local-average L1'},
        loss={'paired_both': 'original decoder-dependent loss + 1.0 paired boundary L1',
              'generated_candidate': '1.0 editable outer-band L1 + 1.0 mean of editable boundary L1 after replicate-padded local averages of widths 3 and 5',
              'texture_boundary': 'No generated whole-image, lesion or interior pixel regression; source normalized MRI only supplies outer intensity and coarse boundary targets.'},
        generated_variants={'branches': ['lesion'], 'variants': [0, 1], 'schedule': 'epoch index modulo 2, same variant for all sources in each epoch'},
        rationale='Fit-only counterfactuals showed paired residual transfer can improve ASD while worsening support. Test background and coarse boundary constraints on actual generated features instead.',
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        control_reuse={'source_trial_protocol_sha256': sha(a.previous_trial/'PROTOCOL.json'),
            'source_arm': 'B3_boundary', 'source_head_sha256': sha(source/'head.pt'),
            'mapping': 'Identical geometry adapter tensors. Only checkpoint protocol and arm metadata change.'},
        budget_note='Both arms represent 192 optimizer updates with identical paired source order and initialization. Candidate adds generated forward/backward passes, so compute/FLOPs are not equal. Reused control has zero newly executed updates.',
        selection='All unchanged original and expanded gates. Must improve paired boundary L1 by 5% over the strong paired-only geometry control; no threshold relaxation.',
        generated_payload_sha256=json.loads((a.previous_trial/'evaluation_tune_seed20260920/COMPLETE.json').read_text())['generated_payload_sha256'])
    dump(a.trial/'PROTOCOL.json', spec)
    inherited = json.loads((a.previous_trial/'CACHE_COMPLETE.json').read_text())
    inherited['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/'CACHE_COMPLETE.json', inherited)
    dest = a.trial/'B1_original_seed20260920'; dest.mkdir()
    ck = torch_read(source/'head.pt')
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Control identity mismatch')
    original = {k: v.clone() for k, v in ck['delta_state'].items()}
    ck.update(arm='B1_original', protocol_sha256=sha(a.trial/'PROTOCOL.json'),
              source_checkpoint_sha256=sha(source/'head.pt'), source_arm='B3_boundary')
    torch.save(ck, dest/'head.pt')
    reread = torch_read(dest/'head.pt')
    if any(not torch.equal(v, reread['delta_state'][k]) for k, v in original.items()):
        raise RuntimeError('Control tensors changed')
    shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    done.update(reused_control=True, new_optimizer_updates=0, head_sha256=sha(dest/'head.pt'),
                source_checkpoint_sha256=sha(source/'head.pt'), source_arm='B3_boundary', control_tensors_exact=True)
    dump(dest/'TRAIN_COMPLETE.json', done)


def cache(a):
    shared.setup(); spec = verify_implementation(a.trial)
    directory = a.trial/'generated_fit_cache'; directory.mkdir(exist_ok=False)
    ae = shared.base_model(a); base = a.asset_root/'code/ultra'
    gp = base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    if sha(gp) != spec['generated_payload_sha256']: raise RuntimeError('Generated asset changed')
    g = torch_read(gp)
    if g['test_used'] is not False or any(m['split'] != 'train' for m in g['metadata']): raise RuntimeError('Scope violation')
    lookup = {str(m['subject_id']): i for i, m in enumerate(g['metadata'])}
    lp = base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(lp) != spec['hashes']['latent']: raise RuntimeError('Latent asset changed')
    p = torch_read(lp)
    mean = torch.as_tensor(p['normalization']['parent']['channel_mean'], device='cuda').view(1, 2, 1, 1, 1)
    std = torch.as_tensor(p['normalization']['parent']['channel_std'], device='cuda').view(1, 2, 1, 1, 1); del p
    rows = []; projection = 0.; low_error = 0.; parity = 0.
    with torch.no_grad():
        for n, source in enumerate(spec['splits']['fit'], 1):
            item = shared.cache_item(spec, source, 'fit'); i = lookup[source]
            condition = F.avg_pool3d(item['raw_source_support'][None, None].float(), 2)[0, 0]
            if not torch.equal(condition, g['conditions_64'][i, 2]): raise RuntimeError('Support condition mismatch')
            features = []
            for variant in (0, 1):
                low = g['lesion_generated_low'][i, variant:variant+1]
                residual = g['lesion_generated_residual'][i, variant:variant+1]
                parent = upsample_blocks(low)+residual
                projection = max(projection, float(downsample_blocks(residual).abs().max()))
                low_error = max(low_error, float((downsample_blocks(parent)-low).abs().max()))
                latent = parent.cuda()*std+mean
                feature = ae.decoder[:-2](ae.conv_decode(latent))
                if n == 1:
                    parity = max(parity, float((torch.tanh(ae.decoder[-2](feature))-ae.decode(latent)).abs().max()))
                features.append(feature[0].cpu().contiguous())
            if max(projection, low_error) > 1e-5 or parity > 1e-6: raise RuntimeError('Frozen numerical invariant failed')
            path = directory/f'{source}.pt'
            torch.save({'source': source, 'split': 'fit', 'variants': [0, 1], 'features': torch.stack(features),
                        'protocol_sha256': sha(a.trial/'PROTOCOL.json')}, path)
            rows.append({'source': source, 'sha256': sha(path)})
            print(f'GENERATED CACHE {n}/32', flush=True)
    dump(a.trial/'GENERATED_CACHE_COMPLETE.json', {'status': 'PASS_FIT_ONLY_GENERATED_CACHE',
        'protocol_sha256': sha(a.trial/'PROTOCOL.json'), 'n_sources': len(rows), 'variants_per_source': 2,
        'q_blockmean_maxabs': projection, 'low_preservation_maxabs': low_error,
        'first_source_decoder_parity_maxabs': parity, 'files': rows})


def generated_item(a, spec, source, records):
    path = a.trial/'generated_fit_cache'/f'{source}.pt'
    if sha(path) != records[source]: raise RuntimeError('Generated cache changed')
    item = torch_read(path)
    if item['source'] != source or item['split'] != 'fit' or source not in spec['splits']['fit'] or item['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Generated training scope mismatch')
    return item


def cache_records(a):
    done = json.loads((a.trial/'GENERATED_CACHE_COMPLETE.json').read_text())
    if done['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Cache protocol mismatch')
    return {row['source']: row['sha256'] for row in done['files']}


def smoke(a):
    shared.setup(); spec = verify_implementation(a.trial); records = cache_records(a)
    out = a.trial/'GENERATED_GRADIENT_SMOKE.json'
    if out.exists(): raise RuntimeError('Refusing smoke overwrite')
    ae = shared.base_model(a); model = geometry.GeometryAdapter(tail_model(ae)); del ae
    rows = []
    for source in spec['splits']['fit'][:4]:
        item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
        gen = generated_item(a, spec, source, records); f = gen['features'][0:1].cuda()
        pred = model(f, gate); target = item['target'][None].float().cuda()
        outer = item['outer_band'][None, None].float().cuda(); boundary = item['boundary'][None].float().cuda()
        losses = generated_losses(pred, target, outer, boundary, gate); norms = []
        for loss in losses:
            grads = torch.autograd.grad(loss, tuple(model.delta.parameters()), retain_graph=True)
            norm = float(torch.sqrt(sum((v*v).sum() for v in grads)))
            if not np.isfinite(norm) or norm <= 0: raise RuntimeError('Generated gradient not reachable')
            norms.append(norm)
        baseline = torch.tanh(model.base(f))
        if not torch.equal(pred, baseline): raise RuntimeError('Zero initialization changed baseline')
        rows.append({'background_gradient_norm': norms[0], 'coarse_structure_gradient_norm': norms[1],
                     'background_loss': float(losses[0].detach()), 'structure_loss': float(losses[1].detach())})
    dump(out, {'status': 'PASS_GRADIENT_PLUMBING_NOT_EFFICACY', 'fit_sources_checked': len(rows),
        'optimizer_updates': 0, 'metrics': rows, 'protocol_sha256': sha(a.trial/'PROTOCOL.json')})


def train(a):
    shared.setup(); spec = verify_implementation(a.trial); records = cache_records(a)
    smoke_result = json.loads((a.trial/'GENERATED_GRADIENT_SMOKE.json').read_text())
    if smoke_result['status'] != 'PASS_GRADIENT_PLUMBING_NOT_EFFICACY' or smoke_result['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Gradient smoke missing')
    if a.arm not in shared.ARMS or a.seed not in spec['training_seeds']: raise RuntimeError('Unregistered training')
    run = a.trial/f'{a.arm}_seed{a.seed}'; run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ae = shared.base_model(a); model = geometry.GeometryAdapter(tail_model(ae)); del ae
    original = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
    optimizer = torch.optim.AdamW(model.delta.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'])
    order = []
    for epoch in range(spec['epochs']): order.extend((s, epoch % 2) for s in rng.permutation(spec['splits']['fit']).tolist())
    if len(order) != spec['updates']: raise RuntimeError('Budget mismatch')
    @functools.lru_cache(maxsize=4)
    def load(source):
        item = shared.cache_item(spec, source, 'fit')
        return item, signed_gate(item), generated_item(a, spec, source, records)
    logs = []; started = time.time()
    for step, (source, variant) in enumerate(order, 1):
        item, gate, gen = load(source)
        batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
        optimizer.zero_grad(set_to_none=True)
        pred = model(item['features'][None].cuda(), gate)
        paired, parts = full_loss(pred, batch, 'B1_original')
        paired = paired+roi_mean((pred-batch['target']).abs(), batch['boundary'])
        generated = model(gen['features'][variant:variant+1].cuda(), gate)
        background, structure = generated_losses(generated, batch['target'], item['outer_band'][None, None].cuda().float(), batch['boundary'], gate)
        loss = paired+background+structure if a.arm == 'B3_boundary' else paired
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.delta.parameters()): raise RuntimeError('Invalid gradient')
        grad = torch.nn.utils.clip_grad_norm_(model.delta.parameters(), 1.); optimizer.step()
        parts.update(total=float(loss.detach()), generated_background=float(background.detach()), generated_structure=float(structure.detach()))
        logs.append(dict(step=step, source=source, variant=variant, grad_norm=float(grad), **parts))
        if step == 1 or step % 32 == 0: print(f'GENERATED TRAIN {a.arm} {step}/192 elapsed={time.time()-started:.1f}s', flush=True)
    if any(not torch.equal(original[k], v) for k, v in model.base.state_dict().items()): raise RuntimeError('Base head changed')
    torch.save({'status': 'EXPERIMENTAL_GENERATED_CONSTRAINT_NOT_PROMOTED', 'delta_state': model.delta.cpu().state_dict(),
        'base_ae_sha256': AE_HASH, 'arm': a.arm, 'seed': a.seed, 'protocol_sha256': sha(a.trial/'PROTOCOL.json')}, run/'head.pt')
    pd.DataFrame(logs).to_csv(run/'TRAIN_LOG.csv', index=False)
    dump(run/'TRAIN_COMPLETE.json', {'status': 'TRAIN_COMPLETE_NOT_QUALITY_PASS', 'updates': len(order), 'head_parameters': 1352,
        'frozen_base_head_unchanged': True, 'head_sha256': sha(run/'head.pt'), 'runtime_seconds': time.time()-started,
        'peak_gpu_gb': torch.cuda.max_memory_allocated()/1024**3, 'generated_variants_seen': [0, 1],
        'generated_implementation_sha256': sha(Path(__file__)), 'generated_cache_manifest_sha256': sha(a.trial/'GENERATED_CACHE_COMPLETE.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'cache', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--previous-trial', type=Path)
    parser.add_argument('--arm', choices=shared.ARMS, default='B3_boundary')
    parser.add_argument('--seed', type=int, default=20260920); parser.add_argument('--split', choices=['tune', 'audit'], default='tune')
    args = parser.parse_args(); private_path(args.trial)
    if args.mode in ['evaluate', 'select']:
        verify_implementation(args.trial); getattr(shared, args.mode)(args)
    else: globals()[args.mode](args)
