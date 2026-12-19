"""Fixed-budget explicit local-displacement supervision, frozen trial10 architecture."""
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
import repair_transport_trial as transport
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha, AE_HASH


def normal_derivative(base, normal):
    b, _, d, h, w = base.shape
    zz, yy, xx = torch.meshgrid(torch.arange(d, device=base.device), torch.arange(h, device=base.device), torch.arange(w, device=base.device), indexing='ij')
    grid = torch.stack([2*xx/(w-1)-1, 2*yy/(h-1)-1, 2*zz/(d-1)-1], -1)[None].expand(b, -1, -1, -1, -1)
    offset = torch.stack([normal[:, 2]/(w-1), normal[:, 1]/(h-1), normal[:, 0]/(d-1)], -1)
    return F.grid_sample(base, grid+offset, align_corners=True, padding_mode='border')-F.grid_sample(base, grid-offset, align_corners=True, padding_mode='border')


def displacement_target(base, target, derivative):
    return ((target-base)*derivative/(derivative.square()+.01**2)).clamp(-1, 1).detach()


def displacement_loss(model, feature, gate, target, boundary):
    with torch.no_grad():
        base = torch.tanh(model.base(feature))
        derivative = normal_derivative(base, transport.TransportAdapter.normal(gate))
        label = displacement_target(base, target, derivative)
        weight = gate.abs()*boundary*derivative.abs()
    raw = model.delta.transport(torch.cat([feature, gate], 1))
    predicted = torch.where(gate > 0, raw[:, :1], raw[:, 1:2]).tanh()
    # Normalize by editable boundary mass, preserving intensity-unit weighting.
    return (weight*abs(predicted-label)).sum()/(boundary*(gate != 0)).sum().clamp_min(1.)


def install(trial):
    spec = protocol(trial)
    if spec['supervised_transport_implementation_sha256'] != sha(Path(__file__)):
        raise RuntimeError('Supervision implementation changed')
    transport.install(trial)


def prepare(a):
    private_path(a.trial); transport.install(a.previous_trial); old = protocol(a.previous_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:
        raise RuntimeError('Prior trial not failed')
    diagnostic = json.loads(a.diagnostic.read_text())
    if diagnostic['status'] != 'FIT_ONLY_TRANSPORT_OBJECTIVE_AUDIT' or diagnostic['n_fit_sources'] != 8:
        raise RuntimeError('Objective diagnostic missing')
    a.trial.mkdir(exist_ok=False); spec = copy.deepcopy(old)
    spec.update(status='REGISTERED_BEFORE_EXPLICIT_DISPLACEMENT_SUPERVISION',
        supervised_transport_implementation_sha256=sha(Path(__file__)),
        objective_diagnostic_sha256=sha(a.diagnostic),
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        arm_meaning={'B1_original': 'Original repair07 intensity control with exactly zero transport, reused without updates.',
                     'B3_boundary': 'Original trial10 architecture from zero and original losses plus fixed weight1 displacement supervision on paired/generated editable boundary.'},
        displacement_supervision={'target': 'clip((source-B0)*normal_derivative/(normal_derivative^2+0.01^2),-1,1); derivative from +/-0.5 voxel samples of B0.',
            'loss': 'sum(boundary*abs(gate)*abs(derivative)*abs(tanh(raw_transport)-target))/sum(boundary*(gate!=0)), separately paired and generated, each weight1.',
            'source_intensity': 'Used only for fit training labels. Inference unchanged and source intensity free. Source-specific generated editable-boundary texture influences displacement labels; diversity risk explicitly assessed.',
            'evaluation_contour': 'Never used for training targets, features, loss or label selection.'},
        rationale='Predicted local displacement previously showed complementary fit-check ASD benefit. Trial10 branch removal/recombination rejects a simple old-head warm-start fix; gradient audit does not show reversed overall intensity descent. Test explicit spatial displacement targets as a distinct objective with same updates.',
        budget_note='Candidate from zero, 192 updates, no warm-start or extra epochs. Same architecture as trial10, added training-label computation. Original repair07 control has192 historical updates/1352 optimized parameters; candidate2704. No FLOP matching.',
        selection='All original gates and supplemental limits unchanged, including >=5% paired-boundary improvement versus repair07. No audit or second seed unless passed. Trial10 comparison is additional descriptive evidence.')
    spec['loss'] = copy.deepcopy(old['loss'])
    spec['loss']['generated_candidate'] += '; plus explicit local displacement supervision, weight1'
    spec['loss']['paired_both'] = 'Candidate original paired loss + boundary L1 + displacement supervision weight1; reused repair07 control retains historical original paired/generated objectives.'
    spec['loss']['texture_boundary'] = 'New source-residual displacement label sees texture only in original editable boundary; protected lesion/interior unchanged. This is a new objective, not texture-free structural supervision.'
    dump(a.trial/'PROTOCOL.json', spec)
    for name in ['CACHE_COMPLETE.json', 'GENERATED_CACHE_COMPLETE.json']:
        rec = json.loads((a.previous_trial/name).read_text())
        if rec['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Cache mismatch')
        rec['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/name, rec)
    source = a.previous_trial/'B1_original_seed20260920'; dest = a.trial/source.name; dest.mkdir()
    ck = torch_read(source/'head.pt')
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Control mismatch')
    before = {key: value.clone() for key, value in ck['delta_state'].items()}
    ck.update(protocol_sha256=sha(a.trial/'PROTOCOL.json'), reused_from_head_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt')
    if any(not torch.equal(v, torch_read(dest/'head.pt')['delta_state'][k]) for k, v in before.items()): raise RuntimeError('Control changed')
    shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    done.update(head_sha256=sha(dest/'head.pt'), new_optimizer_updates=0, reused_control=True)
    dump(dest/'TRAIN_COMPLETE.json', done)


def smoke(a):
    install(a.trial); transport.smoke(a)
    spec = protocol(a.trial); ae = shared.base_model(a)
    model = transport.TransportAdapter(tail_model(ae)); del ae
    records = generated.cache_records(a); values = []
    for source in spec['splits']['fit'][:4]:
        item = shared.cache_item(spec, source, 'fit'); gate = transport.transport_gate(item)
        gen = generated.generated_item(a, spec, source, records)
        target = item['target'][None].cuda(); boundary = item['boundary'][None].cuda().float()
        for feature in [item['features'], gen['features'][0]]:
            loss = displacement_loss(model, feature[None].cuda(), gate, target, boundary)
            grads = torch.autograd.grad(loss, tuple(model.delta.transport.parameters()))
            norm = float(torch.sqrt(sum(g.square().sum() for g in grads)))
            if not np.isfinite(norm) or norm <= 0: raise RuntimeError('No displacement gradient')
            values.append({'loss': float(loss.detach()), 'gradient_norm': norm})
    dump(a.trial/'DISPLACEMENT_SMOKE.json', {'status': 'PASS', 'fit_sources': 4,
        'optimizer_updates': 0, 'values': values, 'protocol_sha256': sha(a.trial/'PROTOCOL.json')})


def train(a):
    shared.setup(); install(a.trial); spec = protocol(a.trial)
    if a.arm != 'B3_boundary' or a.seed not in spec['training_seeds']: raise RuntimeError('Unregistered training')
    for name in ['DISPLACEMENT_SMOKE.json', 'TRANSPORT_CONTROL_PARITY.json', 'GENERATED_GRADIENT_SMOKE.json']:
        smoke_result = json.loads((a.trial/name).read_text())
        if smoke_result['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Smoke identity changed')
    run = a.trial/f'{a.arm}_seed{a.seed}'; run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ae = shared.base_model(a); model = transport.TransportAdapter(tail_model(ae)); del ae
    original = {key: value.detach().clone() for key, value in model.base.state_dict().items()}
    optimizer = torch.optim.AdamW(model.delta.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'])
    records = generated.cache_records(a); order = []
    for epoch in range(spec['epochs']): order.extend((s, epoch % 2) for s in rng.permutation(spec['splits']['fit']).tolist())
    if len(order) != spec['updates'] or len(order) != 192: raise RuntimeError('Budget changed')
    @functools.lru_cache(maxsize=4)
    def load(source):
        item = shared.cache_item(spec, source, 'fit')
        return item, transport.transport_gate(item), generated.generated_item(a, spec, source, records)
    logs = []; started = time.time()
    for step, (source, variant) in enumerate(order, 1):
        item, gate, gen = load(source)
        batch = {k: item[k][None].cuda().float() for k in ['target', 'lesion', 'boundary', 'far', 'interior']}
        f = item['features'][None].cuda(); gf = gen['features'][variant:variant+1].cuda()
        optimizer.zero_grad(set_to_none=True)
        pred = model(f, gate); paired, parts = full_loss(pred, batch, 'B1_original')
        paired = paired+roi_mean(abs(pred-batch['target']), batch['boundary'])
        output = model(gf, gate)
        background, structure = generated.generated_losses(output, batch['target'], item['outer_band'][None, None].cuda().float(), batch['boundary'], gate)
        paired_disp = displacement_loss(model, f, gate, batch['target'], batch['boundary'])
        gen_disp = displacement_loss(model, gf, gate, batch['target'], batch['boundary'])
        loss = paired+background+structure+paired_disp+gen_disp
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.delta.parameters()): raise RuntimeError('Invalid gradient')
        grad = torch.nn.utils.clip_grad_norm_(model.delta.parameters(), 1.); optimizer.step()
        parts.update(total=float(loss.detach()), generated_background=float(background.detach()),
                     generated_structure=float(structure.detach()), paired_displacement=float(paired_disp.detach()), generated_displacement=float(gen_disp.detach()))
        logs.append(dict(step=step, source=source, variant=variant, grad_norm=float(grad), **parts))
        if step == 1 or step % 32 == 0: print(f'SUPERVISED TRANSPORT {step}/192 elapsed={time.time()-started:.1f}s', flush=True)
    if any(not torch.equal(original[k], v) for k, v in model.base.state_dict().items()): raise RuntimeError('Base changed')
    torch.save({'status': 'EXPERIMENTAL_NOT_PROMOTED', 'delta_state': model.delta.cpu().state_dict(),
        'base_ae_sha256': AE_HASH, 'arm': a.arm, 'seed': a.seed, 'protocol_sha256': sha(a.trial/'PROTOCOL.json')}, run/'head.pt')
    pd.DataFrame(logs).to_csv(run/'TRAIN_LOG.csv', index=False)
    dump(run/'TRAIN_COMPLETE.json', {'status': 'TRAIN_COMPLETE_NOT_QUALITY_PASS', 'updates': len(order),
        'head_parameters': transport.PARAMETERS, 'frozen_base_head_unchanged': True,
        'head_sha256': sha(run/'head.pt'), 'runtime_seconds': time.time()-started,
        'peak_gpu_gb': torch.cuda.max_memory_allocated()/1024**3, 'generated_variants_seen': [0, 1],
        'generated_implementation_sha256': sha(Path(generated.__file__)),
        'generated_cache_manifest_sha256': sha(a.trial/'GENERATED_CACHE_COMPLETE.json'),
        'transport_implementation_sha256': sha(Path(transport.__file__)),
        'supervised_transport_implementation_sha256': sha(Path(__file__))})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--previous-trial', type=Path); p.add_argument('--diagnostic', type=Path)
    p.add_argument('--arm', default='B3_boundary'); p.add_argument('--seed', type=int, default=20260920)
    p.add_argument('--split', choices=['tune', 'audit'], default='tune'); a = p.parse_args()
    if a.mode in ['prepare', 'smoke', 'train']: globals()[a.mode](a)
    else: install(a.trial); getattr(shared, a.mode)(a)
