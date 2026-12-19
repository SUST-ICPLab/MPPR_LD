"""Trial12: shared intensity/outer transport, explicit purpose-specific inner transport."""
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
import repair_supervised_transport_trial as supervised
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha, AE_HASH

PARAMETERS = 3380
PURPOSES = ('paired', 'generated')


class BranchDelta(torch.nn.Module):
    def __init__(self, channels, kernel, padding):
        super().__init__()
        self.intensity = torch.nn.Conv3d(channels, 2, kernel, padding=padding)
        self.outer_transport = torch.nn.Conv3d(channels, 1, kernel, padding=padding)
        self.inner_transport = torch.nn.ModuleDict({p: torch.nn.Conv3d(channels, 1, kernel, padding=padding) for p in PURPOSES})
        for parameter in self.parameters():
            torch.nn.init.zeros_(parameter)

    def displacement(self, x, gate, *, purpose):
        if purpose not in PURPOSES:
            raise ValueError('purpose must be paired or generated')
        inner = self.inner_transport[purpose](x)
        outer = self.outer_transport(x)
        return torch.where(gate > 0, inner, outer).tanh()


class BranchTransportAdapter(torch.nn.Module):
    def __init__(self, base_head):
        super().__init__()
        self.base = copy.deepcopy(base_head).requires_grad_(False)
        self.delta = BranchDelta(base_head.in_channels+1, base_head.kernel_size, base_head.padding).to(device=base_head.weight.device, dtype=base_head.weight.dtype)

    def forward(self, feature, gate, *, purpose):
        base = torch.tanh(self.base(feature)); x = torch.cat([feature, gate], 1)
        raw_i = self.delta.intensity(x)
        selected_i = torch.where(gate > 0, raw_i[:, :1], raw_i[:, 1:2])
        displacement = self.delta.displacement(x, gate, purpose=purpose)
        b, _, d, h, w = base.shape
        zz, yy, xx = torch.meshgrid(torch.arange(d, device=base.device), torch.arange(h, device=base.device), torch.arange(w, device=base.device), indexing='ij')
        grid = torch.stack([xx/(w-1)*2-1, yy/(h-1)*2-1, zz/(d-1)*2-1], -1)[None].expand(b, -1, -1, -1, -1)
        disp = displacement*transport.TransportAdapter.normal(gate)
        offset = torch.stack([disp[:, 2]/max(w-1, 1)*2, disp[:, 1]/max(h-1, 1)*2, disp[:, 0]/max(d-1, 1)*2], -1)
        warped = F.grid_sample(base, grid+offset, mode='bilinear', padding_mode='border', align_corners=True)
        zero_warp = F.grid_sample(base, grid, mode='bilinear', padding_mode='border', align_corners=True)
        changed = (base+gate.abs()*.15*torch.tanh((selected_i+(warped-zero_warp))/.15)).clamp(-1, 1)
        return torch.where(gate != 0, changed, base)


def map_shared_state(state):
    mapped = {key: value.clone() for key, value in state.items() if key.startswith('intensity.')}
    for suffix in ['weight', 'bias']:
        mapped['outer_transport.'+suffix] = state['transport.'+suffix][1:2].clone()
        for purpose in PURPOSES:
            mapped['inner_transport.'+purpose+'.'+suffix] = state['transport.'+suffix][:1].clone()
    return mapped


def displacement_loss(model, feature, gate, target, boundary, *, purpose):
    with torch.no_grad():
        base = torch.tanh(model.base(feature))
        derivative = supervised.normal_derivative(base, transport.TransportAdapter.normal(gate))
        label = supervised.displacement_target(base, target, derivative)
        weight = gate.abs()*boundary*derivative.abs()
    predicted = model.delta.displacement(torch.cat([feature, gate], 1), gate, purpose=purpose)
    return (weight*abs(predicted-label)).sum()/(boundary*(gate != 0)).sum().clamp_min(1.)


def implementation_hashes():
    names = ['repair_branch_transport_trial.py', 'evaluate_branch_transport.py',
             'check_branch_transport_safety.py', 'verify_branch_transport_trial.py']
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def install(trial):
    spec = protocol(trial)
    if spec['branch_implementation_hashes'] != implementation_hashes():
        raise RuntimeError('Branch implementation changed')
    supervised.install(trial)


def prepare(a):
    private_path(a.trial); supervised.install(a.previous_trial); old = protocol(a.previous_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:
        raise RuntimeError('Prior trial not failed')
    diagnostic = json.loads(a.diagnostic.read_text())
    regpath = a.diagnostic.with_name('PROTOCOL.json'); reg = json.loads(regpath.read_text())
    if (diagnostic['status'] != 'FIT_ONLY_FIXED_BRANCH_SIDE_COMPOSITION' or diagnostic['n_fit_sources'] != 16
            or diagnostic['optimizer_updates'] != 0 or diagnostic['new_fits'] != 0
            or diagnostic['prior_metrics_maxabs_difference'] != 0 or diagnostic['protection_and_cap'] != 'PASS'
            or not diagnostic['unchanged_opposite_side_exact'] or diagnostic['protocol_sha256'] != sha(regpath)
            or reg['sources'] != old['splits']['fit'][1::2]):
        raise RuntimeError('Side diagnostic identity/scope invalid')
    a.trial.mkdir(exist_ok=False); spec = copy.deepcopy(old)
    spec.update(status='REGISTERED_BEFORE_PURPOSE_SPECIFIC_INNER_TRANSPORT', parameter_count=PARAMETERS,
        branch_implementation_hashes=implementation_hashes(), branch_side_result_sha256=sha(a.diagnostic),
        branch_side_protocol_sha256=sha(regpath), previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        module='Frozen AE; shared25->2 intensity, shared25->1 outer transport, separate25->1 paired/generated inner transport;3380 parameters.',
        initialization='All trainable heads zero, no warm-start.192 updates, original optimizer and losses.',
        inference_contract='128^3 source-support and lesion arrays plus explicit purpose=paired for reconstruction or purpose=generated for synthesis, including both lesion/null and all variants. No default purpose, no source MRI intensity, patient identity or split used for routing.',
        arm_meaning={'B1_original': 'Exact repair07 intensity control; mapped zero outer and both inner transport heads; no new updates.',
                     'B3_boundary': 'Shared intensity/outer, separate inner displacement heads for paired/generated objectives;192 updates from zero.'},
        rationale='Fit-only fixed side composition preserves nearly all branch-specific ASD gains with inner specialization, while outer-only has little ASD gain. Actual trial11 inner transport gradients differ across purposes. Test this narrow architecture change, not a claim of proven causal interference.',
        budget_note='192 steps and source/variant order unchanged. Candidate3380 trained parameters versus trial11 2704 and historical repair07 control1352. Separate inner heads each receive one branch per step; capacity/data-per-head/FLOPs are confounded, so success would not prove gradient conflict causality.',
        selection='Unchanged primary/expanded/supplemental gates, including >=5% paired-boundary gain over repair07. Final checkpoint only. Failure closes audit/second seed. Adaptive tune remains exploratory.')
    dump(a.trial/'PROTOCOL.json', spec)
    for name in ['CACHE_COMPLETE.json', 'GENERATED_CACHE_COMPLETE.json']:
        rec = json.loads((a.previous_trial/name).read_text())
        if rec['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Cache mismatch')
        rec['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/name, rec)
    source = a.previous_trial/'B1_original_seed20260920'; dest = a.trial/source.name; dest.mkdir()
    ck = torch_read(source/'head.pt'); done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json') or done['head_sha256'] != sha(source/'head.pt'):
        raise RuntimeError('Control provenance mismatch')
    if any(torch.count_nonzero(ck['delta_state'][key]) for key in ['transport.weight', 'transport.bias']):
        raise RuntimeError('Control transport is not zero')
    mapped = map_shared_state(ck['delta_state'])
    ck.update(delta_state=mapped, protocol_sha256=sha(a.trial/'PROTOCOL.json'), reused_from_head_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt'); shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done.update(head_parameters=PARAMETERS, head_sha256=sha(dest/'head.pt'), new_optimizer_updates=0, reused_control=True,
                historically_optimized_parameters=1352, routing='Both purposes have zero transport and identical original intensity.')
    dump(dest/'TRAIN_COMPLETE.json', done)


def smoke(a):
    shared.setup(); install(a.trial); spec = protocol(a.trial)
    if (a.trial/'ROUTING_SMOKE.json').exists(): raise RuntimeError('Smoke already exists')
    ae = shared.base_model(a); model = BranchTransportAdapter(tail_model(ae)); del ae
    control = BranchTransportAdapter(model.base)
    control.delta.load_state_dict(torch_read(a.trial/'B1_original_seed20260920/head.pt')['delta_state'])
    old_control = transport.TransportAdapter(model.base)
    old_control.delta.load_state_dict(torch_read(a.previous_trial/'B1_original_seed20260920/head.pt')['delta_state'])
    records = generated.cache_records(a); rows = []; displacement_rows = []; routing = []; maximum = 0.
    for source in spec['splits']['fit'][:4]:
        item = shared.cache_item(spec, source, 'fit'); gate = transport.transport_gate(item)
        gen = generated.generated_item(a, spec, source, records)
        target = item['target'][None].cuda(); boundary = item['boundary'][None].cuda().float()
        for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
            f = feature[None].cuda(); pred = model(f, gate, purpose=purpose)
            with torch.no_grad():
                baseline = torch.tanh(model.base(f))
                if not torch.equal(pred, baseline): raise RuntimeError('Initial identity failed')
                maximum = max(maximum, float(abs(control(f, gate, purpose=purpose)-old_control(f, gate)).max()))
            loss = displacement_loss(model, f, gate, target, boundary, purpose=purpose)
            named = list(model.delta.named_parameters())
            grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
            active = 0.; unused_exact = True
            for (name, _), grad in zip(named, grads):
                expected = name.startswith('outer_transport.') or name.startswith('inner_transport.'+purpose+'.')
                if expected:
                    if grad is None or not torch.isfinite(grad).all(): raise RuntimeError('Active supervision disconnected')
                    active += float(grad.square().sum())
                else: unused_exact = unused_exact and grad is None
            if active <= 0 or not unused_exact: raise RuntimeError('Incorrect displacement routing')
            displacement_rows.append({'loss': float(loss.detach()), 'gradient_norm': active**.5})
            routing.append({'purpose': purpose, 'unused_heads_disconnected': unused_exact, 'initial_identity_exact': True})
            if purpose == 'generated':
                losses = generated.generated_losses(pred, target, item['outer_band'][None, None].cuda().float(), boundary, gate)
                norms = []
                for objective in losses:
                    gradients = torch.autograd.grad(objective, tuple(model.delta.parameters()), retain_graph=True, allow_unused=True)
                    norm = float(torch.sqrt(sum(g.square().sum() for g in gradients if g is not None)))
                    if not np.isfinite(norm) or norm <= 0: raise RuntimeError('Generated gradient missing')
                    norms.append(norm)
                rows.append({'background_gradient_norm': norms[0], 'coarse_structure_gradient_norm': norms[1]})
    if maximum != 0: raise RuntimeError('Control parity failed')
    identity = {'protocol_sha256': sha(a.trial/'PROTOCOL.json')}
    dump(a.trial/'TRANSPORT_CONTROL_PARITY.json', dict(status='PASS_CONTROL_PARITY', fit_sources=4, maxabs=maximum, **identity))
    dump(a.trial/'DISPLACEMENT_SMOKE.json', dict(status='PASS', fit_sources=4, optimizer_updates=0, values=displacement_rows, **identity))
    dump(a.trial/'GENERATED_GRADIENT_SMOKE.json', dict(status='PASS_GRADIENT_PLUMBING_NOT_EFFICACY', fit_sources_checked=4, optimizer_updates=0, metrics=rows, **identity))
    dump(a.trial/'ROUTING_SMOKE.json', dict(status='PASS_EXPLICIT_PURPOSE_ROUTING', optimizer_updates=0, cases=routing, both_purpose_control_maxabs=maximum, **identity))

def train(a):
    shared.setup(); install(a.trial); spec = protocol(a.trial)
    if a.arm != 'B3_boundary' or a.seed not in spec['training_seeds']: raise RuntimeError('Unregistered training')
    for name in ['DISPLACEMENT_SMOKE.json', 'TRANSPORT_CONTROL_PARITY.json', 'GENERATED_GRADIENT_SMOKE.json', 'ROUTING_SMOKE.json']:
        smoke_result = json.loads((a.trial/name).read_text())
        if smoke_result['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Smoke identity changed')
    run = a.trial/f'{a.arm}_seed{a.seed}'; run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ae = shared.base_model(a); model = BranchTransportAdapter(tail_model(ae)); del ae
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
        pred = model(f, gate, purpose='paired'); paired, parts = full_loss(pred, batch, 'B1_original')
        paired = paired+roi_mean(abs(pred-batch['target']), batch['boundary'])
        output = model(gf, gate, purpose='generated')
        background, structure = generated.generated_losses(output, batch['target'], item['outer_band'][None, None].cuda().float(), batch['boundary'], gate)
        paired_disp = displacement_loss(model, f, gate, batch['target'], batch['boundary'], purpose='paired')
        gen_disp = displacement_loss(model, gf, gate, batch['target'], batch['boundary'], purpose='generated')
        loss = paired+background+structure+paired_disp+gen_disp
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.delta.parameters()): raise RuntimeError('Invalid gradient')
        grad = torch.nn.utils.clip_grad_norm_(model.delta.parameters(), 1.); optimizer.step()
        parts.update(total=float(loss.detach()), generated_background=float(background.detach()),
                     generated_structure=float(structure.detach()), paired_displacement=float(paired_disp.detach()), generated_displacement=float(gen_disp.detach()))
        logs.append(dict(step=step, source=source, variant=variant, grad_norm=float(grad), **parts))
        if step == 1 or step % 32 == 0: print(f'BRANCH INNER TRANSPORT {step}/192 elapsed={time.time()-started:.1f}s', flush=True)
    if any(not torch.equal(original[k], v) for k, v in model.base.state_dict().items()): raise RuntimeError('Base changed')
    torch.save({'status': 'EXPERIMENTAL_NOT_PROMOTED', 'delta_state': model.delta.cpu().state_dict(),
        'base_ae_sha256': AE_HASH, 'arm': a.arm, 'seed': a.seed, 'protocol_sha256': sha(a.trial/'PROTOCOL.json')}, run/'head.pt')
    pd.DataFrame(logs).to_csv(run/'TRAIN_LOG.csv', index=False)
    dump(run/'TRAIN_COMPLETE.json', {'status': 'TRAIN_COMPLETE_NOT_QUALITY_PASS', 'updates': len(order),
        'head_parameters': PARAMETERS, 'frozen_base_head_unchanged': True,
        'head_sha256': sha(run/'head.pt'), 'runtime_seconds': time.time()-started,
        'peak_gpu_gb': torch.cuda.max_memory_allocated()/1024**3, 'generated_variants_seen': [0, 1],
        'generated_implementation_sha256': sha(Path(generated.__file__)),
        'generated_cache_manifest_sha256': sha(a.trial/'GENERATED_CACHE_COMPLETE.json'),
        'transport_implementation_sha256': sha(Path(transport.__file__)),
        'supervised_transport_implementation_sha256': sha(Path(supervised.__file__)),
        'branch_implementation_hashes': implementation_hashes(), 'routing': 'Explicit paired/generated in both forward and displacement supervision'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--previous-trial', type=Path); p.add_argument('--diagnostic', type=Path)
    p.add_argument('--arm', default='B3_boundary'); p.add_argument('--seed', type=int, default=20260920)
    p.add_argument('--split', choices=['tune', 'audit'], default='tune'); a = p.parse_args()
    if a.mode in ['prepare', 'smoke', 'train']: globals()[a.mode](a)
    elif a.mode == 'evaluate':
        from evaluate_branch_transport import evaluate
        evaluate(a)
    else: install(a.trial); shared.select(a)
