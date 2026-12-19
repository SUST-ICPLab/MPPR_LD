"""Trial15: directly purpose-specific inner intensity, matched4056 capacity.

All heads zero-initialized, original192 updates/losses. Fixed trial13 inner
transport coordinates retained; each purpose has its own direct inner intensity.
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
import repair_branch_transport_trial as branch
import repair_conditioned_transport_trial as conditioned
import repair_paired_intensity_trial as previous_architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha, AE_HASH

PARAMETERS = 4056
transport = branch.transport
PURPOSES = branch.PURPOSES


class PurposeIntensity(torch.nn.Module):
    def __init__(self, channels, kernel, padding):
        super().__init__(); self.padding = padding
        self.inner = torch.nn.ModuleDict({p: torch.nn.Conv3d(channels, 1, kernel, padding=padding) for p in PURPOSES})
        self.outer = torch.nn.Conv3d(channels, 1, kernel, padding=padding)
        for parameter in self.parameters(): torch.nn.init.zeros_(parameter)

    def forward(self, x, *, purpose):
        if purpose not in PURPOSES: raise ValueError('purpose must be paired or generated')
        active = self.inner[purpose]
        # Retain the two-output convolution arithmetic of the registered control.
        weight = torch.cat([active.weight, self.outer.weight], 0)
        bias = torch.cat([active.bias, self.outer.bias], 0)
        return F.conv3d(x, weight, bias, padding=self.padding)


class DirectIntensityAdapter(branch.BranchTransportAdapter):
    def __init__(self, base_head):
        super().__init__(base_head)
        self.delta.intensity = PurposeIntensity(base_head.in_channels+1, base_head.kernel_size,
            base_head.padding).to(device=base_head.weight.device, dtype=base_head.weight.dtype)

    def forward(self, feature, gate, *, purpose):
        base = torch.tanh(self.base(feature)); x = torch.cat([feature, gate], 1)
        raw_i = self.delta.intensity(x, purpose=purpose)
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


def map_previous_state(state):
    # Only controls and numerical smoke checks use mapping. Training starts zero.
    result = {k: v.clone() for k, v in state.items() if k.startswith(('inner_transport.', 'outer_transport.'))}
    for suffix in ['weight', 'bias']:
        common = state['intensity.'+suffix]
        result['intensity.outer.'+suffix] = common[1:2].clone()
        result['intensity.inner.generated.'+suffix] = common[:1].clone()
        result['intensity.inner.paired.'+suffix] = common[:1]+state['paired_intensity.'+suffix]
    return result


def conditioned_model(head, transforms):
    model = DirectIntensityAdapter(head)
    if set(transforms) != set(PURPOSES): raise ValueError('Both purpose transforms required')
    for purpose in PURPOSES:
        model.delta.inner_transport[purpose] = conditioned.ConditionedInner(model.delta.inner_transport[purpose], transforms[purpose])
    if sum(p.numel() for p in model.delta.parameters()) != PARAMETERS: raise RuntimeError('Capacity changed')
    return model


native_state = conditioned.native_state


def implementation_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in
        ['repair_direct_intensity_trial.py', 'evaluate_direct_intensity.py',
         'check_direct_intensity_safety.py', 'verify_direct_intensity_trial.py']}


def install(trial):
    previous_architecture.install(trial)
    if protocol(trial)['direct_intensity_implementation_hashes'] != implementation_hashes(): raise RuntimeError('Direct intensity implementation changed')


def transforms(trial):
    install(trial)
    return conditioned.transforms(trial)


def prepare(a):
    private_path(a.trial); previous_architecture.install(a.previous_trial); old = protocol(a.previous_trial)
    select = json.loads((a.previous_trial/'SELECTION.json').read_text())
    if select['selected'] is not None: raise RuntimeError('Previous trial not failed')
    reg = json.loads((a.diagnostic/'PROTOCOL.json').read_text()); result = json.loads((a.diagnostic/'RESULT.json').read_text())
    if (result['status'] != 'FIT_ONLY_FIXED_TRIAL14_INTENSITY_DECOMPOSITION'
            or result['protocol_sha256'] != sha(a.diagnostic/'PROTOCOL.json')
            or reg['hashes']['current_PROTOCOL.json'] != sha(a.previous_trial/'PROTOCOL.json')
            or reg['hashes']['current_B3_boundary_seed20260920/head.pt'] != sha(a.previous_trial/'B3_boundary_seed20260920/head.pt')
            or reg['sources'] != old['splits']['fit'][1::2] or result['n_fit_sources'] != 16
            or result['optimizer_updates'] != 0 or result['new_fits'] != 0
            or result['original13_and_control_mapping_maxabs'] != 0 or not result['extra_only_outer_and_generated_exact']
            or not result['source_checkpoint_records_unchanged'] or result['protection_and_cap'] != 'PASS'):
        raise RuntimeError('Fixed diagnostic identity/scope invalid')
    a.trial.mkdir(exist_ok=False)
    shutil.copyfile(a.previous_trial/'INPUT_TRANSFORMS_PRIVATE.pt', a.trial/'INPUT_TRANSFORMS_PRIVATE.pt')
    spec = copy.deepcopy(old)
    spec.update(status='REGISTERED_BEFORE_DIRECT_PURPOSE_INNER_INTENSITY', parameter_count=PARAMETERS,
        direct_intensity_implementation_hashes=implementation_hashes(),
        intensity_coupling_protocol_sha256=sha(a.diagnostic/'PROTOCOL.json'),
        intensity_coupling_result_sha256=sha(a.diagnostic/'RESULT.json'),
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        initialization='All4056 trainable parameters zero; original192updates/losses/optimizer/source-variant order. Fixed input-only inner transport matrices retained, no old or recombined checkpoint initialization.',
        module='Direct paired/generated25->1 inner intensity, shared25->1 outer intensity; shared outer transport and separate purpose inner transport.4056 parameters, same function capacity as14 paired=A+B/generated=A, now paired=P/generated=G. Single original cumulative0.15tanh cap.',
        intensity_coordinates='Direct P/G inner intensities receive only their purpose loss. Shared outer intensity/transport and global gradient clipping remain coupled. AdamW weight decay and clipping act in changed intensity coordinates; not a guarantee of less overfit or better generated diversity. Selected inner+shared outer kernels concatenate into original two-output convolution arithmetic.',
        prior_nonzero_mapping_tolerance=2e-6,
        arm_meaning={'B1_original': 'Exact original repair07 intensity control; same inner copied for each purpose, shared original outer; all transport zero. Zero new updates.',
                     'B3_boundary': 'Direct-purpose inner intensity with fixed13 transport coordinates, all4056zero, original192updates and objectives.'},
        rationale='Completed16fit fixed-head decomposition: removing14extra hurts every paired boundary; restoring13 shared intensity recovers diversity but worsens ASD13/16. Formal14fails paired control gain and per-source diversity. Test equal-capacity intensity coordinates without assuming fixed swaps prove optimizer causality.',
        budget_note='4056parameters and192updates matched to14; same original losses/order. No extra epochs or old-weight initialization. One selected two-output intensity convolution replaces14 separate extra convolution forpaired; FLOPs and effective regularization differ.',
        selection='Every unchanged original/expanded/supplemental gate; paired boundary must beat repair07by5%, every-source whole diversity0.95-1.05. Final checkpoint only. No second seed/audit unless all pass; adaptive tune remains exploratory.')
    if sha(a.trial/'INPUT_TRANSFORMS_PRIVATE.pt') != old['input_transforms_sha256']: raise RuntimeError('Input matrix identity changed')
    dump(a.trial/'PROTOCOL.json', spec)
    for name in ['CACHE_COMPLETE.json', 'GENERATED_CACHE_COMPLETE.json']:
        rec = json.loads((a.previous_trial/name).read_text())
        if rec['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Cache mismatch')
        rec['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/name, rec)
    source = a.previous_trial/'B1_original_seed20260920'; dest = a.trial/source.name; dest.mkdir()
    ck = torch_read(source/'head.pt'); done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json') or sha(source/'head.pt') != done['head_sha256']: raise RuntimeError('Control changed')
    if any(torch.count_nonzero(v) for k, v in ck['delta_state'].items() if not k.startswith('intensity.')): raise RuntimeError('Control extra/transport notzero')
    ck.update(delta_state=map_previous_state(ck['delta_state']), protocol_sha256=sha(a.trial/'PROTOCOL.json'), reused_from_head_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt'); shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done.update(head_parameters=PARAMETERS, head_sha256=sha(dest/'head.pt'), reused_control=True, new_optimizer_updates=0,
                routing='Identical original control inner for each purpose, original shared outer; all transport zero.')
    dump(dest/'TRAIN_COMPLETE.json', done)


def smoke(a):
    shared.setup(); spec = protocol(a.trial); fixed = transforms(a.trial)
    if (a.trial/'ROUTING_SMOKE.json').exists(): raise RuntimeError('Smoke already exists')
    ae = shared.base_model(a); head = tail_model(ae); del ae
    model = conditioned_model(head, fixed); native = DirectIntensityAdapter(head)
    control = DirectIntensityAdapter(head); previous = previous_architecture.PairedIntensityAdapter(head)
    control.delta.load_state_dict(torch_read(a.trial/'B1_original_seed20260920/head.pt')['delta_state'])
    previous.delta.load_state_dict(torch_read(a.previous_trial/'B1_original_seed20260920/head.pt')['delta_state'])
    mapped = DirectIntensityAdapter(head)
    old_candidate = previous_architecture.PairedIntensityAdapter(head)
    old_candidate.delta.load_state_dict(torch_read(a.previous_trial/'B3_boundary_seed20260920/head.pt')['delta_state'])
    mapped.delta.load_state_dict(map_previous_state(old_candidate.delta.state_dict()))
    records = generated.cache_records(a); intensity_rows = []; route = []; disp_rows = []; gen_rows = []; maximum = 0.; export_max = 0.; mapping_max = 0.
    for source in spec['splits']['fit'][:4]:
        item = shared.cache_item(spec, source, 'fit'); gate = branch.transport.transport_gate(item)
        gen = generated.generated_item(a, spec, source, records)
        target = item['target'][None].cuda(); boundary = item['boundary'][None].cuda().float()
        for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
            f = feature[None].cuda(); pred = model(f, gate, purpose=purpose)
            with torch.no_grad():
                if not torch.equal(pred, torch.tanh(model.base(f))): raise RuntimeError('Zero identity failed')
                native.delta.load_state_dict(native_state(model))
                export_max = max(export_max, float(abs(pred-native(f, gate, purpose=purpose)).max()))
                maximum = max(maximum, float(abs(control(f, gate, purpose=purpose)-previous(f, gate, purpose=purpose)).max()))
            with torch.no_grad():
                old_output = old_candidate(f, gate, purpose=purpose)
                mapped_output = mapped(f, gate, purpose=purpose)
                difference = float(abs(old_output-mapped_output).max()); mapping_max = max(mapping_max, difference)
                if difference > spec['prior_nonzero_mapping_tolerance']: raise RuntimeError('Nonzero14 coordinate mapping exceeded tolerance')
                other = 'generated' if purpose == 'paired' else 'paired'
                unchanged_other = mapped(f, gate, purpose=other)
                saved = mapped.delta.intensity.inner[purpose].bias.clone()
                mapped.delta.intensity.inner[purpose].bias.add_(.03)
                changed = mapped(f, gate, purpose=purpose)
                if not torch.equal(changed[gate <= 0], mapped_output[gate <= 0]): raise RuntimeError('Inner intensity changed outer/protected output')
                if not torch.equal(mapped(f, gate, purpose=other), unchanged_other): raise RuntimeError('Inner intensity entered opposite purpose')
                if torch.equal(changed, mapped_output): raise RuntimeError('Active intensity missing')
                mapped.delta.intensity.inner[purpose].bias.copy_(saved)
            named_i = list(model.delta.intensity.named_parameters())
            grads_i = torch.autograd.grad(pred.sum(), [p for _, p in named_i], retain_graph=True, allow_unused=True)
            for (name, _), grad in zip(named_i, grads_i):
                if name.startswith('inner.'+other+'.'):
                    if grad is not None: raise RuntimeError('Opposite intensity gradient connected')
                elif grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
                    raise RuntimeError('Active/shared intensity gradient missing')
            intensity_rows.append(dict(purpose=purpose, outer_protected_exact=True, opposite_purpose_exact=True, gradient_routing_pass=True))
            loss = branch.displacement_loss(model, f, gate, target, boundary, purpose=purpose)
            named = list(model.delta.named_parameters()); grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
            active = 0.; unused_exact = True
            for (name, _), grad in zip(named, grads):
                expected = name.startswith('outer_transport.') or name.startswith('inner_transport.'+purpose+'.')
                if expected:
                    if grad is None or not torch.isfinite(grad).all(): raise RuntimeError('Active gradient disconnected')
                    active += float(grad.square().sum())
                else: unused_exact = unused_exact and grad is None
            if active <= 0 or not unused_exact: raise RuntimeError('Incorrect routing')
            disp_rows.append({'loss': float(loss.detach()), 'gradient_norm': active**.5})
            route.append({'purpose': purpose, 'unused_heads_disconnected': unused_exact, 'initial_identity_exact': True})
            if purpose == 'generated':
                losses = generated.generated_losses(pred, target, item['outer_band'][None, None].cuda().float(), boundary, gate)
                norms = []
                for objective in losses:
                    gs = torch.autograd.grad(objective, tuple(model.delta.parameters()), retain_graph=True, allow_unused=True)
                    norm = float(torch.sqrt(sum(g.square().sum() for g in gs if g is not None)))
                    if not np.isfinite(norm) or norm <= 0: raise RuntimeError('Generated gradient missing')
                    norms.append(norm)
                gen_rows.append({'background_gradient_norm': norms[0], 'coarse_structure_gradient_norm': norms[1]})
    if maximum != 0 or export_max != 0: raise RuntimeError('Control or zero-fold parity failed')
    identity = {'protocol_sha256': sha(a.trial/'PROTOCOL.json')}
    dump(a.trial/'TRANSPORT_CONTROL_PARITY.json', dict(status='PASS_CONTROL_PARITY', fit_sources=4, maxabs=maximum, **identity))
    dump(a.trial/'DISPLACEMENT_SMOKE.json', dict(status='PASS', fit_sources=4, optimizer_updates=0, values=disp_rows, **identity))
    dump(a.trial/'GENERATED_GRADIENT_SMOKE.json', dict(status='PASS_GRADIENT_PLUMBING_NOT_EFFICACY', fit_sources_checked=4, optimizer_updates=0, metrics=gen_rows, **identity))
    dump(a.trial/'ROUTING_SMOKE.json', dict(status='PASS_EXPLICIT_PURPOSE_ROUTING', optimizer_updates=0, cases=route, both_purpose_control_maxabs=maximum, **identity))
    dump(a.trial/'DIRECT_INTENSITY_SMOKE.json', dict(status='PASS_ZERO_DIRECT_INTENSITY_COORDINATES', native_fold_maxabs=export_max,
        optimized_parameters=sum(p.numel() for p in model.delta.parameters()), fixed_buffer_elements=sum(b.numel() for b in model.delta.buffers()),
        implementation_hashes=implementation_hashes(), intensity_checks=intensity_rows, prior_nonzero_mapping_maxabs=mapping_max, **identity))


def train(a):
    shared.setup(); fixed = transforms(a.trial); spec = protocol(a.trial)
    if a.arm != 'B3_boundary' or a.seed not in spec['training_seeds']: raise RuntimeError('Unregistered training')
    for name in ['DISPLACEMENT_SMOKE.json', 'TRANSPORT_CONTROL_PARITY.json', 'GENERATED_GRADIENT_SMOKE.json', 'ROUTING_SMOKE.json', 'DIRECT_INTENSITY_SMOKE.json']:
        if json.loads((a.trial/name).read_text())['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Smoke changed')
    run = a.trial/f'{a.arm}_seed{a.seed}'; run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ae = shared.base_model(a); model = conditioned_model(tail_model(ae), fixed); del ae
    if any(torch.count_nonzero(p) for p in model.delta.parameters()): raise RuntimeError('Training initialization notzero')
    frozen = {key: value.detach().clone() for key, value in model.base.state_dict().items()}
    buffers = {key: value.detach().clone() for key, value in model.delta.named_buffers()}
    optimizer = torch.optim.AdamW(model.delta.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'])
    records = generated.cache_records(a); order = []
    for epoch in range(spec['epochs']): order.extend((s, epoch % 2) for s in rng.permutation(spec['splits']['fit']).tolist())
    if len(order) != spec['updates'] or len(order) != 192: raise RuntimeError('Budget changed')
    @functools.lru_cache(maxsize=4)
    def load(source):
        item = shared.cache_item(spec, source, 'fit')
        return item, branch.transport.transport_gate(item), generated.generated_item(a, spec, source, records)
    logs = []; started = time.time()
    for step, (source, variant) in enumerate(order, 1):
        item, gate, gen = load(source)
        batch = {key: item[key][None].cuda().float() for key in ['target', 'lesion', 'boundary', 'far', 'interior']}
        f = item['features'][None].cuda(); gf = gen['features'][variant:variant+1].cuda()
        optimizer.zero_grad(set_to_none=True)
        pred = model(f, gate, purpose='paired'); paired, parts = full_loss(pred, batch, 'B1_original')
        paired = paired+roi_mean(abs(pred-batch['target']), batch['boundary'])
        output = model(gf, gate, purpose='generated')
        background, structure = generated.generated_losses(output, batch['target'], item['outer_band'][None, None].cuda().float(), batch['boundary'], gate)
        paired_disp = branch.displacement_loss(model, f, gate, batch['target'], batch['boundary'], purpose='paired')
        gen_disp = branch.displacement_loss(model, gf, gate, batch['target'], batch['boundary'], purpose='generated')
        loss = paired+background+structure+paired_disp+gen_disp
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.delta.parameters()): raise RuntimeError('Invalid gradient')
        grad = torch.nn.utils.clip_grad_norm_(model.delta.parameters(), 1.); optimizer.step()
        parts.update(total=float(loss.detach()), generated_background=float(background.detach()), generated_structure=float(structure.detach()),
                     paired_displacement=float(paired_disp.detach()), generated_displacement=float(gen_disp.detach()))
        logs.append(dict(step=step, source=source, variant=variant, grad_norm=float(grad), **parts))
        if step == 1 or step % 32 == 0: print(f'DIRECT INNER INTENSITY {step}/192 elapsed={time.time()-started:.1f}s', flush=True)
    if any(not torch.equal(value, frozen[key]) for key, value in model.base.state_dict().items()): raise RuntimeError('Frozen base changed')
    if any(not torch.equal(value, buffers[key]) for key, value in model.delta.named_buffers()): raise RuntimeError('Fixed input coordinates changed')
    native = DirectIntensityAdapter(model.base).eval(); native.delta.load_state_dict(native_state(model)); maximum = 0.
    with torch.no_grad():
        for source in spec['splits']['fit'][:4]:
            item, gate, gen = load(source)
            for purpose, feature in [('paired', item['features']), ('generated', gen['features'][0]), ('generated', gen['features'][1])]:
                f = feature[None].cuda(); output = model(f, gate, purpose=purpose); folded = native(f, gate, purpose=purpose)
                maximum = max(maximum, float(abs(output-folded).max())); base = torch.tanh(model.base(f))
                if not torch.equal(output[gate == 0], base[gate == 0]) or float((abs(output-base)-.15*abs(gate)).max()) > 1e-6: raise RuntimeError('Final protection/cap failed')
    if maximum != 0: raise RuntimeError('Final native fold not exact')
    torch.save({'status': 'EXPERIMENTAL_COORDINATES_NOT_PROMOTED', 'delta_state': model.delta.cpu().state_dict(),
                'protocol_sha256': sha(a.trial/'PROTOCOL.json')}, run/'TRAINING_COORDINATES_PRIVATE.pt')
    torch.save({'status': 'EXPERIMENTAL_NOT_PROMOTED', 'delta_state': native.delta.cpu().state_dict(), 'base_ae_sha256': AE_HASH,
                'arm': a.arm, 'seed': a.seed, 'protocol_sha256': sha(a.trial/'PROTOCOL.json')}, run/'head.pt')
    pd.DataFrame(logs).to_csv(run/'TRAIN_LOG.csv', index=False)
    dump(run/'TRAIN_COMPLETE.json', {'status': 'TRAIN_COMPLETE_NOT_QUALITY_PASS', 'updates': len(order), 'head_parameters': PARAMETERS,
        'frozen_base_head_unchanged': True, 'fixed_input_transforms_unchanged': True, 'all_zero_initialization': True,
        'head_sha256': sha(run/'head.pt'), 'training_coordinates_sha256': sha(run/'TRAINING_COORDINATES_PRIVATE.pt'),
        'input_transforms_sha256': spec['input_transforms_sha256'], 'native_fold_maxabs': maximum, 'native_fold_fit_sources': 4,
        'native_fold_purposes_and_variants': ['paired', 'generated0', 'generated1'],
        'runtime_seconds': time.time()-started, 'peak_gpu_gb': torch.cuda.max_memory_allocated()/1024**3,
        'generated_variants_seen': [0, 1], 'generated_implementation_sha256': sha(Path(generated.__file__)),
        'generated_cache_manifest_sha256': sha(a.trial/'GENERATED_CACHE_COMPLETE.json'),
        'transport_implementation_sha256': sha(Path(branch.transport.__file__)),
        'supervised_transport_implementation_sha256': sha(Path(branch.supervised.__file__)),
        'branch_implementation_hashes': branch.implementation_hashes(), 'conditioned_implementation_hashes': conditioned.implementation_hashes(),
        'paired_intensity_implementation_hashes': previous_architecture.implementation_hashes(),
        'direct_intensity_implementation_hashes': implementation_hashes(),
        'routing': 'Explicit paired/generated in forward and supervision; native folded state for all quality evaluation'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--previous-trial', type=Path); p.add_argument('--diagnostic', type=Path)
    p.add_argument('--arm', default='B3_boundary'); p.add_argument('--seed', type=int, default=20260920)
    p.add_argument('--split', choices=['tune', 'audit'], default='tune'); a = p.parse_args()
    if a.mode in ['prepare', 'smoke', 'train']: globals()[a.mode](a)
    elif a.mode == 'evaluate':
        install(a.trial)
        from evaluate_direct_intensity import evaluate
        evaluate(a)
    else: install(a.trial); shared.select(a)
