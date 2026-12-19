"""Trial14: paired-only inner raw intensity, original single cumulative cap.

All heads zero-initialized, original192 updates/losses. Fixed trial13 inner
transport coordinates retained; generated forward does not use extra intensity.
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
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha, AE_HASH

PARAMETERS = 4056
transport = branch.transport
PURPOSES = branch.PURPOSES


class PairedIntensityAdapter(branch.BranchTransportAdapter):
    def __init__(self, base_head):
        super().__init__(base_head)
        self.delta.paired_intensity = torch.nn.Conv3d(base_head.in_channels+1, 1, base_head.kernel_size,
            padding=base_head.padding).to(device=base_head.weight.device, dtype=base_head.weight.dtype)
        for p in self.delta.paired_intensity.parameters(): torch.nn.init.zeros_(p)

    def forward(self, feature, gate, *, purpose):
        if purpose == 'generated': return super().forward(feature, gate, purpose=purpose)
        if purpose != 'paired': raise ValueError('purpose must be paired or generated')
        base = torch.tanh(self.base(feature)); x = torch.cat([feature, gate], 1)
        raw_i = self.delta.intensity(x)
        selected_i = torch.where(gate > 0, raw_i[:, :1], raw_i[:, 1:2])
        residual = self.delta.paired_intensity(x)
        selected_i = selected_i+torch.where(gate > 0, residual, torch.zeros_like(residual))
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
    result = {k: v.clone() for k, v in state.items()}
    result['paired_intensity.weight'] = torch.zeros_like(state['intensity.weight'][:1])
    result['paired_intensity.bias'] = torch.zeros_like(state['intensity.bias'][:1])
    return result


def conditioned_model(head, transforms):
    model = PairedIntensityAdapter(head)
    if set(transforms) != set(PURPOSES): raise ValueError('Both purpose transforms required')
    for purpose in PURPOSES:
        model.delta.inner_transport[purpose] = conditioned.ConditionedInner(model.delta.inner_transport[purpose], transforms[purpose])
    if sum(p.numel() for p in model.delta.parameters()) != PARAMETERS: raise RuntimeError('Capacity changed')
    return model


native_state = conditioned.native_state


def implementation_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in
        ['repair_paired_intensity_trial.py', 'evaluate_paired_intensity.py',
         'check_paired_intensity_safety.py', 'verify_paired_intensity_trial.py']}


def install(trial):
    conditioned.install(trial)
    if protocol(trial)['paired_intensity_implementation_hashes'] != implementation_hashes(): raise RuntimeError('Paired intensity implementation changed')


def transforms(trial):
    install(trial)
    return conditioned.transforms(trial)


def prepare(a):
    private_path(a.trial); conditioned.install(a.previous_trial); old = protocol(a.previous_trial)
    select = json.loads((a.previous_trial/'SELECTION.json').read_text())
    if select['selected'] is not None: raise RuntimeError('Previous trial not failed')
    reg = json.loads((a.diagnostic/'PROTOCOL.json').read_text()); result = json.loads((a.diagnostic/'RESULT.json').read_text())
    if (result['status'] != 'FIT_ONLY_PAIRED_INNER_INTENSITY_CAPACITY'
            or result['protocol_sha256'] != sha(a.diagnostic/'PROTOCOL.json')
            or reg['hashes']['trial'] != sha(a.previous_trial/'PROTOCOL.json')
            or reg['hashes']['candidate'] != sha(a.previous_trial/'B3_boundary_seed20260920/head.pt')
            or reg['fit_solve'] != old['splits']['fit'][::2] or reg['fit_check'] != old['splits']['fit'][1::2]
            or result['n_fit_solve'] != 16 or result['n_fit_check'] != 16
            or result['actual13_raw_and_forward_maxabs'] != 0 or not result['unchanged_outer_exact']
            or result['protection_and_cap'] != 'PASS'):
        raise RuntimeError('Diagnostic identity/scope invalid')
    a.trial.mkdir(exist_ok=False)
    shutil.copyfile(a.previous_trial/'INPUT_TRANSFORMS_PRIVATE.pt', a.trial/'INPUT_TRANSFORMS_PRIVATE.pt')
    spec = copy.deepcopy(old)
    spec.update(status='REGISTERED_BEFORE_PAIRED_INNER_INTENSITY_TRAINING', parameter_count=PARAMETERS,
        paired_intensity_implementation_hashes=implementation_hashes(),
        paired_intensity_diagnostic_protocol_sha256=sha(a.diagnostic/'PROTOCOL.json'),
        paired_intensity_diagnostic_result_sha256=sha(a.diagnostic/'RESULT.json'),
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        initialization='All4056 trainable parameters zero. Retain fixed input-only trial13 inner transport coordinates. No old-head or diagnostic coefficient initialization; original192 updates and final checkpoint only.',
        module='Trial13 architecture plus one paired-only25->1 kernel3 raw-intensity residual676 parameters at gate>0; total4056. Add before original single cumulative0.15tanh cap. Generated excludes extra intensity entirely.',
        arm_meaning={'B1_original': 'Exact original repair07 intensity control mapped with all transport and extra paired intensity zero; zero new updates.',
                     'B3_boundary': 'All4056 trainable parameters zero, original losses/order/192 updates, trial13 fixed inner transport coordinates and paired-only inner intensity.'},
        rationale='Completed16/16fit calibration suggests residual paired intensity capacity with fixed13transport. It is not proof of task interference or a quality pass. Test new capacity from zero under unchanged formal budget and metrics.',
        budget_note='192 updates, original source/variant order and optimizer unchanged.4056 parameters versus3380 intrial13; extra paired capacity changes effective clipping/regularization/compute. Shared heads retrain, so generated outputs may change despite residual exclusion. No additional epochs or diagnostic weight initialization.',
        selection='Every unchanged primary/expanded/supplemental gate, including5% paired-boundary gain over repair07. No second seed/audit unless all pass. Adaptive tune is exploratory.')
    if sha(a.trial/'INPUT_TRANSFORMS_PRIVATE.pt') != old['input_transforms_sha256']: raise RuntimeError('Transform identity changed')
    dump(a.trial/'PROTOCOL.json', spec)
    for name in ['CACHE_COMPLETE.json', 'GENERATED_CACHE_COMPLETE.json']:
        rec = json.loads((a.previous_trial/name).read_text())
        if rec['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Cache mismatch')
        rec['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/name, rec)
    source = a.previous_trial/'B1_original_seed20260920'; dest = a.trial/source.name; dest.mkdir()
    ck = torch_read(source/'head.pt'); done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json') or sha(source/'head.pt') != done['head_sha256']: raise RuntimeError('Control changed')
    ck.update(delta_state=map_previous_state(ck['delta_state']), protocol_sha256=sha(a.trial/'PROTOCOL.json'), reused_from_head_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt'); shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done.update(head_parameters=PARAMETERS, head_sha256=sha(dest/'head.pt'), reused_control=True, new_optimizer_updates=0,
                routing='Both purposes retain original control; all transport and paired-only extra intensity zero.')
    dump(dest/'TRAIN_COMPLETE.json', done)


def smoke(a):
    shared.setup(); spec = protocol(a.trial); fixed = transforms(a.trial)
    if (a.trial/'ROUTING_SMOKE.json').exists(): raise RuntimeError('Smoke already exists')
    ae = shared.base_model(a); head = tail_model(ae); del ae
    model = conditioned_model(head, fixed); native = PairedIntensityAdapter(head)
    control = PairedIntensityAdapter(head); previous = branch.BranchTransportAdapter(head)
    control.delta.load_state_dict(torch_read(a.trial/'B1_original_seed20260920/head.pt')['delta_state'])
    previous.delta.load_state_dict(torch_read(a.previous_trial/'B1_original_seed20260920/head.pt')['delta_state'])
    mapped = PairedIntensityAdapter(head)
    old_candidate = branch.BranchTransportAdapter(head)
    old_candidate.delta.load_state_dict(torch_read(a.previous_trial/'B3_boundary_seed20260920/head.pt')['delta_state'])
    mapped.delta.load_state_dict(map_previous_state(old_candidate.delta.state_dict()))
    records = generated.cache_records(a); residual_rows = []; route = []; disp_rows = []; gen_rows = []; maximum = 0.; export_max = 0.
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
                if not torch.equal(old_output, mapped_output): raise RuntimeError('Nonzero13 mapping failed')
                mapped.delta.paired_intensity.bias.fill_(.03)
                changed = mapped(f, gate, purpose=purpose)
                if not torch.equal(changed[gate <= 0], old_output[gate <= 0]): raise RuntimeError('Extra head changed outer/protected output')
                if purpose == 'generated' and not torch.equal(changed, old_output): raise RuntimeError('Extra head leaked into generated output')
                if purpose == 'paired' and torch.equal(changed, old_output): raise RuntimeError('Extra head inactive')
                mapped.delta.paired_intensity.bias.zero_()
            residual_grads = torch.autograd.grad(pred.sum(), tuple(model.delta.paired_intensity.parameters()), retain_graph=True, allow_unused=True)
            if purpose == 'generated':
                if any(g is not None for g in residual_grads): raise RuntimeError('Generated gradient leaked into paired intensity')
            elif any(g is None or not torch.isfinite(g).all() or g.abs().sum() == 0 for g in residual_grads):
                raise RuntimeError('Paired intensity gradient missing')
            residual_rows.append(dict(purpose=purpose, prior_nonzero_mapping_exact=True, outer_protected_exact=True, generated_exclusion_exact=True, gradient_routing_pass=True))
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
    dump(a.trial/'PAIRED_INTENSITY_SMOKE.json', dict(status='PASS_ZERO_PAIRED_INTENSITY_COORDINATES', native_fold_maxabs=export_max,
        optimized_parameters=sum(p.numel() for p in model.delta.parameters()), fixed_buffer_elements=sum(b.numel() for b in model.delta.buffers()),
        implementation_hashes=implementation_hashes(), residual_checks=residual_rows, **identity))


def train(a):
    shared.setup(); fixed = transforms(a.trial); spec = protocol(a.trial)
    if a.arm != 'B3_boundary' or a.seed not in spec['training_seeds']: raise RuntimeError('Unregistered training')
    for name in ['DISPLACEMENT_SMOKE.json', 'TRANSPORT_CONTROL_PARITY.json', 'GENERATED_GRADIENT_SMOKE.json', 'ROUTING_SMOKE.json', 'PAIRED_INTENSITY_SMOKE.json']:
        if json.loads((a.trial/name).read_text())['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Smoke changed')
    run = a.trial/f'{a.arm}_seed{a.seed}'; run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ae = shared.base_model(a); model = conditioned_model(tail_model(ae), fixed); del ae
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
        if step == 1 or step % 32 == 0: print(f'PAIRED INNER INTENSITY {step}/192 elapsed={time.time()-started:.1f}s', flush=True)
    if any(not torch.equal(value, frozen[key]) for key, value in model.base.state_dict().items()): raise RuntimeError('Frozen base changed')
    if any(not torch.equal(value, buffers[key]) for key, value in model.delta.named_buffers()): raise RuntimeError('Fixed input coordinates changed')
    native = PairedIntensityAdapter(model.base).eval(); native.delta.load_state_dict(native_state(model)); maximum = 0.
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
        'paired_intensity_implementation_hashes': implementation_hashes(),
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
        from evaluate_paired_intensity import evaluate
        evaluate(a)
    else: install(a.trial); shared.select(a)
