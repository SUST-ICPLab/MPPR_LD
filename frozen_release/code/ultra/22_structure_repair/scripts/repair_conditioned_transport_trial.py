"""Trial13: fixed input conditioning of inner transport, same native inference.

Train inner coefficients theta in beta=B theta coordinates, with B estimated
from input-only fit moments. Fold to the unchanged trial12 native convolution
for all quality evaluation and deployment. No analytic target weights reused.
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
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha, AE_HASH


class ConditionedInner(torch.nn.Module):
    def __init__(self, head, transform):
        super().__init__()
        self.shape = tuple(head.weight.shape); self.padding = head.padding
        dimension = head.weight.numel()+head.bias.numel()
        transform = torch.as_tensor(transform, device=head.weight.device, dtype=torch.float64)
        if tuple(transform.shape) != (dimension, dimension) or not torch.isfinite(transform).all():
            raise ValueError('Invalid fixed input transform')
        self.register_buffer('transform', transform.clone())
        self.theta = torch.nn.Parameter(torch.zeros(dimension, device=head.weight.device, dtype=head.weight.dtype))

    def native_coefficients(self):
        # Small dense calculation in double; native convolution remains FP32.
        beta = (self.transform@self.theta.to(self.transform.dtype)).to(self.theta.dtype)
        return beta[:-1].reshape(self.shape), beta[-1:]

    def forward(self, x):
        weight, bias = self.native_coefficients()
        return F.conv3d(x, weight, bias, padding=self.padding)


def conditioned_model(head, transforms):
    model = branch.BranchTransportAdapter(head)
    if set(transforms) != set(branch.PURPOSES): raise ValueError('Both purpose transforms required')
    for purpose in branch.PURPOSES:
        model.delta.inner_transport[purpose] = ConditionedInner(model.delta.inner_transport[purpose], transforms[purpose])
    if sum(p.numel() for p in model.delta.parameters()) != branch.PARAMETERS: raise RuntimeError('Capacity changed')
    return model


def native_state(model):
    state = {key: value.detach().clone() for key, value in model.delta.state_dict().items()
             if not key.startswith('inner_transport.')}
    for purpose in branch.PURPOSES:
        weight, bias = model.delta.inner_transport[purpose].native_coefficients()
        state['inner_transport.'+purpose+'.weight'] = weight.detach().clone()
        state['inner_transport.'+purpose+'.bias'] = bias.detach().clone()
    return state


def implementation_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in
            ['repair_conditioned_transport_trial.py', 'verify_conditioned_transport_trial.py']}


def install(trial):
    spec = protocol(trial); branch.install(trial)
    if spec['conditioned_implementation_hashes'] != implementation_hashes(): raise RuntimeError('Conditioned implementation changed')
    if sha(trial/'INPUT_TRANSFORMS_PRIVATE.pt') != spec['input_transforms_sha256']: raise RuntimeError('Input transform changed')


def transforms(trial):
    install(trial)
    payload = torch_read(trial/'INPUT_TRANSFORMS_PRIVATE.pt')
    if payload['source_protocol_sha256'] != protocol(trial)['conditioning_protocol_sha256']: raise RuntimeError('Transform provenance mismatch')
    return payload['transforms']


def prepare(a):
    private_path(a.trial); branch.install(a.previous_trial); old = protocol(a.previous_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None: raise RuntimeError('Previous trial not failed')
    reg = json.loads((a.conditioning/'PROTOCOL.json').read_text())
    result = json.loads((a.conditioning/'RESULT.json').read_text())
    if (result['status'] != 'FIT_ONLY_INNER_FEATURE_CONDITIONING_AUDIT'
            or result['protocol_sha256'] != sha(a.conditioning/'PROTOCOL.json')
            or reg['hashes']['trial'] != sha(a.previous_trial/'PROTOCOL.json')
            or reg['fit_solve'] != old['splits']['fit'][::2] or reg['fit_check'] != old['splits']['fit'][1::2]
            or result['component_loss_reproduction_maxabs'] != 0 or not result['fixed_parameters_exact']
            or result['protection_and_cap'] != 'PASS'
            or any(result['check_negative_counts'][p]['conditioned_total_derivative'] != 16 for p in branch.PURPOSES)):
        raise RuntimeError('Conditioning evidence/scope invalid')
    matrices = torch_read(a.conditioning/'PRECONDITIONER_PRIVATE.pt')
    if matrices['protocol_sha256'] != sha(a.conditioning/'PROTOCOL.json'): raise RuntimeError('Matrix provenance mismatch')
    a.trial.mkdir(exist_ok=False)
    torch.save({'status': 'FIXED_INPUT_ONLY_TRAINING_COORDINATES', 'source_protocol_sha256': matrices['protocol_sha256'],
                'transforms': {p: torch.from_numpy(np.asarray(matrices['matrices'][p]['transform']).copy()) for p in branch.PURPOSES}},
               a.trial/'INPUT_TRANSFORMS_PRIVATE.pt')
    spec = copy.deepcopy(old)
    spec.update(status='REGISTERED_BEFORE_INPUT_CONDITIONED_INNER_TRAINING',
        conditioned_implementation_hashes=implementation_hashes(), conditioning_protocol_sha256=sha(a.conditioning/'PROTOCOL.json'),
        conditioning_result_sha256=sha(a.conditioning/'RESULT.json'), input_transforms_sha256=sha(a.trial/'INPUT_TRANSFORMS_PRIVATE.pt'),
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'), previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        initialization='All3380 trainable coefficients zero. Inner effective beta=B theta; fixed input-only matrices, no old or analytic fitted weights. Original6epochs/192updates and source/variant order.',
        module='Unchanged trial12 native inference: shared intensity/outer and explicit purpose inner transport,3380 parameters. Train inner coefficients in fixed regularized input coordinates and fold to native25->1 convolutions.',
        training_coordinates='Per-purpose B from original16fit-solve input/gate/B0-derivative moments; symmetric inverse square root after feature RMS scaling and ridge0.001, intercept unpenalized. Fixed2x676x676 double buffers; dense beta=B theta in double then FP32 native convolution.',
        optimizer_note='Original AdamWlr1e-4 wd1e-4 and global gradient clip1 applied in new theta coordinates for inner heads; intensity/outer coordinates unchanged. This changes effective step geometry, weight decay and clipping, not just feature scaling; the earlier raw-gradient preconditioning audit is motivation, not a prediction of actual Adam trajectories.',
        arm_meaning={'B1_original': 'Exact original repair07 intensity control, zero transport; same native trial12 mapping; zero new updates.',
                     'B3_boundary': 'All heads fromzero192updates, original objectives, fixed input-conditioned inner coordinates; native folded checkpoint.'},
        budget_note='192updates,3380trainable parameters and data/variant order unchanged fromtrial12. Extra input-moment computation and fixed matrix multiplies mean FLOPs differ. No additional epochs, best-checkpoint selection or analytic coefficient initialization.',
        inference_contract=old['inference_contract'],
        rationale='Matched tanh analytic inner improves exact joint objectives and current directional derivatives for both16fit-check branches. Input-conditioned mean-gradient directions improve every total derivative at equal sampled prediction RMS. Test fixed training coordinates, not loss changes or extra training.',
        selection='Every unchanged primary/expanded/supplemental gate; final checkpoint only. Failure closes audit/second seed. Must still beat repair07 paired boundary by5%; descriptive comparison withtrial12 also required.')
    dump(a.trial/'PROTOCOL.json', spec)
    for name in ['CACHE_COMPLETE.json', 'GENERATED_CACHE_COMPLETE.json']:
        rec = json.loads((a.previous_trial/name).read_text())
        if rec['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Cache mismatch')
        rec['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/name, rec)
    source = a.previous_trial/'B1_original_seed20260920'; dest = a.trial/source.name; dest.mkdir()
    ck = torch_read(source/'head.pt'); done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json') or sha(source/'head.pt') != done['head_sha256']: raise RuntimeError('Control changed')
    ck.update(protocol_sha256=sha(a.trial/'PROTOCOL.json'), reused_from_head_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt'); shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done.update(head_sha256=sha(dest/'head.pt'), reused_control=True, new_optimizer_updates=0)
    dump(dest/'TRAIN_COMPLETE.json', done)


def smoke(a):
    shared.setup(); spec = protocol(a.trial); fixed = transforms(a.trial)
    if (a.trial/'ROUTING_SMOKE.json').exists(): raise RuntimeError('Smoke already exists')
    ae = shared.base_model(a); head = tail_model(ae); del ae
    model = conditioned_model(head, fixed); native = branch.BranchTransportAdapter(head)
    control = branch.BranchTransportAdapter(head); previous = branch.BranchTransportAdapter(head)
    control.delta.load_state_dict(torch_read(a.trial/'B1_original_seed20260920/head.pt')['delta_state'])
    previous.delta.load_state_dict(torch_read(a.previous_trial/'B1_original_seed20260920/head.pt')['delta_state'])
    records = generated.cache_records(a); route = []; disp_rows = []; gen_rows = []; maximum = 0.; export_max = 0.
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
    dump(a.trial/'CONDITIONED_SMOKE.json', dict(status='PASS_ZERO_CONDITIONED_COORDINATES', native_fold_maxabs=export_max,
        optimized_parameters=sum(p.numel() for p in model.delta.parameters()), fixed_buffer_elements=sum(b.numel() for b in model.delta.buffers()),
        implementation_hashes=implementation_hashes(), **identity))


def train(a):
    shared.setup(); fixed = transforms(a.trial); spec = protocol(a.trial)
    if a.arm != 'B3_boundary' or a.seed not in spec['training_seeds']: raise RuntimeError('Unregistered training')
    for name in ['DISPLACEMENT_SMOKE.json', 'TRANSPORT_CONTROL_PARITY.json', 'GENERATED_GRADIENT_SMOKE.json', 'ROUTING_SMOKE.json', 'CONDITIONED_SMOKE.json']:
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
        if step == 1 or step % 32 == 0: print(f'CONDITIONED INNER TRANSPORT {step}/192 elapsed={time.time()-started:.1f}s', flush=True)
    if any(not torch.equal(value, frozen[key]) for key, value in model.base.state_dict().items()): raise RuntimeError('Frozen base changed')
    if any(not torch.equal(value, buffers[key]) for key, value in model.delta.named_buffers()): raise RuntimeError('Fixed input coordinates changed')
    native = branch.BranchTransportAdapter(model.base).eval(); native.delta.load_state_dict(native_state(model)); maximum = 0.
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
    dump(run/'TRAIN_COMPLETE.json', {'status': 'TRAIN_COMPLETE_NOT_QUALITY_PASS', 'updates': len(order), 'head_parameters': branch.PARAMETERS,
        'frozen_base_head_unchanged': True, 'fixed_input_transforms_unchanged': True, 'all_zero_initialization': True,
        'head_sha256': sha(run/'head.pt'), 'training_coordinates_sha256': sha(run/'TRAINING_COORDINATES_PRIVATE.pt'),
        'input_transforms_sha256': spec['input_transforms_sha256'], 'native_fold_maxabs': maximum, 'native_fold_fit_sources': 4,
        'native_fold_purposes_and_variants': ['paired', 'generated0', 'generated1'],
        'runtime_seconds': time.time()-started, 'peak_gpu_gb': torch.cuda.max_memory_allocated()/1024**3,
        'generated_variants_seen': [0, 1], 'generated_implementation_sha256': sha(Path(generated.__file__)),
        'generated_cache_manifest_sha256': sha(a.trial/'GENERATED_CACHE_COMPLETE.json'),
        'transport_implementation_sha256': sha(Path(branch.transport.__file__)),
        'supervised_transport_implementation_sha256': sha(Path(branch.supervised.__file__)),
        'branch_implementation_hashes': branch.implementation_hashes(), 'conditioned_implementation_hashes': implementation_hashes(),
        'routing': 'Explicit paired/generated in forward and supervision; native folded state for all quality evaluation'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--previous-trial', type=Path); p.add_argument('--conditioning', type=Path)
    p.add_argument('--arm', default='B3_boundary'); p.add_argument('--seed', type=int, default=20260920)
    p.add_argument('--split', choices=['tune', 'audit'], default='tune'); a = p.parse_args()
    if a.mode in ['prepare', 'smoke', 'train']: globals()[a.mode](a)
    elif a.mode == 'evaluate':
        install(a.trial)
        from evaluate_branch_transport import evaluate
        evaluate(a)
    else: install(a.trial); shared.select(a)
