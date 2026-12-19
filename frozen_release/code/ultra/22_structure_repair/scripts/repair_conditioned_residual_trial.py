"""Trial17: input-conditioned isolated paired residual, unchanged native inference.

The additional paired objective and split clipping change the training rule.
Inference, source order,192 updates and every quality threshold stay unchanged.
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
import repair_branch_transport_trial as branch
import repair_conditioned_transport_trial as conditioned
import repair_generated_trial as generated
import repair_gated_trial as shared
import repair_paired_intensity_trial as native_arch
import paired_intensity_isolation as isolation
import repair_isolated_intensity_trial as parent
import conditioned_paired_residual as residual_arch
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha, AE_HASH

PARAMETERS = 4056
transport = branch.transport
PURPOSES = branch.PURPOSES
PairedIntensityAdapter = isolation.IsolatedPairedAdapter
def conditioned_model(head, fixed):
    return residual_arch.conditioned_model(head, {k:fixed[k] for k in PURPOSES}, fixed['paired_residual'])

native_state = residual_arch.native_state


def implementation_hashes():
    names=['repair_conditioned_residual_trial.py','evaluate_conditioned_residual.py',
           'check_conditioned_residual_safety.py','verify_conditioned_residual_trial.py',
           'conditioned_paired_residual.py','verify_conditioned_residual_shadow.py']
    result={name:sha(Path(__file__).with_name(name)) for name in names}
    result['run_conditioned_residual_screen.sh']=sha(Path(__file__).parent.parent/'run_conditioned_residual_screen.sh')
    return result


def install(trial):
    parent.install(trial);spec=protocol(trial)
    if spec['residual_implementation_hashes']!=implementation_hashes():raise RuntimeError('Residual implementation changed')
    if sha(trial/'RESIDUAL_TRANSFORM_PRIVATE.pt')!=spec['residual_transform_sha256']:raise RuntimeError('Residual matrix changed')


def transforms(trial):
    install(trial);fixed=conditioned.transforms(trial)
    payload=torch_read(trial/'RESIDUAL_TRANSFORM_PRIVATE.pt')
    if payload['protocol_sha256']!=protocol(trial)['residual_conditioning_protocol_sha256']:raise RuntimeError('Residual coordinate provenance differs')
    fixed['paired_residual']=torch.as_tensor(payload['transform'],dtype=torch.float64)
    return fixed


def prepare(a):
    private_path(a.trial);parent.install(a.failed_trial);conditioned.install(a.previous_trial)
    old=protocol(a.failed_trial);reference=protocol(a.previous_trial)
    selection=json.loads((a.failed_trial/'SELECTION.json').read_text())
    verification=json.loads((a.failed_trial/'VERIFICATION.json').read_text())
    safety=json.loads((a.failed_trial/'SUPPLEMENTAL_SAFETY.json').read_text())
    reg=json.loads((a.diagnostic/'PROTOCOL.json').read_text());result=json.loads((a.diagnostic/'RESULT.json').read_text())
    shadow_reg=json.loads((a.routing_smoke/'PROTOCOL.json').read_text());shadow=json.loads((a.routing_smoke/'RESULT.json').read_text())
    if (selection['selected'] is not None or not verification['records_verified'] or verification['engineering_screen_pass']
        or [k for k,v in selection['results']['B3_boundary']['checks'].items() if not v]!=['beats_equal_budget_control']
        or not selection['expanded_checks']['pass'] or not all(safety['checks'].values())
        or old['splits']!=reference['splits'] or old['input_transforms_sha256']!=reference['input_transforms_sha256']):
        raise RuntimeError('Completed failed16 and fixed13 core reference required')
    if (result['status']!='FIT_ONLY_PAIRED_RESIDUAL_CONDITIONING_DIAGNOSIS'
        or result['protocol_sha256']!=sha(a.diagnostic/'PROTOCOL.json')
        or reg['hashes']['trial_protocol']!=sha(a.failed_trial/'PROTOCOL.json')
        or reg['hashes']['checkpoint']!=sha(a.failed_trial/'B3_boundary_seed20260920/head.pt')
        or reg['fit_solve']!=old['splits']['fit'][::2] or reg['fit_check']!=old['splits']['fit'][1::2]
        or result['n_fit_solve']!=16 or result['n_fit_check']!=16 or result['optimizer_updates']!=0
        or result['coefficient_fits']!=0 or result['direction_steps']!=0
        or result['objective_reproduction_maxabs']!=0 or not result['fixed_model_exact']
        or result['negative_counts']['conditioned_total_derivative']!=16
        or result['conditioned_more_negative_counts']['total']!=16
        or result['conditioned_more_negative_counts']['boundary']!=16):
        raise RuntimeError('Completed fixed input direction evidence required')
    expected={'candidate':sha(Path(residual_arch.__file__)),
        'implementation':sha(Path(__file__).with_name('verify_conditioned_residual_shadow.py')),
        'reference_protocol':sha(a.previous_trial/'PROTOCOL.json'),
        'input_transforms':sha(a.previous_trial/'INPUT_TRANSFORMS_PRIVATE.pt'),
        'conditioning_protocol':sha(a.diagnostic/'PROTOCOL.json'),
        'conditioning_result':sha(a.diagnostic/'RESULT.json'),
        'conditioning_matrices':sha(a.diagnostic/'PRECONDITIONER_PRIVATE.pt')}
    if any(shadow_reg['hashes'][k]!=v for k,v in expected.items()):raise RuntimeError('Shadow provenance changed')
    if (shadow['status']!='PASS_CONDITIONED_RESIDUAL_SHARED_GRADIENT_SHADOW_NOT_QUALITY'
        or shadow['protocol_sha256']!=sha(a.routing_smoke/'PROTOCOL.json')
        or shadow_reg['sources']!=old['splits']['fit'][:4] or shadow['optimizer_updates_per_model']!=8
        or shadow['total_optimizer_step_calls']!=16 or shadow['saved_candidate_weights']
        or shadow['independent_historical_replay_proven'] or shadow['protection_and_cap']!='PASS'
        or not all(shadow[k] for k in ['own_core_gradient_unchanged_exact','shared_gradient_clip_optimizer_weights_outputs_exact',
            'private_gradients_nonzero','frozen_base_and_buffers_exact','native_fold_exact_after_each_update','source_records_unchanged'])):
        raise RuntimeError('Completed real input coordinate shadow required')
    a.trial.mkdir(exist_ok=False)
    shutil.copyfile(a.failed_trial/'INPUT_TRANSFORMS_PRIVATE.pt',a.trial/'INPUT_TRANSFORMS_PRIVATE.pt')
    payload=torch_read(a.diagnostic/'PRECONDITIONER_PRIVATE.pt')
    if payload['protocol_sha256']!=sha(a.diagnostic/'PROTOCOL.json'):raise RuntimeError('Matrix source provenance changed')
    torch.save({'transform':payload['transform'],'protocol_sha256':payload['protocol_sha256']},a.trial/'RESIDUAL_TRANSFORM_PRIVATE.pt')
    for name in ['PROTOCOL.json','RESULT.json']:
        shutil.copyfile(a.routing_smoke/name,a.trial/('ISOLATION_SHADOW_'+name))
    spec=copy.deepcopy(old)
    spec.update(status='REGISTERED_BEFORE_CONDITIONED_PAIRED_RESIDUAL_TRAINING',
        residual_implementation_hashes=implementation_hashes(),residual_transform_sha256=sha(a.trial/'RESIDUAL_TRANSFORM_PRIVATE.pt'),
        residual_conditioning_protocol_sha256=sha(a.diagnostic/'PROTOCOL.json'),
        residual_conditioning_result_sha256=sha(a.diagnostic/'RESULT.json'),
        residual_conditioning_matrices_sha256=sha(a.diagnostic/'PRECONDITIONER_PRIVATE.pt'),
        shadow_protocol_sha256=sha(a.routing_smoke/'PROTOCOL.json'),shadow_result_sha256=sha(a.routing_smoke/'RESULT.json'),
        previous_trial_protocol_sha256=sha(a.failed_trial/'PROTOCOL.json'),previous_trial_selection_sha256=sha(a.failed_trial/'SELECTION.json'),
        core_reference_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),core_reference_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        failed_trial_protocol_sha256=sha(a.failed_trial/'PROTOCOL.json'),failed_trial_selection_sha256=sha(a.failed_trial/'SELECTION.json'),
        initialization='All4056 trainable coefficients zero. Fixed13 transport matrices and new input-only paired residual matrix. No old trained or calibration coefficients.',
        module='Same native14/16 forward and4056parameters. Train paired residual beta=B theta with fixed676x676 input matrix; fold to native convolution for all quality evaluation.',
        optimizer_note='Same16 two backward passes and isolated objectives; core3380 and residual676 separately clipped at1. Residual AdamW/weight decay/clipping now in theta coordinates; combined norm <=sqrt2. Not merely feature rescaling, not historical13 replay.',
        budget_note='Same16 losses,4056trainable coefficients,192updates, source/variant order,lr1e-4,wd1e-4 and final checkpoint. New residual coordinates change effective step/decay geometry and add matrix compute. No additional epochs or diagnostic weights.',
        rationale='Fixed16 residual removal improved14/16fit boundaries; prior calibration endpoint improved15/16. Input-only conditioning supplied stronger normalized total/boundary descent in16/16fit-check. This motivates a new zero-start fixed-budget trial, not a quality claim.',
        arm_meaning={'B1_original':'Exact original repair07 control with zero transport/paired residual, no new updates.',
                     'B3_boundary':'All4056zero; original16 isolated training objectives and block clipping; input-only residual coordinates added.'})
    spec['residual_coordinates']='Original16fit-solve,2048 sampled inner voxels/source, existing25channel3cubed+intercept,gate^2 moments,RMS scaling,ridge0.001,unpenalized intercept. No MRI target,gradient,calibration coefficient or evaluation contour in B.'
    dump(a.trial/'PROTOCOL.json',spec)
    for name in ['CACHE_COMPLETE.json','GENERATED_CACHE_COMPLETE.json']:
        rec=json.loads((a.failed_trial/name).read_text())
        if rec['protocol_sha256']!=sha(a.failed_trial/'PROTOCOL.json'):raise RuntimeError('Cache source mismatch')
        rec['protocol_sha256']=sha(a.trial/'PROTOCOL.json');dump(a.trial/name,rec)
    source=a.failed_trial/'B1_original_seed20260920';dest=a.trial/source.name;dest.mkdir()
    ck=torch_read(source/'head.pt');done=json.loads((source/'TRAIN_COMPLETE.json').read_text())
    if ck['protocol_sha256']!=sha(a.failed_trial/'PROTOCOL.json') or sha(source/'head.pt')!=done['head_sha256']:raise RuntimeError('Control provenance changed')
    ck.update(protocol_sha256=sha(a.trial/'PROTOCOL.json'),reused_from_head_sha256=sha(source/'head.pt'))
    torch.save(ck,dest/'head.pt');shutil.copyfile(source/'TRAIN_LOG.csv',dest/'TRAIN_LOG.csv')
    done.update(head_sha256=sha(dest/'head.pt'),new_optimizer_updates=0,reused_control=True)
    dump(dest/'TRAIN_COMPLETE.json',done)


def smoke(a):
    install(a.trial)
    native_arch.smoke(a)
    spec = protocol(a.trial); ae = shared.base_model(a)
    model = conditioned_model(tail_model(ae), transforms(a.trial)); del ae
    core, residual = model.parameter_blocks(); rows = []
    for source in spec['splits']['fit'][:4]:
        item = shared.cache_item(spec, source, 'fit'); gate = transport.transport_gate(item)
        feature = item['features'][None].cuda()
        batch = {k: item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        predicted = model.paired_training_prediction(feature, gate)
        with torch.no_grad():
            if not torch.equal(predicted, model(feature, gate, purpose='paired')):
                raise RuntimeError('Dedicated training prediction differs from inference')
        loss, _ = full_loss(predicted, batch, 'B1_original')
        loss = loss+roi_mean(abs(predicted-batch['target']), batch['boundary'])
        gradients = torch.autograd.grad(loss, core+residual, allow_unused=True)
        if any(g is not None for g in gradients[:len(core)]): raise RuntimeError('Private gradient reached core')
        if any(g is None or not torch.isfinite(g).all() or g.abs().sum() == 0 for g in gradients[len(core):]):
            raise RuntimeError('Private gradient missing')
        rows.append({'actual_inference_forward_exact':True, 'core_disconnected':True, 'residual_active':True})
    dump(a.trial/'ISOLATION_SMOKE.json', {'status':'PASS_ISOLATED_ACTUAL_PAIRED_OBJECTIVE',
        'fit_sources':4, 'optimizer_updates':0, 'checks':rows,
        'protocol_sha256':sha(a.trial/'PROTOCOL.json'), 'implementation_hashes':implementation_hashes()})


def train(a):
    shared.setup(); fixed = transforms(a.trial); spec = protocol(a.trial)
    if a.arm != 'B3_boundary' or a.seed not in spec['training_seeds']: raise RuntimeError('Unregistered training')
    for name in ['DISPLACEMENT_SMOKE.json', 'TRANSPORT_CONTROL_PARITY.json', 'GENERATED_GRADIENT_SMOKE.json', 'ROUTING_SMOKE.json', 'PAIRED_INTENSITY_SMOKE.json', 'ISOLATION_SMOKE.json']:
        if json.loads((a.trial/name).read_text())['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Smoke changed')
    run = a.trial/f'{a.arm}_seed{a.seed}'; run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ae = shared.base_model(a); model = conditioned_model(tail_model(ae), fixed); del ae
    frozen = {key: value.detach().clone() for key, value in model.base.state_dict().items()}
    buffers = {key: value.detach().clone() for key, value in model.delta.named_buffers()}
    optimizer = torch.optim.AdamW(model.delta.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'])
    if any(torch.count_nonzero(p) for p in model.delta.parameters()): raise RuntimeError('Nonzero initialization')
    core, residual = model.parameter_blocks()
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
        pred = model.core_forward(f, gate, purpose='paired'); paired, parts = full_loss(pred, batch, 'B1_original')
        paired = paired+roi_mean(abs(pred-batch['target']), batch['boundary'])
        output = model(gf, gate, purpose='generated')
        background, structure = generated.generated_losses(output, batch['target'], item['outer_band'][None, None].cuda().float(), batch['boundary'], gate)
        paired_disp = branch.displacement_loss(model, f, gate, batch['target'], batch['boundary'], purpose='paired')
        gen_disp = branch.displacement_loss(model, gf, gate, batch['target'], batch['boundary'], purpose='generated')
        loss = paired+background+structure+paired_disp+gen_disp
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in core): raise RuntimeError('Invalid core gradient')
        if any(p.grad is not None for p in residual): raise RuntimeError('Core objective reached residual')
        before = [p.grad.clone() for p in core]
        private_pred = model.paired_training_prediction(f, gate)
        private_loss, _ = full_loss(private_pred, batch, 'B1_original')
        private_loss = private_loss+roi_mean(abs(private_pred-batch['target']), batch['boundary'])
        if not torch.isfinite(private_loss): raise RuntimeError('Nonfinite dedicated loss')
        private_loss.backward()
        if any(not torch.equal(p.grad, old_grad) for p,old_grad in zip(core,before)):
            raise RuntimeError('Dedicated paired objective changed own core gradient')
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in residual): raise RuntimeError('Invalid residual gradient')
        grad, extra_grad = isolation.clip_isolated_gradients(model)
        post = [float(torch.sqrt(sum(p.grad.square().sum() for p in block))) for block in [core,residual]]
        if not np.isfinite([float(grad),float(extra_grad)]+post).all() or min(float(grad),float(extra_grad)) <= 0:
            raise RuntimeError('Invalid block gradient norm')
        if max(post) > 1+1e-6 or sum(x*x for x in post)**.5 > 2**.5+1e-6: raise RuntimeError('Block clipping failed')
        optimizer.step()
        parts.update(total=float(loss.detach()+private_loss.detach()), core_total=float(loss.detach()), residual_total=float(private_loss.detach()),
                     generated_background=float(background.detach()), generated_structure=float(structure.detach()),
                     paired_displacement=float(paired_disp.detach()), generated_displacement=float(gen_disp.detach()),
                     residual_grad_norm=float(extra_grad), core_postclip_norm=post[0], residual_postclip_norm=post[1],
                     core_gradient_exclusion_maxabs=0.0)
        logs.append(dict(step=step, source=source, variant=variant, grad_norm=float(grad), **parts))
        if step == 1 or step % 32 == 0: print(f'CONDITIONED PAIRED RESIDUAL {step}/192 elapsed={time.time()-started:.1f}s', flush=True)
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
        'paired_intensity_implementation_hashes': native_arch.implementation_hashes(),
        'isolation_implementation_hashes': parent.implementation_hashes(),
        'residual_implementation_hashes': implementation_hashes(),
        'residual_transform_sha256': spec['residual_transform_sha256'],
        'own_core_gradient_exclusion_exact_all_steps': True, 'separate_block_clipping_verified': True,
        'additional_paired_objective': True, 'historical13_bitwise_replay_claimed': False,
        'core_parameters': 3380, 'residual_parameters': 676,
        'routing': 'Explicit paired/generated in forward and supervision; native folded state for all quality evaluation'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--previous-trial', type=Path); p.add_argument('--diagnostic', type=Path)
    p.add_argument('--failed-trial', type=Path); p.add_argument('--routing-smoke', type=Path)
    p.add_argument('--arm', default='B3_boundary'); p.add_argument('--seed', type=int, default=20260920)
    p.add_argument('--split', choices=['tune', 'audit'], default='tune'); a = p.parse_args()
    if a.mode in ['prepare', 'smoke', 'train']: globals()[a.mode](a)
    elif a.mode == 'evaluate':
        install(a.trial)
        from evaluate_conditioned_residual import evaluate
        evaluate(a)
    else: install(a.trial); shared.select(a)
