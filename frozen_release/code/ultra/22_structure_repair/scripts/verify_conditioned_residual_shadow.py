"""Real-input gradient-isolation and shared-gradient optimizer-shadow check."""
import argparse,json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import torch
import repair_conditioned_transport_trial as reference_arch
import conditioned_paired_residual as candidate_arch
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol,private_path,tail_model,full_loss,roi_mean,torch_read
from server_diagnosis import dump,sha


def dependencies(a):
    paths={'implementation':Path(__file__),'candidate':Path(candidate_arch.__file__),
        'reference':Path(reference_arch.__file__),'reference_protocol':a.trial/'PROTOCOL.json',
        'input_transforms':a.trial/'INPUT_TRANSFORMS_PRIVATE.pt',
        'conditioning_protocol':a.diagnostic/'PROTOCOL.json','conditioning_result':a.diagnostic/'RESULT.json',
        'conditioning_matrices':a.diagnostic/'PRECONDITIONER_PRIVATE.pt'}
    for name in ['paired_intensity_isolation.py','repair_paired_intensity_trial.py','repair_branch_transport_trial.py','repair_decoder_trial.py','repair_generated_trial.py']:
        paths[name]=Path(__file__).with_name(name)
    return {k:sha(v) for k,v in paths.items()}


def register(a):
    private_path(a.out);reference_arch.install(a.trial);spec=protocol(a.trial)
    reg=json.loads((a.diagnostic/'PROTOCOL.json').read_text());result=json.loads((a.diagnostic/'RESULT.json').read_text())
    if (result['status']!='FIT_ONLY_PAIRED_RESIDUAL_CONDITIONING_DIAGNOSIS'
        or result['protocol_sha256']!=sha(a.diagnostic/'PROTOCOL.json')
        or reg['fit_solve']!=spec['splits']['fit'][::2] or reg['fit_check']!=spec['splits']['fit'][1::2]
        or result['n_fit_solve']!=16 or result['n_fit_check']!=16
        or result['optimizer_updates']!=0 or result['coefficient_fits']!=0 or result['direction_steps']!=0
        or result['conditioned_more_negative_counts']['total']!=16
        or result['negative_counts']['conditioned_total_derivative']!=16):
        raise RuntimeError('Completed conditioning evidence required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json',dict(status='REGISTERED_BEFORE_CONDITIONED_RESIDUAL_SHADOW',
        hashes=dependencies(a),sources=spec['splits']['fit'][:4],variants=[0,1],seed=20260920,
        updates_per_model=8,total_optimizer_step_calls=16,
        initialization='All4056zero, fixed13 transport and new input-only residual coordinates. No prior learned weights.',
        objective='Same16 isolated paired/core losses and separate block clipping. Residual AdamW and clipping now act in transformed coordinates; changed update geometry and compute.',
        limits='Eight updates/model on4fit, transient weights not saved. Shared computed core gradients prove isolation/optimizer behavior, not independent historical13 replay or quality. No tune/audit.'))


def joint(model,f,gf,gate,batch,item,*,isolated):
    forward=model.core_forward if isolated else model
    pred=forward(f,gate,purpose='paired');loss,_=full_loss(pred,batch,'B1_original')
    paired=loss+roi_mean(abs(pred-batch['target']),batch['boundary'])
    output=forward(gf,gate,purpose='generated')
    bg,structure=generated.generated_losses(output,batch['target'],item['outer_band'][None,None].cuda().float(),batch['boundary'],gate)
    pd=reference_arch.branch.displacement_loss(model,f,gate,batch['target'],batch['boundary'],purpose='paired')
    gd=reference_arch.branch.displacement_loss(model,gf,gate,batch['target'],batch['boundary'],purpose='generated')
    return paired+bg+structure+pd+gd


def run(a):
    shared.setup();reference_arch.install(a.trial);spec=protocol(a.trial);reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes']!=dependencies(a) or (a.out/'RESULT.json').exists():raise RuntimeError('Registration changed/result exists')
    if reg['sources']!=spec['splits']['fit'][:4]:raise RuntimeError('Source scope changed')
    torch.manual_seed(reg['seed'])
    fixed=reference_arch.transforms(a.trial);ae=shared.base_model(a);head=tail_model(ae);del ae
    payload=torch_read(a.diagnostic/'PRECONDITIONER_PRIVATE.pt')
    if payload['protocol_sha256']!=sha(a.diagnostic/'PROTOCOL.json'):raise RuntimeError('Matrix provenance changed')
    reference=reference_arch.conditioned_model(head,fixed);candidate=candidate_arch.conditioned_model(head,fixed,payload['transform']);del head
    if any(torch.count_nonzero(p) for p in candidate.delta.parameters()):raise RuntimeError('Nonzero start')
    base={k:v.clone() for k,v in candidate.base.state_dict().items()}
    buffers={k:v.clone() for k,v in candidate.delta.named_buffers()}
    optimizers=[torch.optim.AdamW(m.delta.parameters(),lr=spec['learning_rate'],weight_decay=spec['weight_decay']) for m in [reference,candidate]]
    records=generated.cache_records(a);rows=[]
    for source in reg['sources']:
        item=shared.cache_item(spec,source,'fit');gate=reference_arch.branch.transport.transport_gate(item)
        gen=generated.generated_item(a,spec,source,records)
        batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        f=item['features'][None].cuda()
        for variant in reg['variants']:
            gf=gen['features'][variant:variant+1].cuda()
            for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
            losses=[joint(reference,f,gf,gate,batch,item,isolated=False),joint(candidate,f,gf,gate,batch,item,isolated=True)]
            if not torch.equal(*losses):raise RuntimeError('Core joint loss differs')
            for loss in losses:loss.backward()
            core,extra=candidate.parameter_blocks()
            before=[p.grad.clone() for p in core]
            predicted=candidate.paired_training_prediction(f,gate)
            with torch.no_grad():
                if not torch.equal(predicted,candidate(f,gate,purpose='paired')):raise RuntimeError('Training forward differs')
            extra_loss,_=full_loss(predicted,batch,'B1_original')
            extra_loss=extra_loss+roi_mean(abs(predicted-batch['target']),batch['boundary']);extra_loss.backward()
            duplicate_max=0.
            for p,q,old in zip(reference.delta.parameters(),core,before):
                duplicate_max=max(duplicate_max,float(abs(p.grad-old).max()))
                if not torch.equal(q.grad,old):raise RuntimeError('Private loss changed own core gradient')
                p.grad=old.clone()  # Shared-gradient shadow; do not claim independent replay.
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in candidate.delta.parameters()):raise RuntimeError('Invalid gradient')
            rn=torch.nn.utils.clip_grad_norm_(reference.delta.parameters(),1.)
            cn,en=candidate_arch.clip_isolated_gradients(candidate)
            if not torch.equal(rn,cn) or en<=0:raise RuntimeError('Clipping differs or private head disconnected')
            for optimizer in optimizers:optimizer.step()
            for name,value in reference.delta.state_dict().items():
                if not torch.equal(value,candidate.delta.state_dict()[name]):raise RuntimeError('Core trajectory differs: '+name)
            with torch.no_grad():
                if not torch.equal(reference(gf,gate,purpose='generated'),candidate(gf,gate,purpose='generated')):raise RuntimeError('Generated output differs')
                output=candidate(f,gate,purpose='paired');plain=torch.tanh(candidate.base(f))
                if not torch.equal(output[gate==0],plain[gate==0]) or float((abs(output-plain)-.15*abs(gate)).max())>1e-6:raise RuntimeError('Protection/cap failed')
                native=candidate_arch.NativeAdapter(candidate.base)
                native.delta.load_state_dict(candidate_arch.native_state(candidate))
                for purpose,feature in [('paired',f),('generated',gf)]:
                    if not torch.equal(candidate(feature,gate,purpose=purpose),native(feature,gate,purpose=purpose)):raise RuntimeError('Native fold differs')
                del native
            rows.append(dict(step=len(rows)+1,variant=variant,core_grad_norm=float(rn),residual_grad_norm=float(en),independent_backward_maxabs=duplicate_max,own_core_gradient_exact=True,shadow_core_exact=True,shadow_generated_exact=True))
            print(f'ISOLATED PAIRED ROUTING {len(rows)}/8',flush=True)
    if not any(torch.count_nonzero(p) for p in extra):raise RuntimeError('Residual did not learn')
    if any(not torch.equal(v,base[k]) for k,v in candidate.base.state_dict().items()):raise RuntimeError('Base changed')
    if any(not torch.equal(v,buffers[k]) for k,v in candidate.delta.named_buffers()):raise RuntimeError('Fixed buffers changed')
    if reg['hashes']!=dependencies(a):raise RuntimeError('Source evidence changed')
    dump(a.out/'RESULT.json',dict(status='PASS_CONDITIONED_RESIDUAL_SHARED_GRADIENT_SHADOW_NOT_QUALITY',fit_sources=4,
        optimizer_updates_per_model=len(rows),total_optimizer_step_calls=2*len(rows),candidate_parameters=4056,
        core_parameters=3380,residual_parameters=676,own_core_gradient_unchanged_exact=True,shared_gradient_clip_optimizer_weights_outputs_exact=True,independent_historical_replay_proven=False,
        private_gradients_nonzero=True,frozen_base_and_buffers_exact=True,protection_and_cap='PASS',
        native_fold_exact_after_each_update=True,
        source_records_unchanged=True,saved_candidate_weights=False,steps=rows,protocol_sha256=sha(a.out/'PROTOCOL.json'),
        limits=reg['limits']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','diagnostic','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
