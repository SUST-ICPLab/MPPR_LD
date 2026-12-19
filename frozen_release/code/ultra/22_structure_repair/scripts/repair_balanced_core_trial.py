"""Trial18: outer input coordinates and norm-balanced difference preservation.

Native4056 inference unchanged. Zero-start192 AdamW updates; both original
training seeds and all frozen quality gates required. No diagnostic weights.
"""
import argparse,copy,functools,json,shutil,time
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
import repair_conditioned_residual_trial as previous
import conditioned_outer_core as architecture
from diagnose_outer_diversity_conditioning import diversity_loss
from repair_decoder_trial import protocol,private_path,torch_read,tail_model,full_loss,roi_mean
from server_diagnosis import dump,sha,AE_HASH

shared=previous.shared;generated=previous.generated;branch=previous.branch
PairedIntensityAdapter=previous.PairedIntensityAdapter
PARAMETERS=4056


def implementation_hashes():
    result={n:sha(Path(__file__).with_name(n)) for n in ['repair_balanced_core_trial.py',
        'conditioned_outer_core.py','verify_balanced_core_trial.py','diagnose_outer_diversity_conditioning.py']}
    result['run_balanced_core_screen.sh']=sha(Path(__file__).parent.parent/'run_balanced_core_screen.sh')
    return result


def install(trial):
    previous.install(trial);spec=protocol(trial)
    if spec['balanced_core_implementation_hashes']!=implementation_hashes():raise RuntimeError('Balanced implementation changed')
    if sha(trial/'OUTER_TRANSFORM_PRIVATE.pt')!=spec['outer_transform_sha256']:raise RuntimeError('Outer matrix changed')


def transforms(trial):
    install(trial);fixed=previous.transforms(trial)
    payload=torch_read(trial/'OUTER_TRANSFORM_PRIVATE.pt')
    if payload['source_directions_sha256']!=protocol(trial)['outer_direction_payload_sha256']:raise RuntimeError('Matrix provenance differs')
    fixed['outer']=torch.as_tensor(payload['transform'],dtype=torch.float64)
    return fixed


def model_from(head,fixed):
    return architecture.conditioned_model(head,{k:fixed[k] for k in branch.PURPOSES},fixed['paired_residual'],fixed['outer'])


def prepare(a):
    private_path(a.trial);previous.install(a.previous_trial);old=protocol(a.previous_trial)
    selection=json.loads((a.previous_trial/'SELECTION_SEED20260921.json').read_text())
    if (selection['pass_primary'] or selection['audit_access']
            or selection['protocol_sha256']!=sha(a.previous_trial/'PROTOCOL.json')):
        raise RuntimeError('Previous two-seed failure required')
    result=json.loads((a.diagnostic/'RESULT.json').read_text());audit=json.loads(a.independent.read_text())
    if (audit['status']!='PASS_INDEPENDENT_COMMON_DIRECTION_RECOMPUTATION'
            or audit['result_sha256']!=sha(a.diagnostic/'RESULT.json')
            or result['optimizer_updates']!=0 or result['direction_steps']!=0 or result['image_reads']!=0):
        raise RuntimeError('Independently checked fixed common-descent evidence required')
    reg=json.loads((a.diagnostic/'PROTOCOL.json').read_text())
    if reg['fit_solve']!=old['splits']['fit'][::2] or reg['fit_check']!=old['splits']['fit'][1::2]:raise RuntimeError('Diagnostic scope differs')
    for seed in ['20260920','20260921']:
        evidence=result['seeds'][seed]
        if (any(evidence['check_mean'][k]>=0 for k in ['core_total','actual_paired_boundary','generated_background','difference_discrepancy'])
                or evidence['check_positive_count']['whole_diversity_ratio']!=16):
            raise RuntimeError('Required two-seed mechanism evidence absent')
    outer=torch_read(a.outer_diagnostic/'DIRECTIONS_PRIVATE.pt')
    if (reg['hashes']['DIRECTIONS_PRIVATE.pt']!=sha(a.outer_diagnostic/'DIRECTIONS_PRIVATE.pt')
            or outer['protocol_sha256']!=sha(a.outer_diagnostic/'PROTOCOL.json')):raise RuntimeError('Outer input provenance differs')
    matrix=outer['proposed_coordinates'][1]
    if not np.array_equal(matrix,outer['proposed_coordinates'][2]):raise RuntimeError('Outer matrices differ')
    a.trial.mkdir(exist_ok=False)
    for name in ['INPUT_TRANSFORMS_PRIVATE.pt','RESIDUAL_TRANSFORM_PRIVATE.pt']:shutil.copyfile(a.previous_trial/name,a.trial/name)
    torch.save({'transform':matrix,'source_directions_sha256':sha(a.outer_diagnostic/'DIRECTIONS_PRIVATE.pt')},a.trial/'OUTER_TRANSFORM_PRIVATE.pt')
    spec=copy.deepcopy(old)
    spec.update(status='REGISTERED_BEFORE_BALANCED_CORE_TRAINING',balanced_core_implementation_hashes=implementation_hashes(),
        outer_transform_sha256=sha(a.trial/'OUTER_TRANSFORM_PRIVATE.pt'),outer_direction_payload_sha256=sha(a.outer_diagnostic/'DIRECTIONS_PRIVATE.pt'),
        balanced_diagnostic_protocol_sha256=sha(a.diagnostic/'PROTOCOL.json'),balanced_diagnostic_result_sha256=sha(a.diagnostic/'RESULT.json'),
        balanced_independent_sha256=sha(a.independent),previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        initialization='All4056coefficients zero. Fixed17 inner/residual matrices and new input-only outer matrix; no fitted17 or diagnostic coefficients.',
        module='Unchanged native14/17 forward4056. Additional outer intensity and outer transport training coordinates fold to same native inference.',
        arm_meaning={'B1_original':'Exact native17 matched repair07 B3 control for each seed; no new optimizer steps.',
            'B3_boundary':'All-zero192updates, outer input coordinates, per-step core/discrepancy gradient norm balancing, separately isolated paired residual.'},
        balanced_core_training={
            'core':'Original17 core objective with original single selected variant, source order and alternating0/1schedule.',
            'difference':'Editable-band mean absolute signed difference discrepancy between both generated variants and their frozen B0 outputs; never source MRI.',
            'combination':'In trainable coordinates, g=gc+||gc||*(gd/||gd||). If gd exactly zero use gc. Norms/combination in double then gradients cast toFP32. No tuned scalar coefficient; directions are algebraically common descent before AdamW when both active and nonopposed.',
            'optimizer_limit':'AdamW momentum/diagonal scaling and finite updates do not preserve this infinitesimal guarantee. Final two-seed quality gates remain necessary.',
            'residual':'Original17 actual paired objective with every core parameter detached; core/residual separately clipped at1, combined norm<=sqrt2.',
            'diagnostic_difference':'Prior direction used mean two generated core variants at frozen endpoints. Training retains original single-variant core schedule and uses both variants only for added difference preservation; per-step norms differ from averaged fit gradients.'},
        budget_note='Original6epochs/192updates, final checkpoint,lr1e-4,wd1e-4 and source/primary-variant order retained. Extra generated forward and separate core/discrepancy backpropagation plus outer matrices increase compute; not FLOP matched. Controls retain same192updates.',
        selection='Both seeds must pass all original/expanded/supplemental gates; first seed independently verified before second, then separately registered closed audit. No tune-based checkpoint/seed selection.')
    spec['loss']=copy.deepcopy(old['loss']);spec['loss']['difference_preservation']='Signed two-variant difference discrepancy, dynamically norm-balanced with original core gradient; no fixed scalar total objective.'
    dump(a.trial/'PROTOCOL.json',spec)
    for name in ['CACHE_COMPLETE.json','GENERATED_CACHE_COMPLETE.json']:
        record=json.loads((a.previous_trial/name).read_text())
        if record['protocol_sha256']!=sha(a.previous_trial/'PROTOCOL.json'):raise RuntimeError('Cache source changed')
        record['protocol_sha256']=sha(a.trial/'PROTOCOL.json');dump(a.trial/name,record)
    for seed in [20260920,20260921]:
        source=a.previous_trial/f'B1_original_seed{seed}';dest=a.trial/source.name;dest.mkdir()
        ck=torch_read(source/'head.pt');done=json.loads((source/'TRAIN_COMPLETE.json').read_text())
        if sha(source/'head.pt')!=done['head_sha256'] or ck['protocol_sha256']!=sha(a.previous_trial/'PROTOCOL.json'):raise RuntimeError('Control source changed')
        ck.update(protocol_sha256=sha(a.trial/'PROTOCOL.json'),reused_from_head_sha256=sha(source/'head.pt'))
        torch.save(ck,dest/'head.pt');shutil.copyfile(source/'TRAIN_LOG.csv',dest/'TRAIN_LOG.csv')
        done.update(head_sha256=sha(dest/'head.pt'),reused_control=True,new_optimizer_updates=0)
        dump(dest/'TRAIN_COMPLETE.json',done)


def combine_gradients(core_grad, difference_grad):
    if len(core_grad)!=len(difference_grad):raise ValueError('Different gradient scopes')
    gc=[g.double() for g in core_grad]
    gd=[torch.zeros_like(c) if d is None else d.double() for c,d in zip(gc,difference_grad)]
    nc=torch.sqrt(sum(g.square().sum() for g in gc));nd=torch.sqrt(sum(g.square().sum() for g in gd))
    if not torch.isfinite(nc+nd) or nc<=0:raise RuntimeError('Invalid objective gradients')
    weight=nc/nd if nd>0 else torch.zeros_like(nc)
    combined=[(c+weight*d).to(g.dtype) for c,d,g in zip(gc,gd,core_grad)]
    dotc=sum((c*g.double()).sum() for c,g in zip(gc,combined));dotd=sum((d*g.double()).sum() for d,g in zip(gd,combined))
    tolerance=1e-6*max(float(nc*nc),float(nc*nd),1e-12)
    if min(float(dotc),float(dotd)) < -tolerance:raise RuntimeError('Common gradient descent lost before AdamW')
    return combined,dict(core_objective_gradient_norm=float(nc),difference_gradient_norm=float(nd),
        difference_weight=float(weight),combined_dot_core=float(dotc),combined_dot_difference=float(dotd))


def train_step(model,optimizer,item,gate,gen,variant):
    core,residual=model.parameter_blocks();optimizer.zero_grad(set_to_none=True)
    batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
    f=item['features'][None].cuda();gf=gen['features'][variant:variant+1].cuda()
    pred=model.core_forward(f,gate,purpose='paired');paired,parts=full_loss(pred,batch,'B1_original')
    paired=paired+roi_mean(abs(pred-batch['target']),batch['boundary'])
    output=model(gf,gate,purpose='generated')
    background,structure=generated.generated_losses(output,batch['target'],item['outer_band'][None,None].cuda().float(),batch['boundary'],gate)
    pd=branch.displacement_loss(model,f,gate,batch['target'],batch['boundary'],purpose='paired')
    gd=branch.displacement_loss(model,gf,gate,batch['target'],batch['boundary'],purpose='generated')
    loss=paired+background+structure+pd+gd
    other=gen['features'][1-variant:2-variant].cuda();other_output=model(other,gate,purpose='generated')
    with torch.no_grad():base=torch.tanh(model.base(gf));other_base=torch.tanh(model.base(other))
    difference=diversity_loss(output,other_output,base,other_base,gate)
    if not torch.isfinite(loss+difference):raise RuntimeError('Nonfinite objective')
    core_grad=torch.autograd.grad(loss,core,retain_graph=True)
    difference_grad=torch.autograd.grad(difference,core,allow_unused=True)
    combined,balance=combine_gradients(core_grad,difference_grad)
    for p,g in zip(core,combined):p.grad=g
    before=[p.grad.clone() for p in core]
    private=model.paired_training_prediction(f,gate);private_loss,_=full_loss(private,batch,'B1_original')
    private_loss=private_loss+roi_mean(abs(private-batch['target']),batch['boundary']);private_loss.backward()
    if any(not torch.equal(p.grad,g) for p,g in zip(core,before)):raise RuntimeError('Residual changed core gradient')
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in core+residual):raise RuntimeError('Missing/nonfinite gradient')
    cn,rn=architecture.clip_isolated_gradients(model)
    post=[float(torch.sqrt(sum(p.grad.square().sum() for p in block))) for block in [core,residual]]
    if max(post)>1+1e-6 or np.linalg.norm(post)>np.sqrt(2)+1e-6:raise RuntimeError('Clipping failed')
    optimizer.step()
    parts.update(core_total=float(loss.detach()),difference_loss=float(difference.detach()),residual_total=float(private_loss.detach()),
        total=float(loss.detach())+balance['difference_weight']*float(difference.detach())+float(private_loss.detach()),
        generated_background=float(background.detach()),generated_structure=float(structure.detach()),paired_displacement=float(pd.detach()),
        generated_displacement=float(gd.detach()),grad_norm=float(cn),residual_grad_norm=float(rn),core_postclip_norm=post[0],residual_postclip_norm=post[1],
        core_gradient_exclusion_maxabs=0.,**balance)
    return parts


def assert_forward(model,feature,gate,purpose):
    with torch.no_grad():
        pred=model(feature,gate,purpose=purpose);base=torch.tanh(model.base(feature))
        native=PairedIntensityAdapter(model.base);native.delta.load_state_dict(architecture.native_state(model))
        if not torch.equal(pred,native(feature,gate,purpose=purpose)):raise RuntimeError('Native fold differs')
        if not torch.equal(pred[gate==0],base[gate==0]) or float((abs(pred-base)-.15*abs(gate)).max())>1e-6:raise RuntimeError('Protection/cap failed')


def smoke(a):
    shared.setup();fixed=transforms(a.trial);spec=protocol(a.trial)
    if (a.trial/'BALANCED_CORE_SMOKE.json').exists():raise RuntimeError('Existing smoke')
    ae=shared.base_model(a);head=tail_model(ae);del ae
    model=model_from(head,fixed);cache=generated.cache_records(a);disps=[];gens=[];pairs=[]
    old_control=PairedIntensityAdapter(head);control=PairedIntensityAdapter(head)
    old_control.delta.load_state_dict(torch_read(a.previous_trial/'B1_original_seed20260920/head.pt')['delta_state'])
    control.delta.load_state_dict(torch_read(a.trial/'B1_original_seed20260920/head.pt')['delta_state'])
    for source in spec['splits']['fit'][:4]:
        item=shared.cache_item(spec,source,'fit');gate=branch.transport.transport_gate(item);gen=generated.generated_item(a,spec,source,cache)
        target=item['target'][None].cuda();boundary=item['boundary'][None].cuda().float()
        for purpose,feature in [('paired',item['features']),('generated',gen['features'][0])]:
            f=feature[None].cuda();pred=model(f,gate,purpose=purpose)
            with torch.no_grad():
                if not torch.equal(pred,torch.tanh(model.base(f))):raise RuntimeError('Zero identity differs')
                if not torch.equal(control(f,gate,purpose=purpose),old_control(f,gate,purpose=purpose)):raise RuntimeError('Control parity failed')
            loss=branch.displacement_loss(model,f,gate,target,boundary,purpose=purpose)
            gg=torch.autograd.grad(loss,tuple(model.delta.parameters()),allow_unused=True)
            norm=float(torch.sqrt(sum(g.square().sum() for g in gg if g is not None)))
            if norm<=0 or not np.isfinite(norm):raise RuntimeError('Displacement gradient missing')
            disps.append({'gradient_norm':norm,'loss':float(loss.detach())})
            if purpose=='generated':
                ll=generated.generated_losses(pred,target,item['outer_band'][None,None].cuda().float(),boundary,gate);norms=[]
                for loss in ll:
                    gg=torch.autograd.grad(loss,tuple(model.delta.parameters()),allow_unused=True,retain_graph=True)
                    norms.append(float(torch.sqrt(sum(g.square().sum() for g in gg if g is not None))))
                if min(norms)<=0:raise RuntimeError('Generated gradients missing')
                gens.append(dict(background_gradient_norm=norms[0],coarse_structure_gradient_norm=norms[1]))
        pairs.append((item,gate,gen))
    identity={'protocol_sha256':sha(a.trial/'PROTOCOL.json')}
    dump(a.trial/'DISPLACEMENT_SMOKE.json',dict(status='PASS',fit_sources=4,optimizer_updates=0,values=disps,**identity))
    dump(a.trial/'TRANSPORT_CONTROL_PARITY.json',dict(status='PASS_CONTROL_PARITY',fit_sources=4,maxabs=0.,**identity))
    dump(a.trial/'GENERATED_GRADIENT_SMOKE.json',dict(status='PASS_GRADIENT_PLUMBING_NOT_EFFICACY',fit_sources_checked=4,optimizer_updates=0,metrics=gens,**identity))
    frozen={k:v.clone() for k,v in model.base.state_dict().items()};buffers={k:v.clone() for k,v in model.delta.named_buffers()}
    optimizer=torch.optim.AdamW(model.delta.parameters(),lr=spec['learning_rate'],weight_decay=spec['weight_decay']);rows=[]
    for item,gate,gen in pairs:
        for variant in [0,1]:
            record=train_step(model,optimizer,item,gate,gen,variant);rows.append(record)
            for purpose,feature in [('paired',item['features']),('generated',gen['features'][0]),('generated',gen['features'][1])]:
                assert_forward(model,feature[None].cuda(),gate,purpose)
            print(f'BALANCED CORE SMOKE {len(rows)}/8',flush=True)
    if any(not torch.equal(v,frozen[k]) for k,v in model.base.state_dict().items()):raise RuntimeError('Frozen model changed')
    if any(not torch.equal(v,buffers[k]) for k,v in model.delta.named_buffers()):raise RuntimeError('Fixed matrices changed')
    if not any(r['difference_gradient_norm']>0 for r in rows):raise RuntimeError('Difference constraint inactive')
    dump(a.trial/'BALANCED_CORE_SMOKE.json',dict(status='PASS_REAL_INPUT_BALANCED_CORE_NOT_QUALITY',fit_sources=4,
        optimizer_updates=8,saved_weights=False,parameters=PARAMETERS,frozen_base_and_buffers_exact=True,
        native_fold_exact_all_steps=True,own_core_gradient_exclusion_exact=True,protection_and_cap='PASS',steps=rows,
        implementation_hashes=implementation_hashes(),**identity))


def train(a):
    shared.setup();fixed=transforms(a.trial);spec=protocol(a.trial)
    if a.seed not in spec['training_seeds']:raise RuntimeError('Unregistered seed')
    smoke=json.loads((a.trial/'BALANCED_CORE_SMOKE.json').read_text())
    if smoke['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or smoke['status']!='PASS_REAL_INPUT_BALANCED_CORE_NOT_QUALITY':raise RuntimeError('Smoke missing')
    run=a.trial/f'B3_boundary_seed{a.seed}';run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    ae=shared.base_model(a);model=model_from(tail_model(ae),fixed);del ae
    if any(torch.count_nonzero(p) for p in model.delta.parameters()):raise RuntimeError('Nonzero initialization')
    frozen={k:v.clone() for k,v in model.base.state_dict().items()};buffers={k:v.clone() for k,v in model.delta.named_buffers()}
    optimizer=torch.optim.AdamW(model.delta.parameters(),lr=spec['learning_rate'],weight_decay=spec['weight_decay'])
    cache=generated.cache_records(a);order=[]
    for epoch in range(spec['epochs']):order.extend((s,epoch%2) for s in rng.permutation(spec['splits']['fit']).tolist())
    if len(order)!=192:raise RuntimeError('Budget changed')
    @functools.lru_cache(maxsize=4)
    def load(source):
        item=shared.cache_item(spec,source,'fit')
        return item,branch.transport.transport_gate(item),generated.generated_item(a,spec,source,cache)
    rows=[];started=time.time()
    for step,(source,variant) in enumerate(order,1):
        item,gate,gen=load(source);record=train_step(model,optimizer,item,gate,gen,variant)
        rows.append(dict(step=step,source=source,variant=variant,**record))
        if step==1 or step%32==0:print(f'BALANCED CORE {step}/192 elapsed={time.time()-started:.1f}s',flush=True)
    if any(not torch.equal(v,frozen[k]) for k,v in model.base.state_dict().items()):raise RuntimeError('Frozen base changed')
    if any(not torch.equal(v,buffers[k]) for k,v in model.delta.named_buffers()):raise RuntimeError('Fixed coordinates changed')
    for source in spec['splits']['fit'][:4]:
        item,gate,gen=load(source)
        for purpose,feature in [('paired',item['features']),('generated',gen['features'][0]),('generated',gen['features'][1])]:
            assert_forward(model,feature[None].cuda(),gate,purpose)
    state={k:v.cpu() for k,v in architecture.native_state(model).items()}
    torch.save({'status':'EXPERIMENTAL_NOT_PROMOTED','delta_state':state,'base_ae_sha256':AE_HASH,
        'arm':'B3_boundary','seed':a.seed,'protocol_sha256':sha(a.trial/'PROTOCOL.json')},run/'head.pt')
    torch.save({'delta_state':model.delta.cpu().state_dict(),'protocol_sha256':sha(a.trial/'PROTOCOL.json')},run/'TRAINING_COORDINATES_PRIVATE.pt')
    pd.DataFrame(rows).to_csv(run/'TRAIN_LOG.csv',index=False)
    dump(run/'TRAIN_COMPLETE.json',dict(status='TRAIN_COMPLETE_NOT_QUALITY_PASS',updates=192,head_parameters=PARAMETERS,
        frozen_base_head_unchanged=True,fixed_input_transforms_unchanged=True,all_zero_initialization=True,
        head_sha256=sha(run/'head.pt'),training_coordinates_sha256=sha(run/'TRAINING_COORDINATES_PRIVATE.pt'),
        native_fold_maxabs=0.,native_fold_fit_sources=4,native_fold_purposes_and_variants=['paired','generated0','generated1'],
        runtime_seconds=time.time()-started,peak_gpu_gb=torch.cuda.max_memory_allocated()/1024**3,
        generated_variants_seen=[0,1],generated_implementation_sha256=sha(Path(generated.__file__)),
        generated_cache_manifest_sha256=sha(a.trial/'GENERATED_CACHE_COMPLETE.json'),
        supervised_transport_implementation_sha256=spec['supervised_transport_implementation_sha256'],
        input_transforms_sha256=spec['input_transforms_sha256'],residual_transform_sha256=spec['residual_transform_sha256'],
        outer_transform_sha256=spec['outer_transform_sha256'],balanced_core_implementation_hashes=implementation_hashes(),
        own_core_gradient_exclusion_exact_all_steps=True,separate_block_clipping_verified=True,
        core_parameters=3380,residual_parameters=676,extra_generated_forward_per_update=True,
        extra_difference_backpropagation=True,optimizer_budget_matched=True,compute_matched=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','smoke','train'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['previous-trial','diagnostic','outer-diagnostic','independent']:p.add_argument('--'+name,type=Path)
    p.add_argument('--seed',type=int,default=20260920);a=p.parse_args();globals()[a.mode](a)
