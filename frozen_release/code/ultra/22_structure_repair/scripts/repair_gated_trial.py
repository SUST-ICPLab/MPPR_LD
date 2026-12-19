"""Conditional boundary adapter after failed global-head repair.

Requires explicit full-resolution source support and lesion masks at inference.
Targets are paired MRI intensities; support is only a spatial permission gate.
"""
import argparse
import copy
import functools
import json
from pathlib import Path
import sys
import time
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from server_diagnosis import AE_HASH,sha,dump,load_autoencoder,upsample_blocks,build_anatomical_support
from repair_decoder_trial import (setup,private_path,protocol,torch_read,tail_model,full_loss,
    roi_mean,scalar_metrics,gates)
from preview_repair_trial import panel
from independent_boundary_metrics import otsu_contour,evaluate_boundary
from server_diagnosis import downsample_blocks

ARMS=['B1_original','B3_boundary']


def make_gate(support,lesion):
    """Only condition arrays enter here; no reference MRI intensities."""
    support=np.asarray(support,dtype=bool);lesion=np.asarray(lesion,dtype=bool)
    if support.shape!=lesion.shape or support.ndim!=3 or not support.any():raise RuntimeError('Invalid condition geometry')
    labels,_=ndimage.label(support,structure=np.ones((3,3,3)))
    counts=np.bincount(labels.ravel());counts[0]=0
    envelope=ndimage.binary_fill_holes(labels==int(counts.argmax()))
    distance=np.where(envelope,ndimage.distance_transform_edt(envelope),ndimage.distance_transform_edt(~envelope))
    gate=np.clip((3.-distance)/2.,0.,1.).astype(np.float32)
    gate[ndimage.binary_dilation(lesion,iterations=4)]=0
    return gate


class BoundaryAdapter(torch.nn.Module):
    def __init__(self,base_head):
        super().__init__()
        self.base=copy.deepcopy(base_head).requires_grad_(False)
        self.delta=copy.deepcopy(base_head).requires_grad_(True)
        torch.nn.init.zeros_(self.delta.weight);torch.nn.init.zeros_(self.delta.bias)

    def forward(self,feature,gate):
        base=torch.tanh(self.base(feature))
        correction=.15*torch.tanh(self.delta(feature)/.15)
        changed=(base+gate*correction).clamp(-1,1)
        return torch.where(gate>0,changed,base)


def prepare(a):
    private_path(a.trial);a.trial.mkdir(exist_ok=False)
    old=protocol(a.parent_trial)
    if json.loads((a.parent_trial/'SELECTION.json').read_text())['selected'] is not None:raise RuntimeError('Branch rationale changed')
    spec=copy.deepcopy(old)
    spec.update(status='REGISTERED_AFTER_REPAIR01_FAILURE_BEFORE_GATED_TRAINING',
        parent_trial=str(a.parent_trial.resolve()),parent_protocol_sha256=sha(a.parent_trial/'PROTOCOL.json'),
        parent_selection_sha256=sha(a.parent_trial/'SELECTION.json'),
        module='Frozen AE plus zero-initialized 649-parameter Conv3d residual with condition-defined boundary gate',
        arms=ARMS,loss={'B1':'original decoder-dependent loss','B3':'B1 + 1.0 paired boundary L1'},
        inference_contract='Requires 128^3 source-support and lesion arrays on identical work grid. A source-assisted conditional adapter, not a drop-in unconditional decoder. No source MRI intensities enter inference.',
        gate='Largest support component filled holes; gate clip((3-distance)/2,0,1) on both sides; lesion dilation4 forced zero; correction capped at 0.15 in normalized MRI units.',
        scope='Same fit/tune/audit as repair01. Tune reused adaptively and remains exploratory; audit still unopened.',
        rationale='Global head under-improved boundary, failed generation transfer and worsened some lesions; impose spatial isolation before further optimization.',
        selection='Same fixed quality margins as repair01; compare spatially gated B3 against same-module original-loss B1, both with 192 updates.',
        implementation_sha256=sha(Path(__file__)))
    spec['expanded_acceptance']={
        'independent_boundary_operator':'Evaluation-only Gaussian sigma0.6 + Otsu256 [-1,1], largest 26-connected component filled holes. Independent of training loss/support operator, not expert anatomy.',
        'independent_boundary_implementation_sha256':sha(Path(__file__).with_name('independent_boundary_metrics.py')),
        'generated_asd_median_ratio_max':.95,'generated_hd95_median_ratio_max':1.,
        'generated_boundary_abs_error_ratio_max':.95,
        'tail':'Worst absolute metric and count exceeding B0 p90 must not increase for global/lesion/boundary/interior paired L1 and generated independent ASD, HD95, outer-band absolute error.',
        'projection_tolerance':1e-5,'latent_low_preservation_tolerance':1e-5,
        'limits':'These fixed engineering screens do not establish independently labelled anatomical validity. Overall success remains unproven without appropriate independent evidence.'}
    dump(a.trial/'PROTOCOL.json',spec)
    if not (a.parent_trial/'CACHE_COMPLETE.json').exists():raise RuntimeError('Missing parent cache')
    dump(a.trial/'CACHE_COMPLETE.json',{'status':'REUSE_VERIFIED_FROZEN_CACHE','protocol_sha256':sha(a.trial/'PROTOCOL.json'),
        'parent_cache_complete_sha256':sha(a.parent_trial/'CACHE_COMPLETE.json')})


def cache_item(spec,source,split):
    parent=Path(spec['parent_trial'])
    if sha(parent/'PROTOCOL.json')!=spec['parent_protocol_sha256']:raise RuntimeError('Parent protocol changed')
    item=torch_read(parent/'cache'/f'{source}.pt')
    if item['split']!=split:raise RuntimeError('Adaptation split violation')
    return item


def base_model(a):
    p=a.asset_root/'code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt'
    if sha(p)!=AE_HASH:raise RuntimeError('Frozen AE identity mismatch')
    return load_autoencoder(p,torch.device('cuda'))


def gate_tensor(item):
    gate=make_gate(item['raw_source_support'].numpy(),item['lesion'][0].numpy())
    if gate[item['lesion'][0].numpy().astype(bool)].any():raise RuntimeError('Lesion protection failed')
    if gate[item['interior'][0].numpy().astype(bool)].any():raise RuntimeError('Interior protection failed')
    if gate[item['far'][0].numpy().astype(bool)].any():raise RuntimeError('Far background protection failed')
    return torch.from_numpy(gate)[None,None].cuda()


def train(a):
    setup();spec=protocol(a.trial)
    if a.arm not in ARMS or a.seed not in spec['training_seeds']:raise RuntimeError('Unregistered run')
    run=a.trial/f'{a.arm}_seed{a.seed}';run.mkdir(exist_ok=False)
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    ae=base_model(a);model=BoundaryAdapter(tail_model(ae));del ae
    original={k:v.detach().clone() for k,v in model.base.state_dict().items()}
    optimizer=torch.optim.AdamW(model.delta.parameters(),lr=spec['learning_rate'],weight_decay=spec['weight_decay'])
    order=[]
    for _ in range(spec['epochs']):order.extend(rng.permutation(spec['splits']['fit']).tolist())
    if len(order)!=spec['updates']:raise RuntimeError('Budget violation')
    @functools.lru_cache(maxsize=4)
    def load(source):
        item=cache_item(spec,source,'fit');return item,gate_tensor(item)
    rows=[];started=time.time()
    for step,source in enumerate(order,1):
        item,gate=load(source);feature=item['features'][None].cuda()
        batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        optimizer.zero_grad(set_to_none=True);prediction=model(feature,gate)
        loss,parts=full_loss(prediction,batch,'B1_original')
        if a.arm=='B3_boundary':loss=loss+roi_mean((prediction-batch['target']).abs(),batch['boundary'])
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.delta.parameters()):raise RuntimeError('Bad gradient')
        grad=torch.nn.utils.clip_grad_norm_(model.delta.parameters(),1.);optimizer.step()
        parts['total']=float(loss.detach())
        rows.append(dict(step=step,source=source,grad_norm=float(grad),**parts))
        if step==1 or step%32==0:print(f'GATED {a.arm} seed={a.seed} {step}/{len(order)} elapsed={time.time()-started:.1f}s',flush=True)
    if any(not torch.equal(original[k],v) for k,v in model.base.state_dict().items()):raise RuntimeError('Base head changed')
    if not any(p.detach().abs().max()>0 for p in model.delta.parameters()):raise RuntimeError('No adapter update')
    torch.save({'status':'EXPERIMENTAL_GATED_ADAPTER_NOT_PROMOTED','delta_state':model.delta.cpu().state_dict(),
        'base_ae_sha256':AE_HASH,'arm':a.arm,'seed':a.seed,'protocol_sha256':sha(a.trial/'PROTOCOL.json')},run/'head.pt')
    pd.DataFrame(rows).to_csv(run/'TRAIN_LOG.csv',index=False)
    dump(run/'TRAIN_COMPLETE.json',dict(status='TRAIN_COMPLETE_NOT_QUALITY_PASS',updates=len(order),head_parameters=649,
        runtime_seconds=time.time()-started,peak_gpu_gb=torch.cuda.max_memory_allocated()/1024**3,
        frozen_base_head_unchanged=True,head_sha256=sha(run/'head.pt')))


def evaluate(a):
    setup();spec=protocol(a.trial)
    if a.seed not in spec['training_seeds']:raise RuntimeError('Unregistered seed')
    if a.split=='audit':
        selection=json.loads((a.trial/'SELECTION.json').read_text())
        if not selection['selected']:raise RuntimeError('No candidate selected; audit closed')
    out=a.trial/f'evaluation_{a.split}_seed{a.seed}';out.mkdir(exist_ok=False)
    ae=base_model(a);models={}
    for arm in ARMS:
        ck=torch_read(a.trial/f'{arm}_seed{a.seed}'/'head.pt')
        if ck['base_ae_sha256']!=AE_HASH or ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Adapter provenance mismatch')
        models[arm]=BoundaryAdapter(tail_model(ae)).eval();models[arm].delta.load_state_dict(ck['delta_state'])
    base=a.asset_root/'code/ultra';gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    g=torch_read(gp)
    if g.get('test_used') is not False or any(m['split']!='train' for m in g['metadata']):raise RuntimeError('Generated scope violation')
    lookup={str(m['subject_id']):i for i,m in enumerate(g['metadata'])}
    parent=Path(spec['parent_trial']);old_complete=json.loads((parent/'evaluation_tune_seed20260920/COMPLETE.json').read_text())
    if sha(gp)!=old_complete['generated_payload_sha256']:raise RuntimeError('Generated payload changed')
    lp=base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(lp)!=spec['hashes']['latent']:raise RuntimeError('Latent mismatch')
    p=torch_read(lp)
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1);del p
    rows=[];gens=[];checks=[];started=time.time();names=['B0']+ARMS
    projection_error=0.;low_error=0.
    with torch.no_grad():
        for number,source in enumerate(spec['splits'][a.split],1):
            item=cache_item(spec,source,a.split);gate=gate_tensor(item);feature=item['features'][None].cuda()
            reference=item['target'][0].numpy();lesion=item['lesion'][0].numpy().astype(bool)
            independent_reference,_=otsu_contour(reference)
            inside=item['interior'][0].numpy().astype(bool);outer=item['outer_band'].numpy().astype(bool)
            ring=item['lesion_ring'].numpy().astype(bool);outside=item['envelope'].numpy().astype(bool)&~lesion
            paired={'B0':torch.tanh(ae.decoder[-2](feature))[0,0].cpu().numpy()}
            for arm,model in models.items():paired[arm]=model(feature,gate)[0,0].cpu().numpy()
            for arm in names:rows.append(dict(source=source,arm=arm,**scalar_metrics(paired[arm],item),**evaluate_boundary(paired[arm],independent_reference)))
            pos=lookup[source]
            # Full-resolution support is exactly the upstream source of the existing condition.
            cond=torch.nn.functional.avg_pool3d(item['raw_source_support'][None,None].float(),2)[0,0]
            if not torch.equal(cond,g['conditions_64'][pos,2]):raise RuntimeError('Extra support not matched to original condition')
            arrays={arm:{} for arm in names}
            for branch in ['lesion','null']:
                for variant in [0,1]:
                    low=g[f'{branch}_generated_low'][pos,variant:variant+1];residual=g[f'{branch}_generated_residual'][pos,variant:variant+1]
                    parent_latent=upsample_blocks(low)+residual
                    projection_error=max(projection_error,float(downsample_blocks(residual).abs().max()))
                    low_error=max(low_error,float((downsample_blocks(parent_latent)-low).abs().max()))
                    if projection_error>1e-5 or low_error>1e-5:raise RuntimeError('Original latent invariant failed')
                    latent=parent_latent.cuda()*ps+pm
                    f=ae.decoder[:-2](ae.conv_decode(latent));arrays['B0'][(branch,variant)]=torch.tanh(ae.decoder[-2](f))[0,0].cpu().numpy()
                    for arm,model in models.items():arrays[arm][(branch,variant)]=model(f,gate)[0,0].cpu().numpy()
            protected=gate[0,0].cpu().numpy()==0
            for arm in names:
                x=arrays[arm];contrast=[];sup=[];excess=[];response=[];response_out=[];edge=[];bg=[];far=[]
                for v in [0,1]:
                    c=x[('lesion',v)];null=x[('null',v)]
                    contrast.append(float(c[lesion].mean()-c[ring].mean()))
                    sup.append(float((build_anatomical_support(c,lesion)[0]>0).mean()-(build_anatomical_support(reference,lesion)[0]>0).mean()))
                    excess.append(float((c-reference)[outer].mean()))
                    bg.append(float(np.abs(c-reference)[outer].mean()))
                    far.append(float(np.abs(c-reference)[item['far'][0].numpy().astype(bool)].mean()))
                    edge.append(evaluate_boundary(c,independent_reference))
                    response.append(float(np.abs(c-null)[lesion].mean()));response_out.append(float(np.abs(c-null)[outside].mean()))
                gens.append(dict(source=source,arm=arm,boundary_excess=float(np.median(excess)),support_delta=float(np.median(sup)),
                    lesion_contrast=float(np.median(contrast)),interior_diversity=float(np.abs(x[('lesion',0)]-x[('lesion',1)])[inside].mean()),
                    condition_lesion_delta=float(np.median(response)),condition_outside_delta=float(np.median(response_out)),
                    outer_absolute_error=float(np.median(bg)),far_absolute_error=float(np.median(far)),
                    **{k:float(np.median([e[k] for e in edge])) for k in edge[0]}))
                if arm!='B0':
                    unchanged=np.array_equal(paired[arm][protected],paired['B0'][protected]) and all(np.array_equal(x[k][protected],arrays['B0'][k][protected]) for k in x)
                    if not unchanged:raise RuntimeError('Protected voxels changed')
                    checks.append(dict(source=source,arm=arm,protected_exact=True,gate_fraction=float((~protected).mean())))
            if number<=3:
                display={'real':reference,'B0 AE':paired['B0'],'candidate AE':paired['B3_boundary'],
                    'B0 generated':arrays['B0'][('lesion',0)],'candidate generated':arrays['B3_boundary'][('lesion',0)]}
                env=item['envelope'].numpy();panel(out/f'preview_{number}_center.png',display,env,lesion,[64]*3)
                indices=[int(lesion.sum(axis=tuple(j for j in range(3) if j!=axis)).argmax()) for axis in range(3)]
                panel(out/f'preview_{number}_lesion.png',display,env,lesion,indices)
            pd.DataFrame(rows).to_csv(out/'PAIRED_CASES.csv',index=False);pd.DataFrame(gens).to_csv(out/'GENERATED_CASES.csv',index=False)
            print(f'GATED EVAL {a.split} {number}/{len(spec["splits"][a.split])} elapsed={time.time()-started:.1f}s',flush=True)
    pd.DataFrame(checks).to_csv(out/'PROTECTION_CASES.csv',index=False)
    dump(out/'COMPLETE.json',dict(status='EVALUATED_NOT_PROMOTED',sources=len(spec['splits'][a.split]),arms=names,seed=a.seed,
        runtime_seconds=time.time()-started,generated_payload_sha256=sha(gp),protected_voxels_exact_for_all=True,
        median_editable_volume_fraction=float(np.median([x['gate_fraction'] for x in checks]))))
    dump(out/'LATENT_INVARIANTS.json',{'status':'PASS','q_blockmean_maxabs':projection_error,'low_preservation_maxabs':low_error,
        'scope':'Actual unchanged conditioned and null latent inputs, two variants, evaluated split; not a decoded-image low-frequency invariance claim.'})


def select(a):
    out=a.trial/f'evaluation_tune_seed{a.seed}'
    if not (out/'COMPLETE.json').exists():raise RuntimeError('Incomplete evaluation')
    target=a.trial/'SELECTION.json'
    if target.exists():raise RuntimeError('Refusing selection overwrite')
    pair=pd.read_csv(out/'PAIRED_CASES.csv',dtype={'source':str});gen=pd.read_csv(out/'GENERATED_CASES.csv',dtype={'source':str})
    result=gates(pair,gen,'B3_boundary')
    expanded=expanded_gates(pair,gen)
    selected='B3_boundary' if result['pass'] and expanded['pass'] else None
    dump(target,dict(status='CANDIDATE_FOR_SECOND_SEED_AND_AUDIT' if selected else 'NO_CANDIDATE_PASSED',selected=selected,
        seed=a.seed,results={'B3_boundary':result},protocol_sha256=sha(a.trial/'PROTOCOL.json'),
        expanded_checks=expanded,
        claim_boundary='Conditional source-assisted engineering screen; no independent anatomical or clinical proof'))
    print(target.read_text())


def expanded_gates(pair,gen):
    checks={};values={}
    b=gen[gen.arm=='B0'].set_index('source');c=gen[gen.arm=='B3_boundary'].set_index('source').loc[b.index]
    for metric,limit in [('independent_asd_vox',.95),('independent_hd95_vox',1.),('outer_absolute_error',.95)]:
        v=float(np.median(c[metric]/np.maximum(b[metric],1e-8)))
        values[metric+'_ratio']=v;checks[metric+'_improved']=v<=limit
    for label,frame,metrics in [('paired',pair,['global_l1','lesion_l1','boundary_l1','interior_l1']),
                                ('generated',gen,['independent_asd_vox','independent_hd95_vox','outer_absolute_error'])]:
        baseline=frame[frame.arm=='B0'].set_index('source');candidate=frame[frame.arm=='B3_boundary'].set_index('source').loc[baseline.index]
        for metric in metrics:
            x=baseline[metric];y=candidate[metric];limit=float(x.quantile(.9))
            name=label+'_'+metric
            values[name]={'baseline_max':float(x.max()),'candidate_max':float(y.max()),'failure_threshold_B0_p90':limit,
                'baseline_failures':int((x>limit).sum()),'candidate_failures':int((y>limit).sum())}
            checks[name+'_worst_preserved']=bool(y.max()<=x.max()+1e-8)
            checks[name+'_failure_count_preserved']=bool((y>limit).sum()<=(x>limit).sum())
    return {'values':values,'checks':checks,'pass':all(checks.values()),'failure_definition':'Fixed B0 p90 exceedance; engineering definition, not clinical failure.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','train','evaluate','select'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parent-trial',type=Path);p.add_argument('--arm',choices=ARMS)
    p.add_argument('--seed',type=int,default=20260920);p.add_argument('--split',choices=['tune','audit'],default='tune')
    a=p.parse_args();private_path(a.trial);globals()[a.mode](a)
