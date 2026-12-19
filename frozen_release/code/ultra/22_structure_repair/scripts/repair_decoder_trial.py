"""Bounded paired decoder-head repair trial, separate from frozen Step16C.

Proxy anatomy only chooses loss regions; targets are the actual paired MRI.
The adaptation audit split is not independent of the original pretrained AE.
"""
from __future__ import annotations
import argparse
import copy
import functools
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage
from server_diagnosis import (RELEASE,AE_HASH,DATASET_HASH,sha,dump,load_checked,regions,
    robust_normalize,load_autoencoder,upsample_blocks,build_anatomical_support,panels)
from train_highres_autoencoder import loss_fn

SEED=20260920
ARMS=('B1_original','B2_background','B3_boundary')


def private_path(path):
    if path.resolve().is_relative_to(RELEASE):
        raise RuntimeError('Patient-level files and checkpoints must stay outside public release')


def setup():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False


def protocol(path):
    return json.loads((path/'PROTOCOL.json').read_text())


def torch_read(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def roi_mean(value,mask):
    return (value*mask).sum()/mask.sum().clamp_min(1.)


def tail_model(base):
    result=copy.deepcopy(base.decoder[-2])
    if not isinstance(result,torch.nn.Conv3d) or result.weight.shape!=(1,24,3,3,3):
        raise RuntimeError('Frozen decoder head architecture changed')
    return result


def full_loss(pred,batch,arm):
    target=batch['target']; lesion=batch['lesion']
    args=SimpleNamespace(foreground_loss_weight=.5,lesion_loss_weight=4.,gradient_loss_weight=1.,
        high_frequency_loss_weight=.75,lesion_boundary_loss_weight=.15,lesion_contrast_loss_weight=.5,kl_weight=0.)
    # Encoder frozen: KL is constant and has zero gradient with respect to the head.
    zero=pred.new_zeros((1,))
    original,parts=loss_fn(pred,target,zero,zero,lesion,(target>-.95).float(),args)
    error=(pred-target).abs()
    background=roi_mean(error,batch['far'])
    boundary=roi_mean(error,batch['boundary'])
    interior=roi_mean(error,batch['interior'])
    lesion_error=roi_mean(error,lesion)
    loss=original
    if arm in ('B2_background','B3_boundary'):
        loss=loss+.25*background+.5*lesion_error+.5*interior
    if arm=='B3_boundary':loss=loss+boundary
    parts.update(total=float(loss.detach()),paired_background=float(background.detach()),
                 paired_boundary=float(boundary.detach()),paired_interior=float(interior.detach()))
    return loss,parts


def prepare(args):
    private_path(args.trial);args.trial.mkdir(parents=True,exist_ok=False)
    setup();root=args.asset_root; base=root/'code/ultra'
    ae_path=base/'14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt'
    latent_path=base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(ae_path)!=AE_HASH or sha(latent_path)!=DATASET_HASH:raise RuntimeError('Frozen identity mismatch')
    real_path=base/'21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv'
    ref_path=base/'16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv'
    real=pd.read_csv(real_path,dtype=str).fillna('');ref=pd.read_csv(ref_path,dtype=str).fillna('')
    if not set(real.split)<={'train','val'} or not set(ref.split)<={'train','val'}:raise RuntimeError('Split violation')
    real=real[real.split=='train'].set_index('subject_id',verify_integrity=True)
    ref=ref[ref.split=='train'].set_index('subject_id',verify_integrity=True)
    if len(real)!=56 or set(real.index)!=set(ref.index):raise RuntimeError('Cohort mismatch')
    order=sorted(real.index,key=lambda x:(int(ref.loc[x,'lesion_voxels_128']),x))
    rng=np.random.default_rng(SEED);splits={'fit':[],'tune':[],'audit':[]}
    for band in np.array_split(np.array(order),4):
        band=rng.permutation(band).tolist()
        for name,subset in [('fit',band[:8]),('tune',band[8:11]),('audit',band[11:])]:splits[name].extend(subset)
    if [len(splits[k]) for k in ['fit','tune','audit']]!=[32,12,12]:raise RuntimeError('Bad adaptation split')
    spec={'status':'REGISTERED_BEFORE_REPAIR_TRAINING','seed':SEED,'splits':splits,
        'split_boundary':'All 56 belonged to historical model training. Only new head optimization is isolated; no independent generalization claim.',
        'module':'decoder final Conv3d only; 649 parameters; encoder, latent normalization and generators frozen',
        'arms':list(ARMS),'epochs':6,'updates':192,'learning_rate':1e-4,'weight_decay':1e-4,
        'training_seeds':[20260920,20260921],'checkpoint_rule':'fixed final update only; no best-epoch selection',
        'loss':{'original':'frozen decoder-dependent AE objective; constant KL omitted',
                'B2_extra':{'far_paired_l1':.25,'lesion_paired_l1':.5,'interior_paired_l1':.5},
                'B3_extra':{'boundary_paired_l1':1.}},
        'regions':'source-support-derived envelope; +/-2 voxel boundary excluding lesion+2 dilation; not tissue gold labels',
        'targets':'actual same-source normalized MRI, not a binary support target',
        'engineering_screen_not_clinical_margin':{
            'paired_boundary_relative_improvement_vs_B0_min':.10,
            'paired_boundary_relative_improvement_vs_B1_min':.05,
            'paired_global_l1_relative_increase_max':.02,
            'paired_lesion_l1_relative_increase_max':.02,
            'paired_interior_l1_relative_increase_max':.02,
            'paired_boundary_p90_relative_increase_max':.02,
            'generated_boundary_excess_absolute_median_relative_improvement_min':.10,
            'generated_support_absdelta_median_relative_increase_max':.02,
            'generated_lesion_contrast_median_absolute_change_max':.01,
            'generated_two_variant_interior_diversity_ratio_bounds':[.95,1.05],
            'generated_condition_lesion_delta_ratio_bounds':[.95,1.05],
            'generated_condition_outside_delta_ratio_upper':1.05},
        'selection':'tune sources only; all guards must pass, choose lowest paired boundary L1; otherwise no promotion',
        'independent_tissue_validation':'not available; paired fidelity and proxy-condition transfer only',
        'hashes':{'AE':AE_HASH,'latent':DATASET_HASH,'real_manifest':sha(real_path),'source_reference':sha(ref_path),'implementation':sha(Path(__file__))}}
    dump(args.trial/'PROTOCOL.json',spec)
    p=torch_read(latent_path)
    indices=[int(i) for i in p['split_indices']['train']]
    lookup={str(p['metadata'][i]['subject_id']):i for i in indices}
    if set(lookup)!=set(real.index):raise RuntimeError('Latent cohort mismatch')
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1)
    ae=load_autoencoder(ae_path,torch.device('cuda'))
    cache=args.trial/'cache';cache.mkdir();checks=[]
    with torch.no_grad():
        for number,source in enumerate(sorted(real.index),1):
            row=real.loc[source];raw,image=load_checked(root,row.image_path,row.image_sha256)
            lesion,mi=load_checked(root,row.mask_path,ref.loc[source,'mask_sha256']);lesion=lesion>0
            if not np.allclose(image.affine,mi.affine):raise RuntimeError('Source geometry mismatch')
            support,envelope,masks=regions(raw,lesion)
            distance_in=ndimage.distance_transform_edt(envelope);distance_out=ndimage.distance_transform_edt(~envelope)
            guard=ndimage.binary_dilation(lesion,iterations=2)
            boundary=(((distance_in>0)&(distance_in<=2))|((distance_out>0)&(distance_out<=2)))&~guard
            target=robust_normalize(raw,1,99)
            i=lookup[source]
            latent=(upsample_blocks(p['low_targets'][i:i+1])+p['residual_targets'][i:i+1]).cuda()*ps+pm
            feature=ae.decoder[:-2](ae.conv_decode(latent))
            decoded=torch.tanh(ae.decoder[-2](feature))
            direct=ae.decode(latent)
            parity=float((decoded-direct).abs().max())
            if parity>1e-6:raise RuntimeError('Head decomposition changed decoding')
            group=next(k for k,v in splits.items() if source in v)
            item={'source':source,'split':group,'features':feature[0].cpu().contiguous(),
                'target':torch.from_numpy(target[None]),'lesion':torch.from_numpy(lesion[None]),
                'boundary':torch.from_numpy(boundary[None]),'far':torch.from_numpy(masks['outside_gt8'][None]),
                'interior':torch.from_numpy(masks['interior'][None]),'affine':image.affine,
                'raw_source_support':torch.from_numpy(support),'envelope':torch.from_numpy(envelope),
                'outer_band':torch.from_numpy(masks['outside_0_2']),'lesion_ring':torch.from_numpy(masks['lesion_ring']),
                'source_image_sha256':row.image_sha256}
            torch.save(item,cache/f'{source}.pt')
            checks.append({'source':source,'split':group,'feature_decomposition_maxabs':parity,
                'boundary_fraction':float(boundary.mean()),'lesion_in_boundary':int((boundary&lesion).sum()),
                'far_lesion_overlap':int((masks['outside_gt8']&lesion).sum())})
            if group=='fit' and sum(x['split']=='fit' for x in checks)<=4:
                panels(args.trial/f'fit_region_qc_{sum(x["split"]=="fit" for x in checks)}.png',
                    {'real':target,'frozen AE':decoded[0,0].cpu().numpy()},envelope,'Paired region QC; proxy contour, not expert label')
            print(f'CACHE {number}/56',flush=True)
    pd.DataFrame(checks).to_csv(args.trial/'CACHE_QC.csv',index=False)
    dump(args.trial/'CACHE_COMPLETE.json',{'status':'PASS_FROZEN_FP32_FEATURE_CACHE','sources':56,
        'decomposition_maxabs':max(x['feature_decomposition_maxabs'] for x in checks),
        'lesion_region_overlap':sum(x['lesion_in_boundary']+x['far_lesion_overlap'] for x in checks),
        'protocol_sha256':sha(args.trial/'PROTOCOL.json')})


def train(args):
    setup();spec=protocol(args.trial)
    if not (args.trial/'CACHE_COMPLETE.json').exists():raise RuntimeError('Cache not complete')
    if args.arm not in ARMS or args.seed not in spec['training_seeds']:raise RuntimeError('Unregistered arm/seed')
    run=args.trial/f'{args.arm}_seed{args.seed}';run.mkdir(exist_ok=False)
    torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    ae_path=args.asset_root/'code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt'
    if sha(ae_path)!=AE_HASH:raise RuntimeError('AE identity mismatch')
    ae=load_autoencoder(ae_path,torch.device('cuda'));head=tail_model(ae).requires_grad_(True);del ae
    initial={k:v.detach().clone() for k,v in head.state_dict().items()}
    optimizer=torch.optim.AdamW(head.parameters(),lr=spec['learning_rate'],weight_decay=spec['weight_decay'])
    order=[]
    for _ in range(spec['epochs']):order.extend(rng.permutation(spec['splits']['fit']).tolist())
    if len(order)!=spec['updates']:raise RuntimeError('Budget mismatch')
    @functools.lru_cache(maxsize=4)
    def load(source):
        item=torch_read(args.trial/'cache'/f'{source}.pt')
        if item['split']!='fit':raise RuntimeError('Adaptation holdout entered training')
        return item
    logs=[];started=time.time()
    for step,source in enumerate(order,1):
        item=load(source)
        feature=item['features'][None].cuda()
        batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        optimizer.zero_grad(set_to_none=True)
        prediction=torch.tanh(head(feature))
        loss,parts=full_loss(prediction,batch,args.arm)
        if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()):raise RuntimeError('Invalid head gradient')
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        optimizer.step()
        logs.append({'step':step,'source':source,'grad_norm':float(grad),**parts})
        if step==1 or step%16==0:
            print(f'TRAIN {args.arm} seed={args.seed} step={step}/{len(order)} loss={float(loss):.6f} elapsed={time.time()-started:.1f}s',flush=True)
    changed=max(float((v-initial[k]).abs().max()) for k,v in head.state_dict().items())
    if changed<=0:raise RuntimeError('No parameter update')
    torch.save({'status':'EXPERIMENTAL_DECODER_HEAD_NOT_PROMOTED','head_state':head.cpu().state_dict(),
        'base_ae_sha256':AE_HASH,'arm':args.arm,'seed':args.seed,'updates':len(order),
        'protocol_sha256':sha(args.trial/'PROTOCOL.json'),'fit_sources':spec['splits']['fit']},run/'head.pt')
    pd.DataFrame(logs).to_csv(run/'TRAIN_LOG.csv',index=False)
    dump(run/'TRAIN_COMPLETE.json',{'status':'TRAIN_COMPLETE_NOT_QUALITY_PASS','updates':len(order),
        'head_parameters':sum(p.numel() for p in head.parameters()),'max_weight_change':changed,
        'runtime_seconds':time.time()-started,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1024**3,
        'head_sha256':sha(run/'head.pt')})


def scalar_metrics(array,item):
    target=item['target'][0].numpy();lesion=item['lesion'][0].numpy().astype(bool)
    error=np.abs(array-target)
    def mean(mask,value):return float(value[mask].mean())
    boundary=item['boundary'][0].numpy().astype(bool);inside=item['interior'][0].numpy().astype(bool)
    ring=item['lesion_ring'].numpy().astype(bool);outer=item['outer_band'].numpy().astype(bool)
    result={'global_l1':float(error.mean()),'lesion_l1':mean(lesion,error),'boundary_l1':mean(boundary,error),
        'interior_l1':mean(inside,error),'outer_signed_error':mean(outer,array-target),
        'lesion_signed_contrast':mean(lesion,array)-mean(ring,array),'interior_std':float(array[inside].std())}
    for t in [.005,.01,.02,.05]:
        a=build_anatomical_support(array,lesion,t)[0]>0
        b=build_anatomical_support(target,lesion,t)[0]>0
        result[f'support_delta_{t}']=float(a.mean()-b.mean())
    return result


def evaluate(args):
    setup();spec=protocol(args.trial)
    if args.split not in ['tune','audit']:raise RuntimeError('Evaluation split must be tune/audit')
    if args.seed not in spec['training_seeds']:raise RuntimeError('Unregistered evaluation seed')
    if args.split=='audit':
        if not (args.trial/'SELECTION.json').exists():raise RuntimeError('Audit stays closed until selection recorded')
        selection=json.loads((args.trial/'SELECTION.json').read_text())
        if not selection.get('selected'):raise RuntimeError('No candidate may enter audit')
        if set(args.arms.split(','))!={'B1_original',selection['selected']}:raise RuntimeError('Audit scope changed')
    report=args.trial/f'evaluation_{args.split}_seed{args.seed}';report.mkdir(exist_ok=False)
    names=['B0']+args.arms.split(',')
    ae_path=args.asset_root/'code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt'
    if sha(ae_path)!=AE_HASH:raise RuntimeError('AE identity mismatch')
    ae=load_autoencoder(ae_path,torch.device('cuda'));heads={'B0':tail_model(ae).eval()}
    for arm in names[1:]:
        checkpoint=torch_read(args.trial/f'{arm}_seed{args.seed}'/'head.pt')
        if checkpoint['base_ae_sha256']!=AE_HASH or checkpoint['protocol_sha256']!=sha(args.trial/'PROTOCOL.json'):raise RuntimeError('Head provenance mismatch')
        heads[arm]=tail_model(ae).eval();heads[arm].load_state_dict(checkpoint['head_state'])
    base=args.asset_root/'code/ultra'
    gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    generated=torch_read(gp)
    if generated.get('test_used') is not False or any(m['split']!='train' for m in generated['metadata']):raise RuntimeError('Generated payload scope violation')
    lookup={str(m['subject_id']):i for i,m in enumerate(generated['metadata'])}
    p=torch_read(base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt')
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1)
    del p
    rows=[];generation=[];started=time.time()
    with torch.no_grad():
        for n,source in enumerate(spec['splits'][args.split],1):
            item=torch_read(args.trial/'cache'/f'{source}.pt');feature=item['features'][None].cuda()
            if item['split']!=args.split:raise RuntimeError('Evaluation assignment mismatch')
            for arm,head in heads.items():
                array=torch.tanh(head(feature))[0,0].cpu().numpy()
                rows.append({'source':source,'arm':arm,**scalar_metrics(array,item)})
            pos=lookup[source];arrays={arm:{} for arm in names}
            for branch in ['lesion','null']:
                for variant in [0,1]:
                    parent=upsample_blocks(generated[f'{branch}_generated_low'][pos,variant:variant+1])+generated[f'{branch}_generated_residual'][pos,variant:variant+1]
                    latent=parent.cuda()*ps+pm;f=ae.decoder[:-2](ae.conv_decode(latent))
                    for arm,head in heads.items():arrays[arm][(branch,variant)]=torch.tanh(head(f))[0,0].cpu().numpy()
            lesion=item['lesion'][0].numpy().astype(bool);interior=item['interior'][0].numpy().astype(bool)
            outer=item['outer_band'].numpy().astype(bool);reference=item['target'][0].numpy()
            ring=item['lesion_ring'].numpy().astype(bool);outside=item['envelope'].numpy().astype(bool)&~lesion
            for arm in names:
                a=arrays[arm]
                contrasts=[];support_delta=[];outer_error=[];response=[];response_out=[]
                for variant in [0,1]:
                    c=a[('lesion',variant)];null=a[('null',variant)]
                    contrasts.append(float(c[lesion].mean()-c[ring].mean()))
                    support_delta.append(float((build_anatomical_support(c,lesion)[0]>0).mean()-(build_anatomical_support(reference,lesion)[0]>0).mean()))
                    outer_error.append(float((c-reference)[outer].mean()))
                    response.append(float(np.abs(c-null)[lesion].mean()));response_out.append(float(np.abs(c-null)[outside].mean()))
                generation.append({'source':source,'arm':arm,'boundary_excess':float(np.median(outer_error)),
                    'support_delta':float(np.median(support_delta)),'lesion_contrast':float(np.median(contrasts)),
                    'interior_diversity':float(np.abs(a[('lesion',0)]-a[('lesion',1)])[interior].mean()),
                    'condition_lesion_delta':float(np.median(response)),'condition_outside_delta':float(np.median(response_out))})
            if n<=3:
                display={'real':reference,'B0 AE':torch.tanh(heads['B0'](feature))[0,0].cpu().numpy()}
                for arm in names[1:]:display[arm+' G0']=arrays[arm][('lesion',0)]
                panels(report/f'preview_{n}.png',display,item['envelope'].numpy(),'Exploratory paired/transfer QC; fixed display scale')
            pd.DataFrame(rows).to_csv(report/'PAIRED_CASES.csv',index=False)
            pd.DataFrame(generation).to_csv(report/'GENERATED_CASES.csv',index=False)
            print(f'EVAL {args.split} {n}/{len(spec["splits"][args.split])} elapsed={time.time()-started:.1f}s',flush=True)
    dump(report/'COMPLETE.json',{'status':'EVALUATED_NOT_PROMOTED','sources':len(spec['splits'][args.split]),
        'arms':names,'seed':args.seed,'runtime_seconds':time.time()-started,'generated_payload_sha256':sha(gp)})


def gates(pair,gen,arm):
    for frame in [pair,gen]:
        selected=frame[frame.arm.isin(['B0','B1_original',arm])]
        if selected.duplicated(['source','arm']).any():raise RuntimeError('Duplicate evaluation rows')
        expected=set(frame.loc[frame.arm=='B0','source'])
        if not expected or any(set(frame.loc[frame.arm==a,'source'])!=expected for a in ['B0','B1_original',arm]):
            raise RuntimeError('Unpaired evaluation sources')
        if not np.isfinite(selected.select_dtypes(include='number').to_numpy()).all():raise RuntimeError('Non-finite evaluation')
    baseline=pair[pair.arm=='B0'].set_index('source');control=pair[pair.arm=='B1_original'].set_index('source')
    candidate=pair[pair.arm==arm].set_index('source').loc[baseline.index]
    g0=gen[gen.arm=='B0'].set_index('source');g=gen[gen.arm==arm].set_index('source').loc[g0.index]
    ratio=lambda x,y:float(np.median(np.asarray(x)/np.maximum(np.asarray(y),1e-8)))
    v={'boundary_vs_B0':ratio(candidate.boundary_l1,baseline.boundary_l1),
       'boundary_vs_B1':ratio(candidate.boundary_l1,control.loc[baseline.index].boundary_l1),
       'global_vs_B0':ratio(candidate.global_l1,baseline.global_l1),'lesion_vs_B0':ratio(candidate.lesion_l1,baseline.lesion_l1),
       'interior_vs_B0':ratio(candidate.interior_l1,baseline.interior_l1),
       'boundary_p90_vs_B0':float(candidate.boundary_l1.quantile(.9)/baseline.boundary_l1.quantile(.9)),
       'generated_boundary_vs_B0':ratio(abs(g.boundary_excess),abs(g0.boundary_excess)),
       'generated_support_vs_B0':ratio(abs(g.support_delta),abs(g0.support_delta)),
       'generated_contrast_absolute_change':float(np.median(np.abs(g.lesion_contrast-g0.lesion_contrast))),
       'diversity_ratio':ratio(g.interior_diversity,g0.interior_diversity),
       'condition_lesion_ratio':ratio(g.condition_lesion_delta,g0.condition_lesion_delta),
       'condition_outside_ratio':ratio(g.condition_outside_delta,g0.condition_outside_delta)}
    checks={'paired_boundary_improved':v['boundary_vs_B0']<=.90,'beats_equal_budget_control':v['boundary_vs_B1']<=.95,
        'global_preserved':v['global_vs_B0']<=1.02,'lesion_preserved':v['lesion_vs_B0']<=1.02,
        'interior_preserved':v['interior_vs_B0']<=1.02,'tail_preserved':v['boundary_p90_vs_B0']<=1.02,
        'generated_boundary_improved':v['generated_boundary_vs_B0']<=.90,'generated_support_preserved':v['generated_support_vs_B0']<=1.02,
        'generated_lesion_contrast_preserved':v['generated_contrast_absolute_change']<=.01,
        'diversity_preserved':.95<=v['diversity_ratio']<=1.05,
        'condition_response_preserved':.95<=v['condition_lesion_ratio']<=1.05,
        'condition_outside_preserved':v['condition_outside_ratio']<=1.05}
    return {'values':v,'checks':checks,'pass':all(checks.values())}


def select(args):
    report=args.trial/f'evaluation_tune_seed{args.seed}'
    if not (report/'COMPLETE.json').exists():raise RuntimeError('Evaluation incomplete')
    output=args.trial/'SELECTION.json'
    if output.exists():raise RuntimeError('Selection already recorded')
    pair=pd.read_csv(report/'PAIRED_CASES.csv',dtype={'source':str});gen=pd.read_csv(report/'GENERATED_CASES.csv',dtype={'source':str})
    result={arm:gates(pair,gen,arm) for arm in ['B2_background','B3_boundary']}
    passed=[arm for arm,v in result.items() if v['pass']]
    selected=min(passed,key=lambda arm:pair[pair.arm==arm].boundary_l1.median()) if passed else None
    dump(output,{'status':'CANDIDATE_FOR_SECOND_SEED_AND_AUDIT' if selected else 'NO_CANDIDATE_PASSED',
        'selected':selected,'seed':args.seed,'results':result,'protocol_sha256':sha(args.trial/'PROTOCOL.json'),
        'claim_boundary':'Engineering screen only; not clinical or independent generalization'})
    print(json.dumps(json.loads(output.read_text()),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','train','evaluate','select'])
    parser.add_argument('--asset-root',type=Path,required=True);parser.add_argument('--trial',type=Path,required=True)
    parser.add_argument('--arm',choices=ARMS);parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--split',default='tune');parser.add_argument('--arms',default=','.join(ARMS))
    args=parser.parse_args();private_path(args.trial)
    {'prepare':prepare,'train':train,'evaluate':evaluate,'select':select}[args.mode](args)
