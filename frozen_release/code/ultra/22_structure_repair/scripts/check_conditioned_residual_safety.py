"""Additional whole-image diversity and per-source condition-response checks.

These may strengthen, never replace or relax, the registered primary screens.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
from repair_decoder_trial import protocol,private_path,torch_read,tail_model
import repair_gated_trial as shared
from repair_sideaware_trial import SideAwareAdapter,signed_gate
import repair_conditioned_residual_trial as branch
from server_diagnosis import dump,sha,upsample_blocks
from summarize_repair_trial import interval


def register(a):
    out=a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json'
    if out.exists():raise RuntimeError('Safety protocol already recorded')
    dump(out,{'status':'REGISTERED_BEFORE_SUPPLEMENTAL_METRICS_COMPUTED',
        'primary_evaluation_may_already_be_running':False, 'routing':'Explicit generated for all synthesis variants',
        'purpose':'Additional guards only; cannot override a failed original or expanded screen.',
        'whole_volume_two_variant_diversity_ratio_bounds':[.95,1.05],
        'across_source_voxel_std_ratio_min':.95,
        'each_source_condition_lesion_ratio_bounds':[.95,1.05],
        'each_source_condition_outside_ratio_max':1.05,
        'boundary_band_diversity':'Report descriptively; reducing boundary noise is not automatically diversity collapse.',
        'implementation_sha256':sha(Path(__file__)),'protocol_sha256':sha(a.trial/'PROTOCOL.json'),
        'limits':'Two existing latent variants, source-assisted conditions, adaptation holdout only. Not a comprehensive multi-seed distribution or clinical assessment.'})


def run(a):
    branch.install(a.trial);shared.setup();private_path(a.trial);spec=protocol(a.trial)
    registered=json.loads((a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json').read_text())
    if registered['implementation_sha256']!=sha(Path(__file__)) or registered['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Supplemental registration changed')
    report=a.trial/f'evaluation_{a.split}_seed{a.seed}'
    complete=json.loads((report/'COMPLETE.json').read_text())
    if a.out.exists():raise RuntimeError('Refusing to overwrite safety result')
    frame=pd.read_csv(report/'GENERATED_CASES.csv',dtype={'source':str})
    b=frame[frame.arm=='B0'].set_index('source');c=frame[frame.arm=='B3_boundary'].set_index('source').loc[b.index]
    if set(b.index)!=set(spec['splits'][a.split]):raise RuntimeError('Source scope mismatch')
    lr=c.condition_lesion_delta/np.maximum(b.condition_lesion_delta,1e-8)
    outside=c.condition_outside_delta/np.maximum(b.condition_outside_delta,1e-8)
    ae=shared.base_model(a);cls=branch.PairedIntensityAdapter
    model=cls(tail_model(ae));ck=torch_read(a.trial/f'B3_boundary_seed{a.seed}/head.pt')
    if ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Checkpoint provenance mismatch')
    model.delta.load_state_dict(ck['delta_state'])
    base=a.asset_root/'code/ultra';gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    if sha(gp)!=complete['generated_payload_sha256']:raise RuntimeError('Generated payload changed')
    g=torch_read(gp)
    if g['test_used'] is not False or any(m['split']!='train' for m in g['metadata']):raise RuntimeError('Payload scope violation')
    lookup={str(m['subject_id']):i for i,m in enumerate(g['metadata'])}
    lp=base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(lp)!=spec['hashes']['latent']:raise RuntimeError('Latent normalization changed')
    p=torch_read(lp)
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1);del p
    ratios=[];band_ratios=[];source_sums=[np.zeros((128,128,128),np.float64) for _ in range(2)]
    source_squares=[np.zeros_like(x) for x in source_sums]
    with torch.no_grad():
        for n,source in enumerate(spec['splits'][a.split],1):
            item=shared.cache_item(spec,source,a.split);gate=branch.transport.transport_gate(item);i=lookup[source];arrays=[[],[]]
            for v in [0,1]:
                latent=(upsample_blocks(g['lesion_generated_low'][i,v:v+1])+g['lesion_generated_residual'][i,v:v+1]).cuda()*ps+pm
                f=ae.decoder[:-2](ae.conv_decode(latent))
                arrays[0].append(torch.tanh(ae.decoder[-2](f))[0,0].cpu().numpy())
                arrays[1].append(model(f,gate,purpose='generated')[0,0].cpu().numpy())
            differences=[abs(x[0]-x[1]) for x in arrays];band=gate[0,0].cpu().numpy()!=0
            ratios.append(float(differences[1].mean()/max(differences[0].mean(),1e-8)))
            band_ratios.append(float(differences[1][band].mean()/max(differences[0][band].mean(),1e-8)))
            for j in [0,1]:
                average=(arrays[j][0].astype(np.float64)+arrays[j][1])/2
                source_sums[j]+=average;source_squares[j]+=average**2
            print(f'SAFETY {n}/{len(spec["splits"][a.split])}',flush=True)
    count=len(ratios)
    spread=[float(np.sqrt(np.maximum(sq/count-(total/count)**2,0)).mean()) for sq,total in zip(source_squares,source_sums)]
    between=spread[1]/max(spread[0],1e-8)
    checks={'every_source_whole_volume_diversity_preserved':all(.95<=v<=1.05 for v in ratios),
        'across_source_spread_preserved':between>=.95,
        'every_source_lesion_response_preserved':bool(((lr>=.95)&(lr<=1.05)).all()),
        'every_source_outside_response_preserved':bool((outside<=1.05).all())}
    dump(a.out,{'status':'PASS_SUPPLEMENTAL_SAFETY' if all(checks.values()) else 'FAIL_SUPPLEMENTAL_SAFETY',
        'split':a.split,'seed':a.seed,'n_sources':count,'checks':checks,
        'whole_volume_diversity_ratio':interval(ratios),'editable_band_diversity_ratio_descriptive':interval(band_ratios),
        'condition_lesion_ratio':interval(lr),'condition_outside_ratio':interval(outside),
        'across_source_mean_voxel_std_ratio':between,
        'limits':registered['limits'],'supplemental_protocol_sha256':sha(a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--split',choices=['tune','audit'],default='tune')
    p.add_argument('--seed',type=int,default=20260920);a=p.parse_args();private_path(a.trial)
    (register if a.mode=='register' else run)(a)
