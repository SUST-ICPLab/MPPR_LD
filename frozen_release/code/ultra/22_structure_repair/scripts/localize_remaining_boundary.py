"""Fit-only generated contour-error location and bounded target oracle diagnostic.

Oracle explicitly uses source MRI and is not an inference method or candidate.
"""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from scipy import ndimage
from server_diagnosis import dump,sha,upsample_blocks
from repair_decoder_trial import protocol,private_path,torch_read,tail_model
from repair_gated_trial import setup,base_model,cache_item
from repair_sideaware_trial import SideAwareAdapter,signed_gate
from independent_boundary_metrics import otsu_contour,compare_contours


def error_location(mask,reference,editable):
    a=mask^ndimage.binary_erosion(mask);b=reference^ndimage.binary_erosion(reference)
    da=ndimage.distance_transform_edt(~a);db=ndimage.distance_transform_edt(~b)
    total=float(db[a].sum()+da[b].sum())
    inside=float(db[a&editable].sum()+da[b&editable].sum())
    return inside/max(total,1e-12)


def run(a):
    setup();private_path(a.out)
    if a.out.exists():raise RuntimeError('Refusing overwrite')
    spec=protocol(a.trial);ae=base_model(a);model=SideAwareAdapter(tail_model(ae))
    ck=torch_read(a.trial/'B3_boundary_seed20260920/head.pt')
    if ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state'])
    base=a.asset_root/'code/ultra';gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    g=torch_read(gp)
    if g['test_used'] is not False or any(m['split']!='train' for m in g['metadata']):raise RuntimeError('Scope violation')
    lookup={str(m['subject_id']):i for i,m in enumerate(g['metadata'])}
    p=torch_read(base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt')
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1);del p
    rows=[]
    with torch.no_grad():
        for n,j in enumerate([0,4,8,12,16,20,24,28],1):
            source=spec['splits']['fit'][j];item=cache_item(spec,source,'fit');gate=signed_gate(item)
            strength=gate[0,0].abs().cpu().numpy();editable=strength>0
            target=item['target'][0].numpy();ref,threshold=otsu_contour(target);i=lookup[source]
            latent=(upsample_blocks(g['lesion_generated_low'][i,0:1])+g['lesion_generated_residual'][i,0:1]).cuda()*ps+pm
            f=ae.decoder[:-2](ae.conv_decode(latent));b=torch.tanh(ae.decoder[-2](f))[0,0].cpu().numpy()
            c=model(f,gate)[0,0].cpu().numpy()
            # Counterfactual source-intensity replacement restricted by the exact
            # existing gate and amplitude cap, not a gold morphology upper bound.
            oracle=b+np.clip(target-b,-.15*strength,.15*strength)
            row={}
            for label,x in [('B0',b),('candidate',c),('intensity_oracle',oracle)]:
                mask,t=otsu_contour(x);m=compare_contours(mask,ref)
                row[label+'_asd']=m['independent_asd_vox'];row[label+'_hd95']=m['independent_hd95_vox']
                row[label+'_threshold_delta']=t-threshold
                row[label+'_surface_error_fraction_inside_gate']=error_location(mask,ref,editable)
            row['candidate_asd_ratio']=row['candidate_asd']/row['B0_asd']
            row['oracle_asd_ratio']=row['intensity_oracle_asd']/row['B0_asd']
            rows.append(row);print(f'LOCALIZE {n}/8',flush=True)
    dump(a.out,{'status':'FIT_ONLY_REMAINING_ERROR_LOCALIZATION','n_fit_sources':8,'generated_variants_per_source':1,
        'claim_boundary':'Intensity oracle uses source MRI; no deployable correction, no independent anatomical truth, no causal model-stage attribution.',
        'protocol_sha256':sha(a.trial/'PROTOCOL.json'),
        'metrics':{k:{'median':float(np.median([r[k] for r in rows])),'min':float(min(r[k] for r in rows)),
                      'max':float(max(r[k] for r in rows))} for k in rows[0]}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
