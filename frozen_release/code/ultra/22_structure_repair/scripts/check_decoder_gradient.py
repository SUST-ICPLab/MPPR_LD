"""One train-case backward feasibility check; no optimizer or weight updates.

Verifies that a proxy background loss can backpropagate through a frozen
decoder into a Q-projected residual. This is not a repair effectiveness test.
"""
import argparse
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import torch
import numpy as np
import pandas as pd
from server_diagnosis import (sha, dump, load_checked, regions, robust_normalize,
                              load_autoencoder, upsample_blocks, downsample_blocks,
                              AE_HASH, DATASET_HASH, RELEASE)
from common import highpass_project


def run(args):
    if args.out.exists():raise RuntimeError('Output exists')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    base=args.asset_root/'code/ultra'
    ae_path=base/'14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt'
    data_path=base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(ae_path)!=AE_HASH or sha(data_path)!=DATASET_HASH:raise RuntimeError('Frozen identity mismatch')
    p=torch.load(data_path,map_location='cpu',weights_only=False)
    i=int(p['split_indices']['train'][0]);meta=p['metadata'][i]
    if meta['split']!='train':raise RuntimeError('Split violation')
    ref=pd.read_csv(base/'16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv',dtype=str).set_index('subject_id')
    row=ref.loc[meta['subject_id']]
    raw,_=load_checked(args.asset_root,row.image_path,row.image_sha256)
    lesion,_=load_checked(args.asset_root,row.mask_path,row.mask_sha256)
    _,_,masks=regions(raw,lesion>0)
    normalized=robust_normalize(raw,1,99)
    device=torch.device('cuda')
    low=p['low_targets'][i:i+1].to(device).clone()
    residual=p['residual_targets'][i:i+1].to(device).clone().requires_grad_(True)
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device=device).view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device=device).view(1,2,1,1,1)
    del p
    decoder=load_autoencoder(ae_path,device)
    before={k:v.detach().cpu().clone() for k,v in decoder.state_dict().items()}
    projected=highpass_project(residual)
    predicted=decoder.decode((upsample_blocks(low)+projected)*ps+pm)
    region=torch.from_numpy(masks['outside_gt8']).to(device)[None,None]
    target=torch.from_numpy(normalized).to(device)[None,None]
    loss=(predicted-target).abs()[region].mean()
    loss.backward()
    gradient=residual.grad
    finite=bool(torch.isfinite(gradient).all())
    norm=float(gradient.norm());qmax=float(downsample_blocks(gradient).abs().max())
    unchanged=all(torch.equal(v.detach().cpu(),before[k]) for k,v in decoder.state_dict().items())
    no_parameter_grad=all(v.grad is None for v in decoder.parameters())
    if not finite or norm<=0 or not unchanged or not no_parameter_grad or qmax>=1e-5:
        raise RuntimeError('Backward contract failed')
    result={'status':'PASS_BACKWARD_FEASIBILITY_ONLY','optimizer_steps':0,'weights_unchanged':unchanged,
        'frozen_decoder_parameter_grad_absent':no_parameter_grad,'residual_gradient_finite':finite,
        'residual_gradient_l2':norm,'residual_gradient_blockmean_max_abs':qmax,
        'proxy_background_l1':float(loss.detach()),'peak_gpu_gb':torch.cuda.max_memory_allocated()/1024**3,
        'val_test_images_used':0,'mask_status':'train source-support-derived diagnostic proxy, not validated anatomy',
        'claim_boundary':'Verifies gradient plumbing only; no UNet training, clinical improvement or repaired checkpoint.',
        'script_sha256':sha(Path(__file__))}
    args.out.parent.mkdir(parents=True,exist_ok=True);dump(args.out,result)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
