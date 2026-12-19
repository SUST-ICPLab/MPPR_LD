"""Private matched B0/candidate QC on fixed and worst metric cases."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
from PIL import Image,ImageDraw
from scipy import ndimage
from server_diagnosis import load_autoencoder,upsample_blocks,dump,sha,AE_HASH
from repair_decoder_trial import setup,protocol,private_path,torch_read,tail_model


def panel(path,arrays,envelope,lesion,indices):
    size=200;canvas=Image.new('RGB',(len(arrays)*size,3*(size+30)),'black');draw=ImageDraw.Draw(canvas)
    for axis,index in enumerate(indices):
        edge=np.rot90(np.take(envelope, index,axis=axis));edge=edge^ndimage.binary_erosion(edge)
        le=np.rot90(np.take(lesion,index,axis=axis));le=le^ndimage.binary_erosion(le)
        for col,(label,array) in enumerate(arrays.items()):
            x=np.rot90(np.take(array,index,axis=axis));gray=np.clip((x+1)*127.5,0,255).astype(np.uint8)
            rgb=np.repeat(gray[...,None],3,axis=2);rgb[edge]=[255,100,40];rgb[le]=[0,230,200]
            y=axis*(size+30);canvas.paste(Image.fromarray(rgb).resize((size,size)),(col*size,y+30))
            draw.text((col*size+3,y+3),label,fill='white');draw.text((col*size+3,y+15),f'axis {axis} slice {index}',fill='white')
    canvas.save(path)


def run(a):
    setup();private_path(a.out);a.out.mkdir(exist_ok=False)
    spec=protocol(a.trial);report=a.trial/f'evaluation_{a.split}_seed{a.seed}'
    if not (report/'COMPLETE.json').exists():raise RuntimeError('Wait for complete evaluation')
    frame=pd.read_csv(report/'PAIRED_CASES.csv',dtype={'source':str})
    b=frame[frame.arm=='B0'].set_index('source');c=frame[frame.arm==a.arm].set_index('source').loc[b.index]
    sources=list(spec['splits'][a.split][:3]);worst={}
    for metric in ['lesion_l1','boundary_l1','interior_l1']:
        source=(c[metric]/b[metric]).idxmax();worst[metric]=source
        if source not in sources:sources.append(source)
    base=a.asset_root/'code/ultra';ae_path=base/'14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt'
    if sha(ae_path)!=AE_HASH:raise RuntimeError('Base identity mismatch')
    ae=load_autoencoder(ae_path,torch.device('cuda'));head=tail_model(ae)
    ck=torch_read(a.trial/f'{a.arm}_seed{a.seed}'/'head.pt')
    if ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Protocol mismatch')
    head.load_state_dict(ck['head_state'])
    gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    g=torch_read(gp)
    if g['test_used'] is not False or any(m['split']!='train' for m in g['metadata']):raise RuntimeError('Scope mismatch')
    lookup={str(m['subject_id']):i for i,m in enumerate(g['metadata'])}
    p=torch_read(base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt')
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1);del p
    with torch.no_grad():
        for n,source in enumerate(sources,1):
            item=torch_read(a.trial/'cache'/f'{source}.pt');f=item['features'][None].cuda();i=lookup[source]
            low=g['lesion_generated_low'][i,0:1];res=g['lesion_generated_residual'][i,0:1]
            gf=ae.decoder[:-2](ae.conv_decode((upsample_blocks(low)+res).cuda()*ps+pm))
            arrays={'real':item['target'][0].numpy(),'B0 AE':torch.tanh(ae.decoder[-2](f))[0,0].cpu().numpy(),
                'candidate AE':torch.tanh(head(f))[0,0].cpu().numpy(),'B0 generated':torch.tanh(ae.decoder[-2](gf))[0,0].cpu().numpy(),
                'candidate generated':torch.tanh(head(gf))[0,0].cpu().numpy()}
            lesion=item['lesion'][0].numpy().astype(bool);envelope=item['envelope'].numpy().astype(bool)
            # The maximal lesion-area plane along each axis guarantees visible annotation.
            lesion_indices=[int(lesion.sum(axis=tuple(j for j in range(3) if j!=axis)).argmax()) for axis in range(3)]
            panel(a.out/f'case_{n}_center.png',arrays,envelope,lesion,[64]*3)
            panel(a.out/f'case_{n}_lesion.png',arrays,envelope,lesion,lesion_indices)
            print(f'QC {n}/{len(sources)}',flush=True)
    dump(a.out/'QC_MANIFEST_PRIVATE.json',{'sources':sources,'first_three_preselected':spec['splits'][a.split][:3],
        'worst_ratio_sources':worst,'arm':a.arm,'seed':a.seed,'split':a.split,
        'display':'Fixed [-1,1] window; orange source proxy contour, cyan source lesion. Descriptive agent QC, not blinded expert assessment.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--arm',required=True);p.add_argument('--split',choices=['tune','audit'],required=True)
    p.add_argument('--seed',type=int,default=20260920);run(p.parse_args())
