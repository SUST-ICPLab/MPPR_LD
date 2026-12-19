"""Matched private QC including worst measured conditional-adapter cases."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
from server_diagnosis import dump,sha,upsample_blocks
from repair_decoder_trial import protocol,private_path,torch_read,tail_model
import repair_gated_trial as shared
from repair_sideaware_trial import SideAwareAdapter,signed_gate
from repair_geometry_trial import GeometryAdapter
from preview_repair_trial import panel
from independent_boundary_metrics import otsu_contour


def run(a):
    shared.setup();private_path(a.out);a.out.mkdir(exist_ok=False)
    spec=protocol(a.trial);report=a.trial/f'evaluation_{a.split}_seed{a.seed}'
    complete=json.loads((report/'COMPLETE.json').read_text())
    pair=pd.read_csv(report/'PAIRED_CASES.csv',dtype={'source':str});gen=pd.read_csv(report/'GENERATED_CASES.csv',dtype={'source':str})
    sources=spec['splits'][a.split][:3].copy();selection={}
    for label,frame,metrics in [('paired',pair,['lesion_l1','boundary_l1']),('generated',gen,['independent_asd_vox','outer_absolute_error'])]:
        b=frame[frame.arm=='B0'].set_index('source');c=frame[frame.arm==a.arm].set_index('source').loc[b.index]
        for m in metrics:
            for measure,source in [('ratio',(c[m]/np.maximum(b[m],1e-8)).idxmax()),('absolute',c[m].idxmax())]:
                selection[f'{label}_{m}_{measure}']=source
                if source not in sources:sources.append(source)
    ae=shared.base_model(a)
    side='sideaware_implementation_sha256' in spec
    model_class=GeometryAdapter if 'geometry_implementation_sha256' in spec else (SideAwareAdapter if side else shared.BoundaryAdapter)
    gate_factory=signed_gate if side else shared.gate_tensor
    if 'transport_implementation_sha256' in spec:
        from repair_transport_trial import TransportAdapter,transport_gate
        if sha(Path(__file__).with_name('repair_transport_trial.py'))!=spec['transport_implementation_sha256']:
            raise RuntimeError('Transport preview implementation changed')
        model_class=TransportAdapter;gate_factory=transport_gate
    if 'nonlinear_implementation_sha256' in spec:
        from repair_nonlinear_trial import NonlinearAdapter
        if sha(Path(__file__).with_name('repair_nonlinear_trial.py'))!=spec['nonlinear_implementation_sha256']:
            raise RuntimeError('Nonlinear preview implementation changed')
        model_class=NonlinearAdapter
    model=model_class(tail_model(ae))
    ck=torch_read(a.trial/f'{a.arm}_seed{a.seed}'/'head.pt')
    if ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Checkpoint mismatch')
    model.delta.load_state_dict(ck['delta_state']);model.eval()
    base=a.asset_root/'code/ultra';gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    if sha(gp)!=complete['generated_payload_sha256']:raise RuntimeError('Generated payload changed')
    g=torch_read(gp);lookup={str(m['subject_id']):i for i,m in enumerate(g['metadata'])}
    p=torch_read(base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt')
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1);del p
    with torch.no_grad():
        for n,source in enumerate(sources,1):
            item=shared.cache_item(spec,source,a.split);gate=gate_factory(item)
            f=item['features'][None].cuda();i=lookup[source]
            latent=(upsample_blocks(g['lesion_generated_low'][i,0:1])+g['lesion_generated_residual'][i,0:1]).cuda()*ps+pm
            gf=ae.decoder[:-2](ae.conv_decode(latent))
            arrays={'real':item['target'][0].numpy(),'B0 AE':torch.tanh(ae.decoder[-2](f))[0,0].cpu().numpy(),
                'candidate AE':model(f,gate)[0,0].cpu().numpy(),'B0 generated':torch.tanh(ae.decoder[-2](gf))[0,0].cpu().numpy(),
                'candidate generated':model(gf,gate)[0,0].cpu().numpy()}
            lesion=item['lesion'][0].numpy().astype(bool);env=item['envelope'].numpy()
            indices=[int(lesion.sum(axis=tuple(j for j in range(3) if j!=axis)).argmax()) for axis in range(3)]
            panel(a.out/f'case_{n}_center.png',arrays,env,lesion,[64]*3)
            panel(a.out/f'case_{n}_lesion.png',arrays,env,lesion,indices)
            # Separate each operator's extracted mask rather than overlaying a
            # reference outline and pretending it is the output contour.
            contours={label:otsu_contour(x)[0].astype(np.float32)*2-1 for label,x in arrays.items()}
            panel(a.out/f'case_{n}_contours.png',contours,otsu_contour(arrays['real'])[0],lesion,[64]*3)
            print(f'CONDITIONAL QC {n}/{len(sources)}',flush=True)
    dump(a.out/'QC_MANIFEST_PRIVATE.json',dict(sources=sources,selection=selection,arm=a.arm,split=a.split,seed=a.seed,
        display='Fixed [-1,1]; source support orange, lesion cyan; contours panel shows independently extracted output masks. Agent descriptive QC, not expert blinded review.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--arm',default='B3_boundary');p.add_argument('--split',choices=['tune','audit'],required=True)
    p.add_argument('--seed',type=int,default=20260920);run(p.parse_args())
