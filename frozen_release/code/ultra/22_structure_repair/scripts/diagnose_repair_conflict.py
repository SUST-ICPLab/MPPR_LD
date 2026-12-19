"""Fit-only loss conflict analysis; no optimizer or holdout access."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from server_diagnosis import dump,sha,AE_HASH,load_autoencoder
from repair_decoder_trial import setup,protocol,torch_read,tail_model,roi_mean,full_loss,private_path


def run(a):
    setup();private_path(a.out)
    if a.out.exists():raise RuntimeError('Refusing overwrite')
    spec=protocol(a.trial)
    sources=[spec['splits']['fit'][i] for i in [0,4,8,12,16,20,24,28]]
    path=a.asset_root/'code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt'
    if sha(path)!=AE_HASH:raise RuntimeError('AE mismatch')
    ae=load_autoencoder(path,torch.device('cuda'));head=tail_model(ae).requires_grad_(True);del ae
    before={k:v.detach().clone() for k,v in head.state_dict().items()};rows=[]
    for source in sources:
        item=torch_read(a.trial/'cache'/f'{source}.pt')
        if item['split']!='fit':raise RuntimeError('Scope violation')
        batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        prediction=torch.tanh(head(item['features'][None].cuda()));error=(prediction-batch['target']).abs()
        losses={k:roi_mean(error,batch[k]) for k in ['lesion','boundary','far','interior']}
        losses['original']=full_loss(prediction,batch,'B1_original')[0]
        grads={k:torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss,tuple(head.parameters()),retain_graph=True)]) for k,loss in losses.items()}
        row={}
        for k,g in grads.items():
            row[k+'_grad_norm']=float(g.norm());row[k+'_loss']=float(losses[k].detach())
            if k!='boundary':row['boundary_cosine_'+k]=float(torch.nn.functional.cosine_similarity(g,grads['boundary'],dim=0))
        rows.append(row)
    if any(not torch.equal(before[k],v) for k,v in head.state_dict().items()):raise RuntimeError('Unexpected update')
    result={'status':'FIT_ONLY_GRADIENT_DIAGNOSIS_NO_UPDATES','n_fit_sources':len(rows),
        'selection':'fit positions 0,4,8,12,16,20,24,28 fixed before gradient evaluation; two per lesion-size stratum',
        'protocol_sha256':sha(a.trial/'PROTOCOL.json'),'metrics':{},
        'interpretation':'Negative cosine means the infinitesimal boundary descent direction increases the other loss; not a finite-step efficacy claim.'}
    for k in rows[0]:
        x=np.array([r[k] for r in rows]);result['metrics'][k]={'median':float(np.median(x)),'min':float(x.min()),'max':float(x.max())}
        if '_cosine_' in k:result['metrics'][k]['conflicting_cases']=int((x<0).sum())
    dump(a.out,result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
