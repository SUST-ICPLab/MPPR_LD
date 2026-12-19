"""Fit-only regional residual analysis of the completed gated adapter."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from scipy import ndimage
from server_diagnosis import dump,sha
from repair_decoder_trial import protocol,torch_read,tail_model,private_path
from repair_gated_trial import setup,base_model,cache_item,gate_tensor,BoundaryAdapter


def run(a):
    setup();private_path(a.out)
    if a.out.exists():raise RuntimeError('Refusing overwrite')
    spec=protocol(a.trial);ae=base_model(a)
    model=BoundaryAdapter(tail_model(ae));checkpoint=torch_read(a.trial/'B3_boundary_seed20260920/head.pt')
    if checkpoint['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Checkpoint mismatch')
    model.delta.load_state_dict(checkpoint['delta_state']);rows=[]
    with torch.no_grad():
        for n,i in enumerate([0,4,8,12,16,20,24,28],1):
            item=cache_item(spec,spec['splits']['fit'][i],'fit');gate=gate_tensor(item);f=item['features'][None].cuda()
            base=torch.tanh(ae.decoder[-2](f))[0,0].cpu().numpy();pred=model(f,gate)[0,0].cpu().numpy()
            correction=(.15*torch.tanh(model.delta(f)/.15))[0,0].cpu().numpy()
            target=item['target'][0].numpy();env=item['envelope'].numpy().astype(bool)
            g=gate[0,0].cpu().numpy();band=item['boundary'][0].numpy().astype(bool)
            row={}
            for label,mask in [('inner',band&env),('outer',band&~env),('all_boundary',band)]:
                residual=target-base;actual=pred-base
                row[label+'_l1_ratio']=float(np.abs(pred-target)[mask].mean()/np.abs(base-target)[mask].mean())
                row[label+'_base_signed_error']=float((base-target)[mask].mean())
                row[label+'_candidate_signed_error']=float((pred-target)[mask].mean())
                row[label+'_correction_mean']=float(actual[mask].mean())
                row[label+'_error_correction_correlation']=float(np.corrcoef(residual[mask],actual[mask])[0,1])
            editable=g>0
            row['saturated_editable_fraction']=float((np.abs(correction[editable])>.1425).mean())
            row['editable_abs_correction_median']=float(np.median(abs(pred-base)[editable]))
            # Gradient mismatch against paired reference; no target-free sharpness score.
            target_grad=np.stack(np.gradient(target));base_grad=np.stack(np.gradient(base));pred_grad=np.stack(np.gradient(pred))
            row['paired_boundary_gradient_l1_ratio']=float(abs(pred_grad-target_grad)[:,band].mean()/abs(base_grad-target_grad)[:,band].mean())
            rows.append(row);print(f'FIT RESIDUAL {n}/8',flush=True)
    if not np.isfinite(np.array([list(r.values()) for r in rows])).all():raise RuntimeError('Nonfinite diagnosis')
    dump(a.out,{'status':'FIT_ONLY_COMPLETED_ADAPTER_DIAGNOSIS','n_fit_sources':8,
        'protocol_sha256':sha(a.trial/'PROTOCOL.json'),
        'metrics':{k:{'median':float(np.median([r[k] for r in rows])),'min':float(min(r[k] for r in rows)),
                       'max':float(max(r[k] for r in rows))} for k in rows[0]}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
