"""Fit-only intensity oracle ceiling and evaluation-contour visual QC.

Oracle uses target intensities for a bound only; never exports deployable images.
"""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from server_diagnosis import dump,panels
from repair_decoder_trial import protocol,private_path
from repair_gated_trial import setup,base_model,cache_item,gate_tensor
from independent_boundary_metrics import otsu_contour,evaluate_boundary


def run(a):
    setup();private_path(a.out);a.out.mkdir(exist_ok=False)
    spec=protocol(a.trial);ae=base_model(a);rows=[]
    with torch.no_grad():
        for n,i in enumerate([0,4,8,12,16,20,24,28],1):
            source=spec['splits']['fit'][i];item=cache_item(spec,source,'fit')
            gate=gate_tensor(item)[0,0].cpu().numpy()
            b=torch.tanh(ae.decoder[-2](item['features'][None].cuda()))[0,0].cpu().numpy()
            real=item['target'][0].numpy();mask=item['boundary'][0].numpy().astype(bool)
            bound=b+np.clip(real-b,-.15*gate,.15*gate)
            error=np.abs(real-b);optim=np.abs(real-bound)
            reference,_=otsu_contour(real)
            row={'boundary_oracle_ratio':float(optim[mask].mean()/error[mask].mean()),
                'boundary_fraction_editable':float((gate[mask]>0).mean()),
                'baseline_independent_asd':evaluate_boundary(b,reference)['independent_asd_vox'],
                'oracle_independent_asd':evaluate_boundary(bound,reference)['independent_asd_vox']}
            rows.append(row)
            if n<=4:
                panels(a.out/f'fit_contour_{n}.png',{'real':real,'frozen AE':b},reference,'Evaluation-only Otsu contour; NOT expert boundary')
            print(f'BOUND {n}/8',flush=True)
    summary={'status':'FIT_ONLY_ORACLE_CEILING_NOT_REPAIR_PERFORMANCE','n_fit_sources':8,
        'claim_boundary':'An imagewise paired intensity oracle upper bound within the permission gate; no inference method, no generation improvement evidence.',
        'metrics':{k:{'median':float(np.median([r[k] for r in rows])), 'min':float(min(r[k] for r in rows)), 'max':float(max(r[k] for r in rows))} for k in rows[0]}}
    dump(a.out/'AGGREGATE.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
