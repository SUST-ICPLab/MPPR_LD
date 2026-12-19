"""Compare portable loader with accepted loader on all five existing inputs of one case."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from portable_model import ROOT,load
from load_verified_structure_repair import load_verified_decoder
from server_diagnosis import sha
p,n=load();accept=ROOT/'evidence/ENGINEERING_ACCEPTANCE_ORIGINAL.json';r,rn=load_verified_decoder(accept);assert n==rn
m=json.loads((ROOT/'inputs/CASE_MAPPING_PRIVATE.json').read_text())[0];z=np.load(ROOT/m['condition_path']);g=torch.load(ROOT/'inputs/existing_synthetic_latents.pt',map_location='cpu',weights_only=False);pair=torch.load(ROOT/m['paired_path'],map_location='cpu',weights_only=False);i=m['generated_index']
entries=[('paired','paired',pair['low'],pair['residual'])]+[(f'{b}{v}','generated',g[b+'_generated_low'][i,v:v+1],g[b+'_generated_residual'][i,v:v+1]) for b in ['lesion','null'] for v in [0,1]]
rows=[]
for name,purpose,low,residual in entries:
 args=(low,residual,n['channel_mean'],n['channel_std'],z['raw_source_support'],z['lesion'][0])
 a,ac=p.decode_multiscale(*args,purpose=purpose);b,bc=r.decode_multiscale(*args,purpose=purpose);assert torch.equal(a,b) and ac==bc
 rows.append({'input':name,'output_maxabs':0.,'checks_exact':True})
(ROOT/'verification/PORTABLE_ACCEPTED_PARITY.json').write_text(json.dumps({'status':'PASS','case':m['case'],'inputs':rows,'normalization_exact':True,'accepted_head_sha256':sha(ROOT/'models/repair_head.pt'),'scope':'Loader integration only; not new quality evaluation'},indent=2))
print('PARITY PASS',flush=True)
