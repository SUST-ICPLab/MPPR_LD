"""Decode existing frozen inputs only. Explicit source-assisted working-grid outputs."""
from pathlib import Path
import argparse,json,csv,time
import numpy as np
import torch
import nibabel as nib
from portable_model import ROOT,load
from server_diagnosis import sha,upsample_blocks,write_working_copy
from structure_repair_inference import condition_geometry
def run():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'exports');p.add_argument('--smoke',action='store_true');args=p.parse_args()
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 decoder,norm=load();contract=json.loads((ROOT/'BUNDLE_CONTRACT.json').read_text())
 gp=ROOT/'inputs/existing_synthetic_latents.pt';assert sha(gp)==contract['generated_sha256']
 g=torch.load(gp,map_location='cpu',weights_only=False);mapping=json.loads((ROOT/'inputs/CASE_MAPPING_PRIVATE.json').read_text())
 assert len(mapping)==56 and g['test_used'] is False
 if args.smoke:mapping=mapping[:1]
 rows=[];diversity=[];checks=[];started=time.time()
 pm=torch.tensor(norm['channel_mean'],device='cuda').view(1,2,1,1,1);ps=torch.tensor(norm['channel_std'],device='cuda').view(1,2,1,1,1)
 for number,m in enumerate(mapping,1):
  case=m['case'];i=m['generated_index'];z=np.load(ROOT/m['condition_path']);support=z['raw_source_support'];lesion=z['lesion'][0];affine=z['affine']
  paired=torch.load(ROOT/m['paired_path'],map_location='cpu',weights_only=False)
  entries=[('paired','paired',paired['low'],paired['residual'])]+[(f'{branch}_v{v}','generated',g[branch+'_generated_low'][i,v:v+1],g[branch+'_generated_residual'][i,v:v+1]) for branch in ['lesion','null'] for v in [0,1]]
  arrays={}
  for name,purpose,low,residual in entries:
   with torch.inference_mode():
    output,invariants=decoder.decode_multiscale(low,residual,norm['channel_mean'],norm['channel_std'],support,lesion,purpose=purpose)
    physical=(upsample_blocks(low)+residual).cuda()*ps+pm
    feature=decoder.autoencoder.decoder[:-2](decoder.autoencoder.conv_decode(physical))
    baseline=torch.tanh(decoder.autoencoder.decoder[-2](feature))
   a=output[0,0].cpu().numpy();b=baseline[0,0].cpu().numpy()
   arrays[name]=(b,a)
   signed,_=condition_geometry(support,lesion)
   assert np.array_equal(a[signed==0],b[signed==0]) and np.max(abs(a-b)-.15*abs(signed))<=1e-6
   for model,image in [('baseline',b),('repair19',a)]:
    dest=out/model/case/f'{name}.nii.gz';write_working_copy(dest,image,affine)
    rows.append(dict(case=case,adaptation_split=m['adaptation_split'],sample=name,purpose=purpose,model=model,path=dest.relative_to(out).as_posix(),sha256=sha(dest),min=float(image.min()),max=float(image.max()),shape='128x128x128',coordinate_units='working_voxels'))
   checks.append(dict(case=case,sample=name,protected_exact=True,cap_pass=True,**invariants))
  # Cache targets may be float64. NIfTI contract is explicitly float32;
  # original target values remain losslessly available in conditions NPZ.
  write_working_copy(out/'references'/case/'real_normalized.nii.gz',z['target'][0].astype(np.float32),affine)
  write_working_copy(out/'references'/case/'protected_lesion.nii.gz',lesion.astype(np.float32),affine)
  write_working_copy(out/'references'/case/'source_support.nii.gz',support.astype(np.float32),affine)
  band=signed!=0
  d=[abs(arrays['lesion_v0'][j]-arrays['lesion_v1'][j]) for j in [0,1]]
  diversity.append(dict(case=case,adaptation_split=m['adaptation_split'],whole_ratio=float(d[1].mean()/d[0].mean()),band_ratio=float(d[1][band].mean()/d[0][band].mean())))
  # Exact same crop/intensity range is used in later figure rendering; all slices retained here.
  print('EXPORT',number,len(mapping),round(time.time()-started,1),flush=True)
 for name,records in [('IMAGE_MANIFEST.csv',rows),('DIVERSITY_CASES.csv',diversity)]:
  with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 (out/'CHECKS.json').write_text(json.dumps(checks,indent=2))
 (out/'COMPLETE.json').write_text(json.dumps({'status':'PASS','sources':len(mapping),'final_generated_volumes':4*len(mapping),'baseline_generated_volumes':4*len(mapping),'paired_reconstructions_per_model':len(mapping),'reference_volumes':3*len(mapping),'all_nifti_roundtrips_exact':True,'protected_exact':True,'q_max':max(c['q_blockmean_maxabs'] for c in checks),'low_max':max(c['low_preservation_maxabs'] for c in checks),'new_random_samples':0,'locked_test_used':False,'elapsed_seconds':time.time()-started},indent=2))
if __name__=='__main__':run()
