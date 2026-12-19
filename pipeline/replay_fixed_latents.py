"""Optional replay of the exact existing draw seeds; never selects a new seed."""
from pathlib import Path
import json,sys,argparse
from portable_model import ROOT
import torch
sys.path.insert(0,str(ROOT/'frozen_release/code/ultra/20_generation_parameter_evaluation/scripts'))
from step20_common import load_stage1,load_stage2,sample_stage1,sample_stage2,null_conditions,low_normalization,residual_scale
from server_diagnosis import sha
from repair_decoder_trial import setup
def run():
 a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);a.add_argument('--check-models',action='store_true');args=a.parse_args()
 if args.output.exists():raise FileExistsError(args.output)
 setup();device=torch.device('cuda');c=json.loads((ROOT/'BUNDLE_CONTRACT.json').read_text());g=torch.load(ROOT/'inputs/existing_synthetic_latents.pt',map_location='cpu',weights_only=False)
 assert sha(ROOT/'inputs/existing_synthetic_latents.pt')==c['generated_sha256']
 n={'normalization':json.loads((ROOT/'inputs/GENERATOR_NORMALIZATION.json').read_text())};mean,std=low_normalization(n,device);rms=residual_scale(n,device);sel=g['selected_candidate'];out={}
 if args.check_models:
  for role,loader in [('stage1_seed20260724',load_stage1),('stage1_seed20260725',load_stage1),('stage2_seed20260727',load_stage2)]:
   item=c['models'][role];model,schedule,metadata=loader(ROOT/item['path'],item['sha256'],device)
   out[role]={'loaded':True,'parameters':sum(v.numel() for v in model.parameters()),'sha256':item['sha256']};del model;torch.cuda.empty_cache()
  args.output.write_text(json.dumps({'status':'PASS','models':out,'normalization_valid':True,'sampling_performed':False},indent=2));return
 for branch in ['lesion','null']:
  cond16=g['conditions_16'] if branch=='lesion' else null_conditions(g['conditions_16']);cond64=g['conditions_64'] if branch=='lesion' else null_conditions(g['conditions_64'])
  lows=[];residuals=[]
  for v,seed in enumerate([20260724,20260725]):
   item=c['models'][f'stage1_seed{seed}'];model,schedule,_=load_stage1(ROOT/item['path'],item['sha256'],device)
   lows.append(sample_stage1(model,schedule,cond16,g['stage1_sample_seeds'][v],mean,std,device,1,sel['stage1_ddim_steps'],sel['stage1_guidance_scale']));del model;torch.cuda.empty_cache()
  item=c['models']['stage2_seed20260727'];model,schedule,_=load_stage2(ROOT/item['path'],item['sha256'],device)
  for v in [0,1]:residuals.append(sample_stage2(model,schedule,lows[v],cond64,g['stage2_sample_seeds'][v],mean,std,rms,device,1,sel['stage2_ddim_steps'],sel['stage2_guidance_scale']))
  del model;torch.cuda.empty_cache();out[branch+'_generated_low']=torch.stack(lows,1);out[branch+'_generated_residual']=torch.stack(residuals,1)
 errors={k:float((v-g[k]).abs().max()) for k,v in out.items()}
 args.output.parent.mkdir(parents=True,exist_ok=True);torch.save(out,args.output)
 args.output.with_suffix('.comparison.json').write_text(json.dumps({'maxabs_vs_existing':errors,'same_fixed_seeds':True,'batch_size':1,'note':'Hardware/library differences may affect bitwise replay; accepted exports use the frozen original latent payload.'},indent=2))
 print(errors)
if __name__=='__main__':run()
