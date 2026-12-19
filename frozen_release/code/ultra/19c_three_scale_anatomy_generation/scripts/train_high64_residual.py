#!/usr/bin/env python3
"""Smoke-only trainer for Step19C true-low32 to Q2 high64 residual."""

from __future__ import annotations

import argparse, copy, math, sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from high64_common import HIGH64_STAGE, High64ResidualUNet, high_scale, low32_normalization, model_config, project_q2, project_unit_noise_q2
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path
if str(STEP19B_SCRIPTS) not in sys.path: sys.path.insert(0, str(STEP19B_SCRIPTS))
from common import atomic_torch_save, downsample_blocks, set_global_seed, sha256_file, torch_load_compatible, write_json
from stage1_common import CosineVSchedule


class Dataset64(Dataset):
    def __init__(self, payload: Dict[str, Any], indices: List[int]): self.payload, self.indices = payload, indices
    def __len__(self): return len(self.indices)
    def __getitem__(self, item):
        i = self.indices[item]; return self.payload["high_residual64_targets"][i], self.payload["low32_targets"][i], self.payload["conditions_64"][i]


def verify_inputs(args):
    build, audit = load_json(args.build_summary), load_json(args.dataset_audit)
    if build.get("output_sha256") != sha256_file(args.dataset) or audit.get("status") != "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" or audit.get("flags") != [] or audit.get("dataset_sha256") != sha256_file(args.dataset) or audit.get("test_used") is not False: raise RuntimeError("High64 smoke requires the frozen Step19C dataset PASS.")
    payload = torch_load_compatible(args.dataset, "cpu")
    if (payload.get("test_isolation") or {}).get("test_physically_excluded_from_payload") is not True: raise RuntimeError("High64 input lacks test isolation.")
    return payload, audit


def run_epoch(model, ema, loader, schedule, optimizer, scale, mean, std, device, limit, train):
    model.train(train); losses=[]; context=torch.enable_grad() if train else torch.inference_mode()
    with context:
        for b,(raw,low,cond) in enumerate(loader):
            if limit and b>=limit: break
            raw,low,cond=[x.to(device).float() for x in (raw,low,cond)]; clean=project_q2(raw/scale); low=(low-mean)/std; t=torch.randint(0,schedule.timesteps,(len(clean),),device=device); noise=project_unit_noise_q2(torch.randn_like(clean)); noisy=project_q2(schedule.q_sample(clean,t,noise)); target=project_q2(schedule.v_target(clean,t,noise)); pred=project_q2(model(noisy,t,low,cond)); weight=1+2*cond[:,0:1]+2*cond[:,1:2]+0.5*cond[:,2:3]; weight=weight/weight.mean(dim=(1,2,3,4),keepdim=True).clamp_min(1e-6); loss=((pred-target).square()*weight).mean()
            if train: optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step();
            if train:
                with torch.no_grad():
                    for ep,p in zip(ema.parameters(),model.parameters()): ep.lerp_(p,0.01)
                    for eb,mb in zip(ema.buffers(),model.buffers()): eb.copy_(mb)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else math.nan


def train(args):
    if args.formal: raise RuntimeError("Formal High64 training is locked until generated-low32 OOF conditioning is implemented and audited.")
    set_global_seed(args.seed,args.deterministic); payload,audit=verify_inputs(args); device=torch.device(args.device); train_i=[int(x) for x in payload['split_indices']['train']]; val_i=[int(x) for x in payload['split_indices']['val']]; g=torch.Generator().manual_seed(args.seed); tl=DataLoader(Dataset64(payload,train_i),batch_size=args.batch_size,shuffle=True,generator=g,num_workers=0); vl=DataLoader(Dataset64(payload,val_i),batch_size=args.batch_size,shuffle=False,num_workers=0); model=High64ResidualUNet(args.base_channels,args.time_dim,args.dropout,args.attention_heads).to(device); ema=copy.deepcopy(model).eval().requires_grad_(False); opt=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4); sched=CosineVSchedule(args.timesteps,device); scale=high_scale(payload,device); mean,std=low32_normalization(payload,device); out=STEP_ROOT/'outputs'/args.run_name; out.mkdir(parents=True,exist_ok=True); (out/'checkpoints').mkdir(exist_ok=True); hist=[]; best=math.inf
    for epoch in range(1,args.epochs+1):
        tr=run_epoch(model,ema,tl,sched,opt,scale,mean,std,device,args.limit_train_batches,True); va=run_epoch(ema,ema,vl,sched,opt,scale,mean,std,device,args.limit_val_batches,False); hist.append({'epoch':epoch,'train_weighted_projected_v_mse':tr,'val_weighted_projected_v_mse':va}); print('[epoch %d] train=%.6f val=%.6f'%(epoch,tr,va),flush=True)
        if va<best: best=va; atomic_torch_save({'stage':HIGH64_STAGE,'status':'SMOKE_CHECKPOINT_NOT_FORMAL','epoch':epoch,'model_state':model.state_dict(),'ema_model_state':ema.state_dict(),'model_config':model_config(model),'dataset_sha256':sha256_file(args.dataset),'audit_summary_sha256':sha256_file(args.dataset_audit),'test_used':False},out/'checkpoints/best.pt')
    write_json(out/'training_history.json',hist); write_json(out/'run_contract.json',{'stage':HIGH64_STAGE,'formal':False,'smoke_only':True,'run_name':args.run_name,'seed':args.seed,'epochs':args.epochs,'dataset':repo_path(args.dataset),'dataset_sha256':sha256_file(args.dataset),'dataset_audit':repo_path(args.dataset_audit),'dataset_audit_sha256':sha256_file(args.dataset_audit),'model_config':model_config(model),'training_condition':'true_low32_only_smoke','generated_low32_oof_used':False,'formal_training_authorized':False,'test_used':False,'next_step':'audit_high64_smoke_then_implement_generated_low32_oof'}); (out/'SMOKE_STATUS.txt').write_text('SMOKE_PASS_NOT_FORMAL\n',encoding='utf-8'); print('[done] High64 smoke ->',out,flush=True)


def parser():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,default=STEP_ROOT/'dataset/step19c_three_scale_latents.pt'); p.add_argument('--build-summary',type=Path,default=STEP_ROOT/'dataset/build_summary.json'); p.add_argument('--dataset-audit',type=Path,default=STEP_ROOT/'audit/dataset_contract/audit_summary.json'); p.add_argument('--run-name',default='step19c_high64_q2_smoke'); p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--base-channels',type=int,default=8); p.add_argument('--time-dim',type=int,default=32); p.add_argument('--dropout',type=float,default=0.0); p.add_argument('--attention-heads',type=int,default=4); p.add_argument('--learning-rate',type=float,default=1e-4); p.add_argument('--timesteps',type=int,default=100); p.add_argument('--limit-train-batches',type=int,default=1); p.add_argument('--limit-val-batches',type=int,default=1); p.add_argument('--seed',type=int,default=20260736); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--deterministic',action='store_true',default=True); p.add_argument('--formal',action='store_true'); return p
if __name__=='__main__': train(parser().parse_args())
