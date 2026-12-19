#!/usr/bin/env python3
"""Train the independent Step19E decoded-edge guided deterministic refiner."""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
STEP19D_ROOT = STEP_ROOT.parent / "19d_deterministic_paired_high_frequency_refiner"
STEP19D_SCRIPTS = STEP19D_ROOT / "scripts"
STEP19B_SCRIPTS = STEP_ROOT.parent / "19b_external_anatomy_generation/scripts"
for path in (STEP19D_SCRIPTS, STEP19B_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from refiner_common import (  # noqa: E402
    FORMAL_SEEDS,
    STEP19C_ROOT,
    DeterministicHigh64Refiner,
    high64_scale,
    low32_normalization,
    model_config,
    paired_refiner_loss,
    project_q2,
    repo_path,
    upsample_blocks,
    verify_inputs,
)
from audit_stage1_low16 import load_autoencoder  # noqa: E402
from common import atomic_torch_save, set_global_seed, sha256_file, torch_load_compatible, write_json  # noqa: E402
from three_scale_common import load_json  # noqa: E402

STAGE = "step19e_decoded_edge_guided_refiner_v1"
FORMAL_SEEDS = (20260740,)


class PairedDataset(Dataset):
    def __init__(self, payload: Dict[str, Any], indices: List[int]):
        self.payload = payload
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        source = self.indices[item]
        return (
            self.payload["low32_targets"][source],
            self.payload["high_residual64_targets"][source],
            self.payload["conditions_64"][source],
            torch.tensor(source),
        )


def flip_batch(low, target, condition, probability):
    if probability <= 0:
        return low, target, condition
    selected = torch.rand((low.shape[0],), device=low.device) < probability
    if selected.any():
        low, target, condition = low.clone(), target.clone(), condition.clone()
        low[selected] = torch.flip(low[selected], dims=(2,))
        target[selected] = torch.flip(target[selected], dims=(2,))
        condition[selected] = torch.flip(condition[selected], dims=(2,))
    return low, target, condition


def gradient_l1(left, right):
    return torch.stack([F.l1_loss(left.diff(dim=axis), right.diff(dim=axis)) for axis in (2, 3, 4)]).mean()


def gradient_energy(value):
    return torch.stack([value.diff(dim=axis).abs().mean() for axis in (2, 3, 4)]).mean()


def high_frequency_l1(left, right):
    left_hp = left - F.avg_pool3d(left, 3, 1, 1)
    right_hp = right - F.avg_pool3d(right, 3, 1, 1)
    return F.l1_loss(left_hp, right_hp)


def decode(ae, parent_normalized, parent_mean, parent_std, training):
    latent = parent_normalized * parent_std + parent_mean
    if training and torch.is_grad_enabled():
        return checkpoint(ae.decode, latent, use_reentrant=False)
    return ae.decode(latent)


def decoded_terms(ae, prediction_raw, target_raw, low, parent_mean, parent_std, training):
    parent = upsample_blocks(low, 2)
    predicted_mri = decode(ae, parent + prediction_raw, parent_mean, parent_std, training)
    with torch.no_grad():
        target_mri = decode(ae, parent + target_raw, parent_mean, parent_std, False)
    pred_energy = gradient_energy(predicted_mri)
    target_energy = gradient_energy(target_mri).detach()
    return {
        "decoded_mae": F.l1_loss(predicted_mri, target_mri),
        "decoded_gradient_l1": gradient_l1(predicted_mri, target_mri),
        "decoded_high_frequency_l1": high_frequency_l1(predicted_mri, target_mri),
        "decoded_gradient_energy_error": (pred_energy - target_energy).abs(),
        "decoded_gradient_energy": pred_energy.detach(),
        "target_decoded_gradient_energy": target_energy,
    }


def row_values(values):
    return {key: float(value.detach().cpu()) for key, value in values.items()}


def mean_rows(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def train_epoch(model, ema, ae, loader, optimizer, scaler, low_mean, low_std, residual_scale,
                parent_mean, parent_std, device, args):
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    rows = []
    max_batches = len(loader) if args.limit_train_batches == 0 else min(len(loader), args.limit_train_batches)
    for batch_index, (low, target_raw, condition, _) in enumerate(loader):
        if batch_index >= max_batches:
            break
        low = low.to(device, non_blocking=True).float()
        target_raw = target_raw.to(device, non_blocking=True).float()
        condition = condition.to(device, non_blocking=True).float()
        low, target_raw, condition = flip_batch(low, target_raw, condition, args.flip_probability)
        target_normalized = project_q2(target_raw / residual_scale)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            prediction = model((low - low_mean) / low_std, condition)
            latent = paired_refiner_loss(
                prediction, target_normalized, condition, residual_scale,
                args.gradient_weight, args.correlation_weight,
                args.outside_support_weight, args.charbonnier_epsilon,
            )
            raw_prediction = project_q2(prediction) * residual_scale
            decoded = decoded_terms(ae, raw_prediction, target_raw, low, parent_mean, parent_std, True)
            total = (
                latent["total"]
                + args.decoded_mae_weight * decoded["decoded_mae"]
                + args.decoded_gradient_weight * decoded["decoded_gradient_l1"]
                + args.decoded_high_frequency_weight * decoded["decoded_high_frequency_l1"]
                + args.decoded_energy_weight * decoded["decoded_gradient_energy_error"]
            )
            losses = {**latent, **decoded, "total": total}
        group_start = (batch_index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
        group_size = min(args.gradient_accumulation_steps, max_batches - group_start)
        scaler.scale(total / group_size).backward()
        if (batch_index + 1) % args.gradient_accumulation_steps == 0 or batch_index + 1 == max_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()): ep.lerp_(p, 1.0 - args.ema_decay)
                for eb, mb in zip(ema.buffers(), model.buffers()): eb.copy_(mb)
        rows.append(row_values(losses))
    if not rows:
        raise RuntimeError("No Step19E training batches were processed.")
    return mean_rows(rows)


@torch.inference_mode()
def validate(model, ae, loader, low_mean, low_std, residual_scale, parent_mean, parent_std, device, args):
    model.eval(); rows = []
    max_batches = len(loader) if args.limit_val_batches == 0 else min(len(loader), args.limit_val_batches)
    for batch_index, (low, target_raw, condition, _) in enumerate(loader):
        if batch_index >= max_batches: break
        low = low.to(device).float(); target_raw = target_raw.to(device).float(); condition = condition.to(device).float()
        target_normalized = project_q2(target_raw / residual_scale)
        prediction = model((low - low_mean) / low_std, condition)
        latent = paired_refiner_loss(prediction, target_normalized, condition, residual_scale,
                                      args.gradient_weight, args.correlation_weight,
                                      args.outside_support_weight, args.charbonnier_epsilon)
        decoded = decoded_terms(ae, project_q2(prediction) * residual_scale, target_raw, low, parent_mean, parent_std, False)
        total = (latent["total"] + args.decoded_mae_weight * decoded["decoded_mae"]
                 + args.decoded_gradient_weight * decoded["decoded_gradient_l1"]
                 + args.decoded_high_frequency_weight * decoded["decoded_high_frequency_l1"]
                 + args.decoded_energy_weight * decoded["decoded_gradient_energy_error"])
        rows.append(row_values({**latent, **decoded, "total": total}))
    if not rows: raise RuntimeError("No Step19E validation batches were processed.")
    return mean_rows(rows)


def make_scaler(device, enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try: return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError: return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train(args):
    if args.formal and args.seed not in FORMAL_SEEDS:
        raise RuntimeError("Formal Step19E seed must be one of %r." % (FORMAL_SEEDS,))
    if args.formal and (args.max_train_cases or args.max_val_cases or args.limit_train_batches or args.limit_val_batches):
        raise RuntimeError("Formal Step19E cannot limit cases or batches.")
    gate = load_json(args.step19d_gate)
    if gate.get("status") != "FAIL" or gate.get("numeric_status") != "NUMERIC_FAIL_RETAIN_STEP16C_BASELINE" or gate.get("test_used") is not False:
        raise RuntimeError("Step19D failure gate is not the frozen redesign trigger.")
    run_dir = args.output_dir / args.run_name
    if run_dir.exists() and any(run_dir.iterdir()): raise RuntimeError("Non-empty output: %s" % run_dir)
    set_global_seed(args.seed, True)
    verified = verify_inputs(args.dataset, args.build_summary, args.dataset_audit, args.diagnosis_gate, args.baseline_gate, args.baseline_samples)
    payload = verified["payload"]; train_indices = verified["train_indices"][: args.max_train_cases or None]; val_indices = verified["val_indices"][: args.max_val_cases or None]
    train_loader = DataLoader(PairedDataset(payload, train_indices), batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    val_loader = DataLoader(PairedDataset(payload, val_indices), batch_size=args.validation_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    device = torch.device(args.device); low_mean, low_std = low32_normalization(payload, device); residual_scale = high64_scale(payload, device)
    parent = payload["normalization"]["parent"]; parent_mean = torch.as_tensor(parent["channel_mean"], dtype=torch.float32, device=device).view(1,2,1,1,1); parent_std = torch.as_tensor(parent["channel_std"], dtype=torch.float32, device=device).view(1,2,1,1,1)
    ae = load_autoencoder(args.autoencoder, device)
    model = DeterministicHigh64Refiner(base_channels=args.base_channels, dropout=args.dropout, use_checkpoint=args.activation_checkpointing).to(device)
    init_hash = None
    if args.init_checkpoint:
        init_hash = sha256_file(args.init_checkpoint); init = torch_load_compatible(args.init_checkpoint, "cpu"); model.load_state_dict(init["ema_model_state"], strict=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False); optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.gradient_accumulation_steps)); scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1,args.epochs*steps_per_epoch), eta_min=args.learning_rate*args.minimum_learning_rate_fraction); scaler = make_scaler(device, args.amp and device.type=="cuda")
    (run_dir/"checkpoints").mkdir(parents=True, exist_ok=False); history=[]; best=math.inf; best_epoch=-1; stale=0
    for epoch in range(1,args.epochs+1):
        tr=train_epoch(model,ema,ae,train_loader,optimizer,scaler,low_mean,low_std,residual_scale,parent_mean,parent_std,device,args)
        for _ in range(steps_per_epoch): scheduler.step()
        va=validate(ema,ae,val_loader,low_mean,low_std,residual_scale,parent_mean,parent_std,device,args); score=va["total"]
        history.append({"epoch":epoch,"train":tr,"validation":va,"selection_score":score,"learning_rate":float(optimizer.param_groups[0]["lr"])})
        print("[epoch %d] train=%.6f val=%.6f dec_grad=%.6f energy_err=%.6f"%(epoch,tr["total"],score,va["decoded_gradient_l1"],va["decoded_gradient_energy_error"]),flush=True)
        state={"stage":STAGE,"status":"FORMAL_CHECKPOINT" if args.formal else "SMOKE_CHECKPOINT_NOT_QUALITY_EVIDENCE","epoch":epoch,"model_state":model.state_dict(),"ema_model_state":ema.state_dict(),"model_config":model_config(model),"loss_config":{k:getattr(args,k) for k in ("decoded_mae_weight","decoded_gradient_weight","decoded_high_frequency_weight","decoded_energy_weight","gradient_weight","correlation_weight","outside_support_weight")},"warm_start_checkpoint_sha256":init_hash,"evidence_hashes":verified["evidence_hashes"],"step19d_gate_sha256":sha256_file(args.step19d_gate),"autoencoder_sha256":sha256_file(args.autoencoder),"test_access_authorized":False,"test_used":False}
        if score < best-args.min_delta: best=score; best_epoch=epoch; stale=0; atomic_torch_save(state,run_dir/"checkpoints/best.pt")
        else: stale+=1
        if epoch==args.epochs or epoch%args.save_every==0: atomic_torch_save(state,run_dir/("checkpoints/epoch_%04d.pt"%epoch))
        if stale>=args.patience_evaluations: print("[early-stop] patience=%d"%args.patience_evaluations,flush=True); break
    checkpoint_path=run_dir/"checkpoints/best.pt"; write_json(run_dir/"training_history.json",history); write_json(run_dir/"run_contract.json",{"stage":STAGE,"formal":bool(args.formal),"run_name":args.run_name,"seed":args.seed,"model_config":model_config(model),"training_pair":"same_subject_true_low32_to_true_high_residual64","decoded_supervision":"frozen_transfer_ae_mri_mae_gradient_high_frequency_energy","warm_start_checkpoint_sha256":init_hash,"step19d_gate_sha256":sha256_file(args.step19d_gate),"autoencoder_sha256":sha256_file(args.autoencoder),"quality_claim_authorized":False,"test_access_authorized":False,"test_used":False}); write_json(run_dir/"training_summary.json",{"status":"STEP19E_ORACLE_TRAINING_COMPLETE_REQUIRES_VALIDATION" if args.formal else "STEP19E_ORACLE_SMOKE_COMPLETE_NOT_QUALITY_EVIDENCE","epochs_completed":len(history),"best_epoch":best_epoch,"best_selection_score":best,"best_checkpoint":repo_path(checkpoint_path),"best_checkpoint_sha256":sha256_file(checkpoint_path),"train_case_count":len(train_indices),"val_case_count":len(val_indices),"quality_claim_authorized":False,"test_access_authorized":False,"test_used":False})
    print("[done] Step19E decoded-edge guided training -> %s"%run_dir,flush=True)


def parser():
    p=argparse.ArgumentParser(); p.add_argument("--dataset",type=Path,default=STEP19C_ROOT/"dataset/step19c_three_scale_latents.pt"); p.add_argument("--build-summary",type=Path,default=STEP19C_ROOT/"dataset/build_summary.json"); p.add_argument("--dataset-audit",type=Path,default=STEP19C_ROOT/"audit/dataset_contract/audit_summary.json"); p.add_argument("--diagnosis-gate",type=Path,default=STEP19C_ROOT/"evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json"); p.add_argument("--baseline-gate",type=Path,default=STEP19C_ROOT.parent/"16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json"); p.add_argument("--baseline-samples",type=Path,default=STEP19C_ROOT.parent/"16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt"); p.add_argument("--step19d-gate",type=Path,required=True); p.add_argument("--autoencoder",type=Path,default=STEP19C_ROOT.parent/"19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt"); p.add_argument("--init-checkpoint",type=Path,required=True); p.add_argument("--output-dir",type=Path,default=STEP_ROOT/"outputs"); p.add_argument("--run-name",required=True); p.add_argument("--formal",action="store_true"); p.add_argument("--epochs",type=int,default=100); p.add_argument("--batch-size",type=int,default=1); p.add_argument("--validation-batch-size",type=int,default=1); p.add_argument("--gradient-accumulation-steps",type=int,default=1); p.add_argument("--base-channels",type=int,default=24); p.add_argument("--dropout",type=float,default=0.05); p.add_argument("--learning-rate",type=float,default=2e-5); p.add_argument("--minimum-learning-rate-fraction",type=float,default=0.1); p.add_argument("--weight-decay",type=float,default=1e-5); p.add_argument("--grad-clip",type=float,default=1.0); p.add_argument("--ema-decay",type=float,default=0.995); p.add_argument("--charbonnier-epsilon",type=float,default=1e-3); p.add_argument("--gradient-weight",type=float,default=0.5); p.add_argument("--correlation-weight",type=float,default=0.1); p.add_argument("--outside-support-weight",type=float,default=0.1); p.add_argument("--decoded-mae-weight",type=float,default=0.5); p.add_argument("--decoded-gradient-weight",type=float,default=2.0); p.add_argument("--decoded-high-frequency-weight",type=float,default=1.0); p.add_argument("--decoded-energy-weight",type=float,default=4.0); p.add_argument("--flip-probability",type=float,default=0.25); p.add_argument("--patience-evaluations",type=int,default=15); p.add_argument("--min-delta",type=float,default=1e-6); p.add_argument("--save-every",type=int,default=25); p.add_argument("--max-train-cases",type=int,default=0); p.add_argument("--max-val-cases",type=int,default=0); p.add_argument("--limit-train-batches",type=int,default=0); p.add_argument("--limit-val-batches",type=int,default=0); p.add_argument("--seed",type=int,required=True); p.add_argument("--num-workers",type=int,default=0); p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--amp",action="store_true",default=False); p.add_argument("--no-amp",dest="amp",action="store_false"); p.add_argument("--activation-checkpointing",action="store_true",default=True); p.add_argument("--no-activation-checkpointing",dest="activation_checkpointing",action="store_false"); return p

if __name__=="__main__": train(parser().parse_args())
