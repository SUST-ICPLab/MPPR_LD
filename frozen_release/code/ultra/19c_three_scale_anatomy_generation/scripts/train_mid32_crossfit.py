#!/usr/bin/env python3
"""Train one fixed-budget leakage-free Mid32 cross-fit fold."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from mid32_common import CosineVSchedule, Mid32ResidualUNet, model_config
from mid32_crossfit_common import MID32_CROSSFIT_STAGE, MID32_CROSSFIT_TARGET_UPDATES, MID32_CROSSFIT_TRAINING_SEEDS, fit_normalization, verify_crossfit_basis
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT
from train_mid32_formal import TrainDataset, amp_scaler, capture_rng, restore_rng, run_train_epoch

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import atomic_torch_save, set_global_seed, sha256_file, torch_load_compatible, write_json  # noqa: E402
from crossfit_common import fold_indices, subject_ids  # noqa: E402
from stage1_common import clone_as_ema  # noqa: E402


def checkpoint_state(model, ema, optimizer, scheduler, scaler, history, contract, completed_updates, completed_epochs, generator):
    return {"stage": MID32_CROSSFIT_STAGE, "fold": contract["crossfit"]["heldout_fold"], "completed_optimizer_updates": completed_updates, "completed_epochs": completed_epochs, "model_state": model.state_dict(), "ema_model_state": ema.state_dict(), "optimizer_state": optimizer.state_dict(), "lr_scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(), "history": history, "run_contract": contract, "model_config": contract["model_config"], "rng_state": capture_rng(generator), "test_used": False}


def train(args: argparse.Namespace) -> None:
    if args.fold not in range(5): raise ValueError("fold must be in [0,4].")
    if not args.allow_nonstandard:
        if args.seed != MID32_CROSSFIT_TRAINING_SEEDS[args.fold] or args.target_updates != MID32_CROSSFIT_TARGET_UPDATES: raise ValueError("Formal fold seed/update budget changed.")
        registered = {"batch_size": 1, "gradient_accumulation_steps": 4, "base_channels": 40, "time_dim": 192, "attention_heads": 4, "dropout": 0.10, "learning_rate": 1e-4, "timesteps": 1000}
        if any(getattr(args, key) != value for key, value in registered.items()): raise ValueError("Formal Mid32 cross-fit architecture/training protocol changed.")
    set_global_seed(args.seed, args.deterministic); device = torch.device(args.device)
    verified = verify_crossfit_basis(args.dataset, args.build_summary, args.dataset_audit, args.smoke_audit, args.formal_input_audit, args.visual_fail_gate)
    payload = verified["payload"]; fit_indices, heldout_indices = fold_indices(payload, args.fold); train_indices = verified["train_indices"]
    oof_by_source = {source: verified["oof_low"][position] for position, source in enumerate(train_indices)}
    fit_oof = torch.stack([oof_by_source[index] for index in fit_indices]).contiguous()
    low_mean_cpu, low_std_cpu, residual_scale_cpu = fit_normalization(payload, fit_indices)
    low_mean, low_std, residual_scale = low_mean_cpu.to(device), low_std_cpu.to(device), residual_scale_cpu.to(device)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TrainDataset(payload, fit_oof, fit_indices), batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0, pin_memory=device.type == "cuda")
    updates_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    if args.target_updates % updates_per_epoch != 0: raise RuntimeError("Target update budget must end on a complete fold epoch.")
    model = Mid32ResidualUNet(args.base_channels, args.time_dim, args.dropout, args.attention_heads).to(device); ema = clone_as_ema(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.target_updates, eta_min=args.learning_rate * args.minimum_learning_rate_fraction)
    scaler = amp_scaler(device, args.amp and device.type == "cuda"); schedule = CosineVSchedule(args.timesteps, device, args.cosine_offset)
    contract = {
        "stage": MID32_CROSSFIT_STAGE, "formal": not args.allow_nonstandard, "model_config": model_config(model),
        "crossfit": {"heldout_fold": args.fold, "fit_subjects": subject_ids(payload["metadata"], fit_indices), "heldout_subjects": subject_ids(payload["metadata"], heldout_indices), "fit_count": len(fit_indices), "heldout_count": len(heldout_indices), "heldout_used_for_training": False, "heldout_used_for_checkpoint_selection": False, "official_validation_used": False, "checkpoint_selection": "fixed_optimizer_update_budget_no_validation", "target_optimizer_updates": args.target_updates, "budget_derivation": verified["budget_derivation"]},
        "training": {"seed": args.seed, "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps, "optimizer_updates_per_complete_epoch": updates_per_epoch, "learning_rate": args.learning_rate, "minimum_learning_rate_fraction": args.minimum_learning_rate_fraction, "weight_decay": args.weight_decay, "grad_clip": args.grad_clip, "ema_decay": args.ema_decay, "oof_low_probability": args.oof_low_probability, "condition_dropout": args.condition_dropout, "lesion_condition_dropout": args.lesion_condition_dropout, "left_right_flip_probability": args.left_right_flip_probability, "amp": args.amp, "deterministic": args.deterministic},
        "diffusion": {"schedule": "nichol_dhariwal_cosine", "prediction_type": "v", "timesteps": args.timesteps, "cosine_offset": args.cosine_offset, "projector": "Q2"},
        "normalization": {"fit_scope": "crossfit_fit_subjects_only", "low16_mean": low_mean_cpu.flatten().tolist(), "low16_std": low_std_cpu.flatten().tolist(), "mid_residual32_rms": residual_scale_cpu.flatten().tolist(), "residual_centering": False},
        "basis_hashes": verified["basis_hashes"], "input_hashes": verified["hashes"],
        "implementation_hashes": {"mid32_common_sha256": sha256_file(Path(__file__).with_name("mid32_common.py")), "mid32_crossfit_common_sha256": sha256_file(Path(__file__).with_name("mid32_crossfit_common.py")), "base_trainer_sha256": sha256_file(Path(__file__).with_name("train_mid32_formal.py")), "crossfit_trainer_sha256": sha256_file(Path(__file__).resolve())},
        "test_access_authorized": False, "test_used": False,
    }
    run_dir = args.output_dir / args.run_name; latest = run_dir / "latest.pt"; final_path = run_dir / "checkpoints/final.pt"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume: raise RuntimeError("Run directory is non-empty; use --resume.")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True); history: List[Dict[str, Any]] = []; completed_updates = completed_epochs = 0
    if args.resume:
        state = torch_load_compatible(latest, device)
        if state.get("run_contract") != contract: raise RuntimeError("Cross-fit resume contract mismatch.")
        model.load_state_dict(state["model_state"]); ema.load_state_dict(state["ema_model_state"]); optimizer.load_state_dict(state["optimizer_state"]); scheduler.load_state_dict(state["lr_scheduler_state"]); scaler.load_state_dict(state.get("scaler_state", {})); history = list(state["history"]); completed_updates = int(state["completed_optimizer_updates"]); completed_epochs = int(state["completed_epochs"]); restore_rng(state["rng_state"], generator, device)
    write_json(run_dir / "run_contract.json", contract)
    while completed_updates < args.target_updates:
        metrics = run_train_epoch(model, ema, loader, schedule, optimizer, scheduler, scaler, residual_scale, low_mean, low_std, device, args); completed_updates += int(metrics["optimizer_updates"]); completed_epochs += 1; history.append({"epoch": completed_epochs, "completed_optimizer_updates": completed_updates, **metrics})
        if completed_epochs == 1 or completed_epochs % args.log_every_epochs == 0 or completed_updates == args.target_updates: print("[fold %d epoch %04d] updates=%d/%d loss=%.6f" % (args.fold, completed_epochs, completed_updates, args.target_updates, metrics["weighted_projected_v_mse"]), flush=True)
        if completed_updates < args.target_updates and completed_epochs % args.checkpoint_every_epochs == 0: atomic_torch_save(checkpoint_state(model, ema, optimizer, scheduler, scaler, history, contract, completed_updates, completed_epochs, generator), latest)
    state = checkpoint_state(model, ema, optimizer, scheduler, scaler, history, contract, completed_updates, completed_epochs, generator); atomic_torch_save(state, final_path); atomic_torch_save(state, latest); write_json(run_dir / "training_history.json", history); write_json(run_dir / "training_summary.json", {"status": "MID32_CROSSFIT_FOLD_COMPLETE_REQUIRES_OOF_EXPORT_AUDIT", "fold": args.fold, "fit_count": len(fit_indices), "heldout_count": len(heldout_indices), "completed_optimizer_updates": completed_updates, "completed_epochs": completed_epochs, "checkpoint_sha256": sha256_file(final_path), "heldout_used_for_training": False, "heldout_used_for_checkpoint_selection": False, "official_validation_used": False, "test_used": False}); print("[done] Mid32 cross-fit fold", args.fold, final_path, flush=True)


def parser():
    p=argparse.ArgumentParser(); p.add_argument('--fold',type=int,required=True); p.add_argument('--run-name',required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--target-updates',type=int,default=MID32_CROSSFIT_TARGET_UPDATES); p.add_argument('--dataset',type=Path,default=STEP_ROOT/'dataset/step19c_three_scale_latents.pt'); p.add_argument('--build-summary',type=Path,default=STEP_ROOT/'dataset/build_summary.json'); p.add_argument('--dataset-audit',type=Path,default=STEP_ROOT/'audit/dataset_contract/audit_summary.json'); p.add_argument('--smoke-audit',type=Path,default=STEP_ROOT/'audit/mid32_smoke/audit_summary.json'); p.add_argument('--formal-input-audit',type=Path,default=STEP_ROOT/'audit/mid32_formal_inputs/audit_summary.json'); p.add_argument('--visual-fail-gate',type=Path,default=STEP_ROOT/'evaluation/step19c_mid32_q2_seed20260734_val_gate/MID32_VISUAL_GATE.json'); p.add_argument('--output-dir',type=Path,default=STEP_ROOT/'outputs'); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--gradient-accumulation-steps',type=int,default=4); p.add_argument('--base-channels',type=int,default=40); p.add_argument('--time-dim',type=int,default=192); p.add_argument('--attention-heads',type=int,default=4); p.add_argument('--dropout',type=float,default=.10); p.add_argument('--learning-rate',type=float,default=1e-4); p.add_argument('--minimum-learning-rate-fraction',type=float,default=.05); p.add_argument('--weight-decay',type=float,default=1e-4); p.add_argument('--grad-clip',type=float,default=1.0); p.add_argument('--ema-decay',type=float,default=.999); p.add_argument('--timesteps',type=int,default=1000); p.add_argument('--cosine-offset',type=float,default=.008); p.add_argument('--oof-low-probability',type=float,default=.5); p.add_argument('--condition-dropout',type=float,default=.1); p.add_argument('--lesion-condition-dropout',type=float,default=.1); p.add_argument('--left-right-flip-probability',type=float,default=.5); p.add_argument('--lesion-fraction-loss-weight',type=float,default=2.0); p.add_argument('--lesion-presence-loss-weight',type=float,default=2.0); p.add_argument('--support-loss-weight',type=float,default=.5); p.add_argument('--support-boundary-loss-weight',type=float,default=1.0); p.add_argument('--checkpoint-every-epochs',type=int,default=10); p.add_argument('--log-every-epochs',type=int,default=10); p.add_argument('--num-workers',type=int,default=0); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--amp',action='store_true',default=True); p.add_argument('--no-amp',dest='amp',action='store_false'); p.add_argument('--deterministic',action='store_true',default=True); p.add_argument('--resume',action='store_true'); p.add_argument('--allow-nonstandard',action='store_true'); return p
if __name__=='__main__': train(parser().parse_args())
