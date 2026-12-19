#!/usr/bin/env python3
"""Train one leakage-free Stage 1 cross-fit fold with a fixed update budget."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import atomic_torch_save, set_global_seed, sha256_file, torch_load_compatible, write_json
from crossfit_common import (
    CROSSFIT_STAGE,
    CROSSFIT_TARGET_UPDATES,
    CROSSFIT_TRAINING_SEEDS,
    fold_indices,
    fold_normalization,
    subject_ids,
    verify_promotion,
)
from stage1_common import CosineVSchedule, Stage1Low16UNet, clone_as_ema, model_config, normalize_low, update_ema, verify_phase_a
from train_stage1_low16 import Low16Dataset, amp_scaler, augment_left_right, drop_conditions, weighted_v_mse


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


def rng_state(loader_generator: torch.Generator) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": loader_generator.get_state(),
    }


def restore_rng(value: Dict[str, Any], loader_generator: torch.Generator, device: torch.device) -> None:
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch_cpu"].cpu())
    loader_generator.set_state(value["loader_generator"].cpu())
    if device.type == "cuda":
        states = value.get("torch_cuda") or []
        if len(states) != torch.cuda.device_count():
            raise RuntimeError("CUDA topology differs; exact boundary resume is impossible.")
        torch.cuda.set_rng_state_all([item.cpu() for item in states])


def checkpoint(
    model: Stage1Low16UNet,
    ema: Stage1Low16UNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    contract: Dict[str, Any],
    completed_updates: int,
    completed_epochs: int,
    history: List[Dict[str, Any]],
    loader_generator: torch.Generator,
) -> Dict[str, Any]:
    return {
        "stage": CROSSFIT_STAGE,
        "initialization": "fresh_random_no_step16b_weights",
        "fold": contract["crossfit"]["heldout_fold"],
        "completed_optimizer_updates": completed_updates,
        "completed_epochs": completed_epochs,
        "model_state": model.state_dict(),
        "ema_model_state": ema.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "lr_scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "run_contract": contract,
        "model_config": contract["model_config"],
        "history": history,
        "rng_state": rng_state(loader_generator),
        "test_used": False,
    }


def train(args: argparse.Namespace) -> None:
    if args.fold not in range(5):
        raise ValueError("fold must be within [0,4].")
    if args.seed != CROSSFIT_TRAINING_SEEDS[args.fold] and not args.allow_nonstandard:
        raise ValueError("Formal fold %d seed is %d." % (args.fold, CROSSFIT_TRAINING_SEEDS[args.fold]))
    if args.target_updates != CROSSFIT_TARGET_UPDATES and not args.allow_nonstandard:
        raise ValueError("Formal cross-fitting requires exactly %d updates." % CROSSFIT_TARGET_UPDATES)
    if args.batch_size != 8 and not args.allow_nonstandard:
        raise ValueError("Formal cross-fitting requires batch_size=8.")
    if args.target_updates < 1 or args.batch_size < 1:
        raise ValueError("target_updates and batch_size must be positive.")
    if args.checkpoint_every_epochs < 1 or args.log_every_epochs < 1:
        raise ValueError("checkpoint/log intervals must be positive.")

    set_global_seed(args.seed, args.deterministic)
    device = torch.device(args.device)
    montages = {"sagittal": args.scale_montage_sagittal, "coronal": args.scale_montage_coronal, "axial": args.scale_montage_axial}
    payload, phase_hashes = verify_phase_a(
        args.dataset, args.numeric_audit, args.support_gate, args.support_montage,
        args.scale_summary, args.scale_metrics, montages, args.scale_gate,
        args.autoencoder_checkpoint, args.autoencoder_implementation, args.latent_path,
    )
    promotion = verify_promotion(args.promotion, args.gate_a, args.gate_b, phase_hashes)
    low = payload["low_targets"].float().contiguous()
    condition = payload["conditions_16"].float().contiguous()
    metadata = payload["metadata"]
    fit_indices, heldout_indices = fold_indices(payload, args.fold)
    mean_cpu, std_cpu = fold_normalization(low, fit_indices)
    mean, std = mean_cpu.to(device), std_cpu.to(device)

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        Low16Dataset(low, condition, fit_indices), batch_size=args.batch_size, shuffle=True,
        generator=generator, num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=False,
    )
    updates_per_complete_epoch = len(loader)
    model = Stage1Low16UNet(
        base_channels=args.base_channels, time_dim=args.time_dim, dropout=args.dropout,
        attention_heads=args.attention_heads, use_checkpoint=args.activation_checkpointing,
    ).to(device)
    ema = clone_as_ema(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.target_updates, eta_min=args.learning_rate * args.minimum_learning_rate_fraction,
    )
    scaler = amp_scaler(device, args.amp and device.type == "cuda")
    schedule = CosineVSchedule(args.timesteps, device, args.cosine_offset)
    contract = {
        "stage": CROSSFIT_STAGE,
        "formal": not args.allow_nonstandard,
        "initialization": "fresh_random_no_step16b_weights",
        "model_config": model_config(model),
        "diffusion": {"schedule": "nichol_dhariwal_cosine", "prediction_type": "v", "timesteps": args.timesteps, "cosine_offset": args.cosine_offset, "sampler": "deterministic_ddim_v"},
        "crossfit": {
            "heldout_fold": args.fold,
            "fit_subjects": subject_ids(metadata, fit_indices),
            "heldout_subjects": subject_ids(metadata, heldout_indices),
            "fit_count": len(fit_indices), "heldout_count": len(heldout_indices),
            "heldout_used_for_training": False, "heldout_used_for_checkpoint_selection": False,
            "official_validation_used": False, "checkpoint_selection": "fixed_optimizer_update_budget_no_validation",
            "target_optimizer_updates": args.target_updates,
            "budget_derivation": "median(450*7,490*7)=3290 from two pre-crossfit PASS runs",
        },
        "training": {
            "seed": args.seed, "batch_size": args.batch_size, "optimizer_updates_per_complete_epoch": updates_per_complete_epoch,
            "learning_rate": args.learning_rate, "minimum_learning_rate_fraction": args.minimum_learning_rate_fraction,
            "weight_decay": args.weight_decay, "grad_clip": args.grad_clip, "ema_decay": args.ema_decay,
            "condition_dropout": args.condition_dropout, "lesion_condition_dropout": args.lesion_condition_dropout,
            "left_right_flip_probability": args.left_right_flip_probability,
            "lesion_fraction_loss_weight": args.lesion_fraction_loss_weight,
            "lesion_presence_loss_weight": args.lesion_presence_loss_weight, "support_loss_weight": args.support_loss_weight,
            "amp": bool(args.amp), "deterministic": bool(args.deterministic),
        },
        "normalization": {"fit_scope": "crossfit_fold_training_subjects_only", "low_mean": mean_cpu.flatten().tolist(), "low_std": std_cpu.flatten().tolist()},
        "promotion_sha256": sha256_file(args.promotion), "phase_a_hashes": phase_hashes,
        "implementation_hashes": {
            "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
            "base_training_sha256": sha256_file(HERE / "train_stage1_low16.py"),
            "crossfit_common_sha256": sha256_file(HERE / "crossfit_common.py"),
            "train_crossfit_sha256": sha256_file(Path(__file__).resolve()),
        },
        "test_used": False,
    }

    run_dir = args.output_dir / args.run_name
    latest = run_dir / "latest.pt"
    final_path = run_dir / "checkpoints/final.pt"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise RuntimeError("Run directory is non-empty; use --resume or a new run name: %s" % run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    completed_updates = 0
    completed_epochs = 0
    history: List[Dict[str, Any]] = []
    if args.resume:
        state = torch_load_compatible(latest, device)
        if state.get("stage") != CROSSFIT_STAGE or state.get("run_contract") != contract:
            raise RuntimeError("Resume checkpoint does not exactly match the current cross-fit contract.")
        model.load_state_dict(state["model_state"], strict=True)
        ema.load_state_dict(state["ema_model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["lr_scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        completed_updates = int(state["completed_optimizer_updates"])
        completed_epochs = int(state["completed_epochs"])
        history = list(state["history"])
        restore_rng(state["rng_state"], generator, device)

    write_json(run_dir / "run_contract.json", contract)
    while completed_updates < args.target_updates:
        remaining = args.target_updates - completed_updates
        model.train(True)
        losses: List[float] = []
        batches_this_epoch = min(len(loader), remaining)
        iterator = iter(loader)
        for _ in range(batches_this_epoch):
            raw_low, cond, _ = next(iterator)
            raw_low = raw_low.to(device, non_blocking=True).float()
            cond = cond.to(device, non_blocking=True).float()
            raw_low, cond = augment_left_right(raw_low, cond, args.left_right_flip_probability)
            clean = normalize_low(raw_low, mean, std)
            timesteps = torch.randint(0, schedule.timesteps, (clean.shape[0],), device=device)
            noise = torch.randn_like(clean)
            noisy = schedule.q_sample(clean, timesteps, noise)
            target = schedule.v_target(clean, timesteps, noise)
            model_condition = drop_conditions(cond, args.condition_dropout, args.lesion_condition_dropout)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                prediction = model(noisy, timesteps, model_condition)
                loss = weighted_v_mse(prediction, target, cond, args.lesion_fraction_loss_weight, args.lesion_presence_loss_weight, args.support_loss_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            update_ema(ema, model, args.ema_decay)
            completed_updates += 1
            losses.append(float(loss.detach().cpu()))
        completed_epochs += 1
        history.append({"epoch": completed_epochs, "optimizer_updates": completed_updates, "batches": batches_this_epoch, "weighted_v_mse": float(np.mean(losses)), "learning_rate": float(optimizer.param_groups[0]["lr"])})
        if completed_epochs == 1 or completed_epochs % args.log_every_epochs == 0 or completed_updates == args.target_updates:
            print("[fold %d epoch %04d] updates=%d/%d loss=%.6f" % (args.fold, completed_epochs, completed_updates, args.target_updates, history[-1]["weighted_v_mse"]), flush=True)
        if completed_updates < args.target_updates and completed_epochs % args.checkpoint_every_epochs == 0:
            state = checkpoint(model, ema, optimizer, scheduler, scaler, contract, completed_updates, completed_epochs, history, generator)
            atomic_torch_save(state, latest)

    state = checkpoint(model, ema, optimizer, scheduler, scaler, contract, completed_updates, completed_epochs, history, generator)
    atomic_torch_save(state, final_path)
    atomic_torch_save(state, latest)
    write_json(run_dir / "training_history.json", history)
    write_json(run_dir / "training_summary.json", {
        "status": "CROSSFIT_FOLD_TRAINING_COMPLETE_REQUIRES_OOF_EXPORT_AUDIT",
        "fold": args.fold, "fit_count": len(fit_indices), "heldout_count": len(heldout_indices),
        "completed_optimizer_updates": completed_updates, "completed_epochs": completed_epochs,
        "checkpoint": final_path, "checkpoint_sha256": sha256_file(final_path),
        "heldout_used_for_training": False, "heldout_used_for_checkpoint_selection": False,
        "official_validation_used": False, "test_used": False,
    })
    print("[done] cross-fit fold %d -> %s" % (args.fold, final_path), flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
    p = argparse.ArgumentParser(description="Train one fixed-budget Stage 1 cross-fit fold.")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--target-updates", type=int, default=CROSSFIT_TARGET_UPDATES)
    p.add_argument("--promotion", type=Path, default=root / "evaluation/STAGE1_TWO_SEED_PROMOTION.json")
    p.add_argument("--gate-a", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260724_val_gate/STAGE1_VISUAL_GATE.json")
    p.add_argument("--gate-b", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260725_val_gate/STAGE1_VISUAL_GATE.json")
    p.add_argument("--dataset", type=Path, default=root / "dataset/step16c_multiscale_latents.pt")
    p.add_argument("--numeric-audit", type=Path, default=root / "audit/dataset_contract/audit_summary.json")
    p.add_argument("--support-gate", type=Path, default=root / "audit/dataset_contract/SUPPORT_VISUAL_GATE.json")
    p.add_argument("--support-montage", type=Path, default=root / "audit/dataset_contract/anatomical_support_train_only_montage.png")
    p.add_argument("--scale-summary", type=Path, default=root / "audit/decomposition_scale/scale_audit_summary.json")
    p.add_argument("--scale-metrics", type=Path, default=root / "audit/decomposition_scale/scale_audit_metrics.csv")
    p.add_argument("--scale-montage-sagittal", type=Path, default=root / "audit/decomposition_scale/scale_audit_sagittal.png")
    p.add_argument("--scale-montage-coronal", type=Path, default=root / "audit/decomposition_scale/scale_audit_coronal.png")
    p.add_argument("--scale-montage-axial", type=Path, default=root / "audit/decomposition_scale/scale_audit_axial.png")
    p.add_argument("--scale-gate", type=Path, default=root / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    p.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    p.add_argument("--autoencoder-implementation", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py")
    p.add_argument("--latent-path", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    p.add_argument("--output-dir", type=Path, default=root / "outputs")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--base-channels", type=int, default=48)
    p.add_argument("--time-dim", type=int, default=192)
    p.add_argument("--attention-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--minimum-learning-rate-fraction", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--cosine-offset", type=float, default=0.008)
    p.add_argument("--condition-dropout", type=float, default=0.10)
    p.add_argument("--lesion-condition-dropout", type=float, default=0.10)
    p.add_argument("--left-right-flip-probability", type=float, default=0.50)
    p.add_argument("--lesion-fraction-loss-weight", type=float, default=2.0)
    p.add_argument("--lesion-presence-loss-weight", type=float, default=2.0)
    p.add_argument("--support-loss-weight", type=float, default=0.50)
    p.add_argument("--checkpoint-every-epochs", type=int, default=10)
    p.add_argument("--log-every-epochs", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--activation-checkpointing", action="store_true", default=True)
    p.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--non-deterministic", dest="deterministic", action="store_false")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-nonstandard", action="store_true", help="Smoke tests only; output is marked non-formal.")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
