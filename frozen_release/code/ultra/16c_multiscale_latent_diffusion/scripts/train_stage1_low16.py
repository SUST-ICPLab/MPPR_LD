#!/usr/bin/env python3
"""Train a fresh low16 conditional diffusion under the frozen Step16C contract."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import atomic_torch_save, set_global_seed, sha256_file, torch_load_compatible, write_json
from stage1_common import (
    STAGE1_NAME,
    STAGE1_SPLIT_COUNTS,
    CosineVSchedule,
    Stage1Low16UNet,
    clone_as_ema,
    low_normalization,
    model_config,
    normalize_low,
    update_ema,
    verify_phase_a,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


class Low16Dataset(Dataset):
    def __init__(self, low: torch.Tensor, condition: torch.Tensor, indices: List[int]):
        self.low = low
        self.condition = condition
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        index = self.indices[item]
        return self.low[index], self.condition[index], index


def amp_scaler(device: torch.device, enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def augment_left_right(low: torch.Tensor, condition: torch.Tensor, probability: float) -> Tuple[torch.Tensor, torch.Tensor]:
    if probability <= 0:
        return low, condition
    selected = torch.rand((low.shape[0],), device=low.device) < probability
    if selected.any():
        low = low.clone()
        condition = condition.clone()
        low[selected] = torch.flip(low[selected], dims=(2,))
        condition[selected] = torch.flip(condition[selected], dims=(2,))
    return low, condition


def drop_conditions(condition: torch.Tensor, full_probability: float, lesion_probability: float) -> torch.Tensor:
    result = condition.clone()
    if full_probability > 0:
        full_drop = torch.rand((result.shape[0],), device=result.device) < full_probability
        result[full_drop] = 0
    if lesion_probability > 0:
        lesion_drop = torch.rand((result.shape[0],), device=result.device) < lesion_probability
        result[lesion_drop, 0:2] = 0
    return result


def weighted_v_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    condition: torch.Tensor,
    lesion_fraction_weight: float,
    lesion_presence_weight: float,
    support_weight: float,
) -> torch.Tensor:
    weight = torch.ones_like(condition[:, 0:1], dtype=prediction.dtype)
    weight = weight + lesion_fraction_weight * condition[:, 0:1].to(prediction.dtype)
    weight = weight + lesion_presence_weight * condition[:, 1:2].to(prediction.dtype)
    weight = weight + support_weight * condition[:, 2:3].to(prediction.dtype)
    weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return ((prediction - target).square() * weight).mean()


def run_train_epoch(
    model: Stage1Low16UNet,
    ema_model: Stage1Low16UNet,
    loader: DataLoader,
    schedule: CosineVSchedule,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    losses: List[float] = []
    updates = 0
    max_batches = len(loader) if args.limit_train_batches == 0 else min(len(loader), args.limit_train_batches)
    for batch_index, (raw_low, condition, _) in enumerate(loader):
        if batch_index >= max_batches:
            break
        raw_low = raw_low.to(device, non_blocking=True).float()
        condition = condition.to(device, non_blocking=True).float()
        raw_low, condition = augment_left_right(raw_low, condition, args.left_right_flip_probability)
        clean = normalize_low(raw_low, mean, std)
        timesteps = torch.randint(0, schedule.timesteps, (clean.shape[0],), device=device)
        noise = torch.randn_like(clean)
        noisy = schedule.q_sample(clean, timesteps, noise)
        target = schedule.v_target(clean, timesteps, noise)
        model_condition = drop_conditions(condition, args.condition_dropout, args.lesion_condition_dropout)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            prediction = model(noisy, timesteps, model_condition)
            loss = weighted_v_mse(
                prediction,
                target,
                condition,
                args.lesion_fraction_loss_weight,
                args.lesion_presence_loss_weight,
                args.support_loss_weight,
            )
        group_start = (batch_index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
        group_size = min(args.gradient_accumulation_steps, max_batches - group_start)
        scaler.scale(loss / group_size).backward()
        should_step = (
            (batch_index + 1) % args.gradient_accumulation_steps == 0 or batch_index + 1 == max_batches
        )
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()
            update_ema(ema_model, model, args.ema_decay)
            updates += 1
        losses.append(float(loss.detach().cpu()))
    return {
        "weighted_v_mse": float(np.mean(losses)) if losses else math.nan,
        "batches": len(losses),
        "optimizer_updates": updates,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
    }


@torch.inference_mode()
def fixed_validation(
    ema_model: Stage1Low16UNet,
    loader: DataLoader,
    schedule: CosineVSchedule,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    ema_model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(args.validation_noise_seed)
    losses: List[float] = []
    unweighted: List[float] = []
    for _ in range(args.validation_repeats):
        for raw_low, condition, _ in loader:
            raw_low = raw_low.to(device, non_blocking=True).float()
            condition = condition.to(device, non_blocking=True).float()
            clean = normalize_low(raw_low, mean, std)
            timesteps = torch.randint(
                0, schedule.timesteps, (clean.shape[0],), device=device, generator=generator
            )
            noise = torch.randn(clean.shape, device=device, dtype=clean.dtype, generator=generator)
            noisy = schedule.q_sample(clean, timesteps, noise)
            target = schedule.v_target(clean, timesteps, noise)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                prediction = ema_model(noisy, timesteps, condition)
            losses.append(float(weighted_v_mse(
                prediction.float(), target, condition,
                args.lesion_fraction_loss_weight,
                args.lesion_presence_loss_weight,
                args.support_loss_weight,
            ).cpu()))
            unweighted.append(float((prediction.float() - target).square().mean().cpu()))
    return {
        "fixed_weighted_v_mse": float(np.mean(losses)),
        "fixed_unweighted_v_mse": float(np.mean(unweighted)),
        "repeats": args.validation_repeats,
        "cases": STAGE1_SPLIT_COUNTS["val"],
        "noise_seed": args.validation_noise_seed,
    }


def capture_rng(loader_generator: torch.Generator) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": loader_generator.get_state(),
    }


def restore_rng(value: Dict[str, Any], loader_generator: torch.Generator, device: torch.device) -> None:
    if not isinstance(value, dict):
        raise RuntimeError("Checkpoint lacks exact RNG state.")
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch_cpu"].cpu())
    loader_generator.set_state(value["loader_generator"].cpu())
    cuda_states = value.get("torch_cuda") or []
    if device.type == "cuda":
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError("CUDA topology differs; exact resume is impossible.")
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])


def make_run_contract(
    args: argparse.Namespace,
    model: Stage1Low16UNet,
    phase_hashes: Dict[str, Any],
    metadata: List[Dict[str, Any]],
    mean: torch.Tensor,
    std: torch.Tensor,
    optimizer_steps_per_epoch: int,
) -> Dict[str, Any]:
    return {
        "stage": STAGE1_NAME,
        "initialization": "fresh_random_no_step16b_weights",
        "model_config": model_config(model),
        "diffusion": {
            "schedule": "nichol_dhariwal_cosine",
            "prediction_type": "v",
            "timesteps": args.timesteps,
            "cosine_offset": args.cosine_offset,
            "sampler_registered_for_gate": "deterministic_ddim_v",
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "learning_rate": args.learning_rate,
            "minimum_learning_rate_fraction": args.minimum_learning_rate_fraction,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "ema_decay": args.ema_decay,
            "condition_dropout": args.condition_dropout,
            "lesion_condition_dropout": args.lesion_condition_dropout,
            "left_right_flip_probability": args.left_right_flip_probability,
            "lesion_fraction_loss_weight": args.lesion_fraction_loss_weight,
            "lesion_presence_loss_weight": args.lesion_presence_loss_weight,
            "support_loss_weight": args.support_loss_weight,
            "validation_interval": args.validation_interval,
            "validation_repeats": args.validation_repeats,
            "validation_noise_seed": args.validation_noise_seed,
            "patience_evaluations": args.patience_evaluations,
            "min_delta": args.min_delta,
            "seed": args.seed,
            "amp": bool(args.amp),
            "deterministic": bool(args.deterministic),
            "limit_train_batches": args.limit_train_batches,
        },
        "selection": {
            "metric": "ema_fixed_validation_weighted_v_mse",
            "split": "val",
            "test_used": False,
            "generation_gate_required": True,
        },
        "split_subjects": {
            split: [str(row["subject_id"]) for row in metadata if row["split"] == split]
            for split in ("train", "val")
        },
        "normalization": {
            "fit_split": "train",
            "low_mean": mean.flatten().cpu().tolist(),
            "low_std": std.flatten().cpu().tolist(),
        },
        "condition_channel_names": [
            "lesion_fraction", "lesion_presence", "anatomical_support_fraction"
        ],
        "phase_a_hashes": phase_hashes,
        "implementation_hashes": {
            "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
            "train_stage1_low16_sha256": sha256_file(Path(__file__).resolve()),
        },
    }


def checkpoint_state(
    epoch: int,
    model: Stage1Low16UNet,
    ema_model: Stage1Low16UNet,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    history: List[Dict[str, Any]],
    run_contract: Dict[str, Any],
    best_val: float,
    best_epoch: int,
    stale_evaluations: int,
    loader_generator: torch.Generator,
) -> Dict[str, Any]:
    return {
        "stage": STAGE1_NAME,
        "initialization": "fresh_random_no_step16b_weights",
        "epoch": epoch,
        "model_state": model.state_dict(),
        "ema_model_state": ema_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "lr_scheduler_state": lr_scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "history": history,
        "run_contract": run_contract,
        "model_config": run_contract["model_config"],
        "best_val": best_val,
        "best_epoch": best_epoch,
        "stale_evaluations": stale_evaluations,
        "rng_state": capture_rng(loader_generator),
    }


def train(args: argparse.Namespace) -> None:
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.epochs < 1:
        raise ValueError("batch size, accumulation and epochs must be positive.")
    if args.validation_interval < 1 or args.validation_repeats < 1 or args.patience_evaluations < 1:
        raise ValueError("validation interval/repeats/patience must be positive.")
    probabilities = (args.condition_dropout, args.lesion_condition_dropout, args.left_right_flip_probability)
    if any(value < 0 or value > 1 for value in probabilities):
        raise ValueError("Dropout/augmentation probabilities must lie in [0,1].")
    if min(args.learning_rate, args.grad_clip, args.ema_decay) <= 0 or args.ema_decay >= 1:
        raise ValueError("learning rate/grad clip must be positive and EMA decay in (0,1).")
    if any(value < 0 for value in (
        args.lesion_fraction_loss_weight, args.lesion_presence_loss_weight, args.support_loss_weight
    )):
        raise ValueError("Spatial loss weights must be non-negative.")

    set_global_seed(args.seed, args.deterministic)
    device = torch.device(args.device)
    scale_montages = {
        "sagittal": args.scale_montage_sagittal,
        "coronal": args.scale_montage_coronal,
        "axial": args.scale_montage_axial,
    }
    payload, phase_hashes = verify_phase_a(
        args.dataset, args.numeric_audit, args.support_gate, args.support_montage,
        args.scale_summary, args.scale_metrics, scale_montages, args.scale_gate,
        args.autoencoder_checkpoint, args.autoencoder_implementation, args.latent_path,
    )
    low = payload["low_targets"].float().contiguous()
    condition = payload["conditions_16"].float().contiguous()
    metadata = payload["metadata"]
    indices = payload["split_indices"]
    mean, std = low_normalization(payload, device)
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Low16Dataset(low, condition, indices["train"]), batch_size=args.batch_size,
        shuffle=True, generator=loader_generator, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", drop_last=False,
    )
    val_loader = DataLoader(
        Low16Dataset(low, condition, indices["val"]), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=False,
    )
    max_batches = len(train_loader) if args.limit_train_batches == 0 else min(len(train_loader), args.limit_train_batches)
    updates_per_epoch = math.ceil(max_batches / args.gradient_accumulation_steps)
    if updates_per_epoch < 1:
        raise RuntimeError("Training configuration has no optimizer updates.")
    total_updates = args.epochs * updates_per_epoch

    model = Stage1Low16UNet(
        base_channels=args.base_channels, time_dim=args.time_dim, dropout=args.dropout,
        attention_heads=args.attention_heads, use_checkpoint=args.activation_checkpointing,
    ).to(device)
    ema_model = clone_as_ema(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates, eta_min=args.learning_rate * args.minimum_learning_rate_fraction
    )
    scaler = amp_scaler(device, args.amp and device.type == "cuda")
    schedule = CosineVSchedule(args.timesteps, device, args.cosine_offset)
    run_contract = make_run_contract(args, model, phase_hashes, metadata, mean, std, updates_per_epoch)

    run_dir = args.output_dir / args.run_name
    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "checkpoints/best.pt"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise RuntimeError("Run directory is non-empty. Use --resume or choose a new run name: %s" % run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    start_epoch, best_val, best_epoch, stale_evaluations = 1, math.inf, 0, 0
    if args.resume:
        if not latest_path.is_file():
            raise FileNotFoundError("Resume requested but latest.pt is missing: %s" % latest_path)
        state = torch_load_compatible(latest_path, device)
        if state.get("stage") != STAGE1_NAME or state.get("initialization") != "fresh_random_no_step16b_weights":
            raise RuntimeError("Only a fresh Step16C Stage 1 checkpoint can be resumed.")
        if state.get("run_contract") != run_contract:
            raise RuntimeError("Resume contract mismatch; dataset, evidence, code or hyperparameters changed.")
        model.load_state_dict(state["model_state"], strict=True)
        ema_model.load_state_dict(state["ema_model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        lr_scheduler.load_state_dict(state["lr_scheduler_state"])
        scaler.load_state_dict(state.get("scaler_state", {}))
        history = list(state.get("history", []))
        start_epoch = int(state["epoch"]) + 1
        best_val = float(state["best_val"])
        best_epoch = int(state["best_epoch"])
        stale_evaluations = int(state["stale_evaluations"])
        restore_rng(state.get("rng_state"), loader_generator, device)

    write_json(run_dir / "run_contract.json", run_contract)
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_train_epoch(
            model, ema_model, train_loader, schedule, optimizer, lr_scheduler, scaler,
            mean, std, device, args,
        )
        evaluate = epoch == 1 or epoch % args.validation_interval == 0 or epoch == args.epochs
        validation = None
        improved = False
        if evaluate:
            validation = fixed_validation(ema_model, val_loader, schedule, mean, std, device, args)
            value = float(validation["fixed_weighted_v_mse"])
            improved = value < best_val - args.min_delta
            if improved:
                best_val, best_epoch, stale_evaluations = value, epoch, 0
            else:
                stale_evaluations += 1
        row = {"epoch": epoch, "train": train_metrics, "validation": validation}
        history.append(row)
        state = checkpoint_state(
            epoch, model, ema_model, optimizer, lr_scheduler, scaler, history,
            run_contract, best_val, best_epoch, stale_evaluations, loader_generator,
        )
        atomic_torch_save(state, latest_path)
        if improved:
            atomic_torch_save(state, best_path)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            atomic_torch_save(state, run_dir / ("checkpoints/epoch_%04d.pt" % epoch))
        write_json(run_dir / "training_history.json", history)
        write_json(run_dir / "training_summary.json", {
            "status": "running", "epoch": epoch, "best_epoch": best_epoch,
            "best_fixed_validation_weighted_v_mse": best_val,
            "stale_evaluations": stale_evaluations, "test_used": False,
            "generation_quality_not_yet_established": True,
        })
        validation_text = "not-run" if validation is None else "%.6f" % validation["fixed_weighted_v_mse"]
        print(
            "[epoch %04d] train_v=%.6f val_fixed_v=%s lr=%.3e best_epoch=%d"
            % (epoch, train_metrics["weighted_v_mse"], validation_text,
               train_metrics["learning_rate"], best_epoch), flush=True,
        )
        if evaluate and stale_evaluations >= args.patience_evaluations:
            print("[early-stop] no validation improvement across %d evaluations" % stale_evaluations, flush=True)
            break

    if not best_path.is_file():
        raise RuntimeError("Training ended without a validation-selected best checkpoint.")
    write_json(run_dir / "training_summary.json", {
        "status": "TRAINING_COMPLETE_REQUIRES_GENERATION_GATE",
        "epochs_completed": int(history[-1]["epoch"]), "best_epoch": best_epoch,
        "best_fixed_validation_weighted_v_mse": best_val,
        "best_checkpoint": best_path, "test_used": False,
        "generation_quality_not_yet_established": True,
    })
    print("[done] Stage 1 training complete; generation quality remains unproven: %s" % run_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
    result = argparse.ArgumentParser(description="Train fresh Step16C Stage 1 low16 v-prediction diffusion.")
    result.add_argument("--dataset", type=Path, default=root / "dataset/step16c_multiscale_latents.pt")
    result.add_argument("--numeric-audit", type=Path, default=root / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--support-gate", type=Path, default=root / "audit/dataset_contract/SUPPORT_VISUAL_GATE.json")
    result.add_argument("--support-montage", type=Path, default=root / "audit/dataset_contract/anatomical_support_train_only_montage.png")
    result.add_argument("--scale-summary", type=Path, default=root / "audit/decomposition_scale/scale_audit_summary.json")
    result.add_argument("--scale-metrics", type=Path, default=root / "audit/decomposition_scale/scale_audit_metrics.csv")
    result.add_argument("--scale-montage-sagittal", type=Path, default=root / "audit/decomposition_scale/scale_audit_sagittal.png")
    result.add_argument("--scale-montage-coronal", type=Path, default=root / "audit/decomposition_scale/scale_audit_coronal.png")
    result.add_argument("--scale-montage-axial", type=Path, default=root / "audit/decomposition_scale/scale_audit_axial.png")
    result.add_argument("--scale-gate", type=Path, default=root / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    result.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--autoencoder-implementation", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py")
    result.add_argument("--latent-path", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    result.add_argument("--output-dir", type=Path, default=root / "outputs")
    result.add_argument("--run-name", required=True)
    result.add_argument("--epochs", type=int, default=1500)
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--gradient-accumulation-steps", type=int, default=1)
    result.add_argument("--base-channels", type=int, default=48)
    result.add_argument("--time-dim", type=int, default=192)
    result.add_argument("--attention-heads", type=int, default=4)
    result.add_argument("--dropout", type=float, default=0.10)
    result.add_argument("--learning-rate", type=float, default=2e-4)
    result.add_argument("--minimum-learning-rate-fraction", type=float, default=0.05)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--ema-decay", type=float, default=0.999)
    result.add_argument("--timesteps", type=int, default=1000)
    result.add_argument("--cosine-offset", type=float, default=0.008)
    result.add_argument("--condition-dropout", type=float, default=0.10)
    result.add_argument("--lesion-condition-dropout", type=float, default=0.10)
    result.add_argument("--left-right-flip-probability", type=float, default=0.50)
    result.add_argument("--lesion-fraction-loss-weight", type=float, default=2.0)
    result.add_argument("--lesion-presence-loss-weight", type=float, default=2.0)
    result.add_argument("--support-loss-weight", type=float, default=0.50)
    result.add_argument("--validation-interval", type=int, default=10)
    result.add_argument("--validation-repeats", type=int, default=4)
    result.add_argument("--validation-noise-seed", type=int, default=20260730)
    result.add_argument("--patience-evaluations", type=int, default=30)
    result.add_argument("--min-delta", type=float, default=1e-5)
    result.add_argument("--save-every", type=int, default=100)
    result.add_argument("--limit-train-batches", type=int, default=0)
    result.add_argument("--seed", type=int, default=20260724)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--activation-checkpointing", action="store_true", default=True)
    result.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    result.add_argument("--deterministic", action="store_true", default=True)
    result.add_argument("--non-deterministic", dest="deterministic", action="store_false")
    result.add_argument("--resume", action="store_true")
    return result


if __name__ == "__main__":
    train(parser().parse_args())
