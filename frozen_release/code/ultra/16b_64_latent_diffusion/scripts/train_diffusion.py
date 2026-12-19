#!/usr/bin/env python
"""Train fixed-split lesion-conditioned diffusion for the frozen 2x64^3 latent contract."""

from __future__ import annotations

import argparse
import copy
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import (
    ConditionalUNet3D64,
    CONDITION_CHANNEL_NAMES,
    DiffusionSchedule,
    EXPECTED_LATENT_SHAPE,
    normalization_from_payload,
    set_global_seed,
    torch_load_compatible,
    update_ema,
    validate_metadata,
    write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[4]


class FixedSplitDataset(Dataset):
    def __init__(self, latents: torch.Tensor, conditions: torch.Tensor, indices: list[int]):
        self.latents = latents
        self.conditions = conditions
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        index = self.indices[item]
        return self.latents[index], self.conditions[index], index


def weighted_noise_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    condition: torch.Tensor,
    lesion_weight: float,
    foreground_weight: float,
) -> torch.Tensor:
    weight = torch.ones((condition.shape[0], 1, *condition.shape[2:]), device=condition.device, dtype=prediction.dtype)
    weight = weight + lesion_weight * condition[:, 0:1].to(prediction.dtype)
    weight = weight + foreground_weight * condition[:, 1:2].to(prediction.dtype)
    weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return ((prediction - target) ** 2 * weight).mean()


def drop_condition(condition: torch.Tensor, full_dropout: float, foreground_dropout: float) -> torch.Tensor:
    result = condition.clone()
    if full_dropout > 0:
        keep = (torch.rand((result.shape[0], 1, 1, 1, 1), device=result.device) >= full_dropout).to(result.dtype)
        result *= keep
    if foreground_dropout > 0:
        keep = (torch.rand((result.shape[0], 1, 1, 1, 1), device=result.device) >= foreground_dropout).to(result.dtype)
        result[:, 1:2] *= keep
    return result


def amp_scaler(device: torch.device, enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def run_epoch(
    model: ConditionalUNet3D64,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    device: torch.device,
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer | None,
    scaler: Any,
    ema_model: ConditionalUNet3D64 | None,
    epoch: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    active_model = model if training or ema_model is None else ema_model
    if not training:
        active_model.train(False)
    losses: list[float] = []
    accumulation = args.gradient_accumulation_steps if training else 1
    if training:
        optimizer.zero_grad(set_to_none=True)
    validation_generator = None
    if not training:
        validation_generator = torch.Generator(device=device)
        validation_generator.manual_seed(args.validation_noise_seed)
    total_batches = len(loader)
    max_batches = min(total_batches, args.steps_per_epoch) if training and args.steps_per_epoch > 0 else total_batches
    for batch_index, (raw_latent, condition, _) in enumerate(loader):
        if batch_index >= max_batches:
            break
        raw_latent = raw_latent.to(device, non_blocking=True).float()
        condition = condition.to(device, non_blocking=True).float()
        latent = (raw_latent - args.latent_mean) / args.latent_std
        if training:
            timesteps = torch.randint(0, schedule.timesteps, (latent.shape[0],), device=device)
            noise = torch.randn_like(latent)
            model_condition = drop_condition(condition, args.condition_dropout, args.foreground_dropout)
        else:
            timesteps = torch.randint(0, schedule.timesteps, (latent.shape[0],), device=device, generator=validation_generator)
            noise = torch.randn(latent.shape, device=device, dtype=latent.dtype, generator=validation_generator)
            model_condition = condition
        noisy = schedule.q_sample(latent, timesteps, noise)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            prediction = active_model(noisy, timesteps, model_condition)
            loss = weighted_noise_mse(prediction, noise, condition, args.lesion_loss_weight, args.foreground_loss_weight)
        if training:
            group_start = (batch_index // accumulation) * accumulation
            group_size = min(accumulation, max_batches - group_start)
            scaler.scale(loss / group_size).backward()
            should_step = (batch_index + 1) % accumulation == 0 or batch_index + 1 == max_batches
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema_model is not None:
                    update_ema(ema_model, model, args.ema_decay)
        losses.append(float(loss.detach().cpu()))
    return {
        "weighted_noise_mse": float(np.mean(losses)) if losses else math.nan,
        "batches": len(losses),
        "epoch": epoch,
    }


def checkpoint_payload(
    model: ConditionalUNet3D64,
    ema_model: ConditionalUNet3D64,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    epoch: int,
    history: list[dict[str, Any]],
    args: argparse.Namespace,
    metadata: list[dict[str, Any]],
    metrics: dict[str, Any],
    loader_generator: torch.Generator,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "ema_model_state": ema_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "history": history,
        "metrics": metrics,
        "model_config": {
            "latent_channels": 2,
            "condition_channels": 2,
            "base_channels": args.base_channels,
            "time_dim": args.time_dim,
            "dropout": args.dropout,
            "use_checkpoint": args.activation_checkpointing,
            "architecture": "ConditionalUNet3D64",
        },
        "latent_shape": list(EXPECTED_LATENT_SHAPE),
        "condition_shape": [2, 64, 64, 64],
        "condition_channel_names": ["lesion", "foreground"],
        "schedule_config": {
            "timesteps": args.timesteps,
            "beta_start": args.beta_start,
            "beta_end": args.beta_end,
            "prediction_type": "epsilon",
        },
        "latent_mean": args.latent_mean.detach().cpu(),
        "latent_std": args.latent_std.detach().cpu(),
        "split_subjects": {
            split: [str(row["subject_id"]) for row in metadata if row["split"] == split]
            for split in ("train", "val", "test")
        },
        "training_contract": {
            "checkpoint_selection": "fixed_validation_weighted_noise_mse_using_fixed_noise",
            "test_used_for_training": False,
            "normalization_source": "exported_train_split_only",
            "ema_decay": args.ema_decay,
        },
        "training_hyperparameters": {
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "steps_per_epoch": args.steps_per_epoch,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "condition_dropout": args.condition_dropout,
            "foreground_dropout": args.foreground_dropout,
            "lesion_loss_weight": args.lesion_loss_weight,
            "foreground_loss_weight": args.foreground_loss_weight,
            "ema_decay": args.ema_decay,
            "seed": args.seed,
            "validation_noise_seed": args.validation_noise_seed,
            "min_delta": args.min_delta,
            "amp": args.amp,
            "deterministic": args.deterministic,
            "device_type": args.latent_mean.device.type,
        },
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader_generator": loader_generator.get_state(),
        },
    }


def validate_resume_contract(
    state: dict[str, Any], args: argparse.Namespace, metadata: list[dict[str, Any]], mean: torch.Tensor, std: torch.Tensor
) -> None:
    expected_model = {
        "latent_channels": 2,
        "condition_channels": 2,
        "base_channels": args.base_channels,
        "time_dim": args.time_dim,
        "dropout": args.dropout,
        "use_checkpoint": args.activation_checkpointing,
        "architecture": "ConditionalUNet3D64",
    }
    if state.get("model_config") != expected_model:
        raise RuntimeError(f"Resume model contract mismatch: checkpoint={state.get('model_config')}, requested={expected_model}")
    expected_schedule = {
        "timesteps": args.timesteps,
        "beta_start": args.beta_start,
        "beta_end": args.beta_end,
        "prediction_type": "epsilon",
    }
    if state.get("schedule_config") != expected_schedule:
        raise RuntimeError(
            f"Resume diffusion schedule mismatch: checkpoint={state.get('schedule_config')}, requested={expected_schedule}"
        )
    expected_hyperparameters = {
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "steps_per_epoch": args.steps_per_epoch,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "condition_dropout": args.condition_dropout,
        "foreground_dropout": args.foreground_dropout,
        "lesion_loss_weight": args.lesion_loss_weight,
        "foreground_loss_weight": args.foreground_loss_weight,
        "ema_decay": args.ema_decay,
        "seed": args.seed,
        "validation_noise_seed": args.validation_noise_seed,
        "min_delta": args.min_delta,
        "amp": args.amp,
        "deterministic": args.deterministic,
        "device_type": torch.device(args.device).type,
    }
    if state.get("training_hyperparameters") != expected_hyperparameters:
        raise RuntimeError(
            "Resume training hyperparameters differ from the checkpoint. Use the original batch, accumulation, loss, "
            f"optimizer and seed settings. checkpoint={state.get('training_hyperparameters')}, "
            f"requested={expected_hyperparameters}"
        )
    expected_splits = {
        split: [str(row["subject_id"]) for row in metadata if row["split"] == split]
        for split in ("train", "val", "test")
    }
    if state.get("split_subjects") != expected_splits:
        raise RuntimeError("Resume dataset subject split differs from the checkpoint.")
    saved_mean = torch.as_tensor(state.get("latent_mean"), dtype=torch.float32).view_as(mean.cpu())
    saved_std = torch.as_tensor(state.get("latent_std"), dtype=torch.float32).view_as(std.cpu())
    if not torch.equal(saved_mean, mean.cpu()) or not torch.equal(saved_std, std.cpu()):
        raise RuntimeError("Resume latent normalization differs from the checkpoint.")


def restore_rng_state(state: dict[str, Any], loader_generator: torch.Generator, device: torch.device) -> None:
    rng = state.get("rng_state")
    if not isinstance(rng, dict):
        raise RuntimeError("Checkpoint lacks RNG state and cannot provide an exact resume.")
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"].cpu())
    loader_generator.set_state(rng["loader_generator"].cpu())
    cuda_states = rng.get("torch_cuda") or []
    if device.type == "cuda":
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                "CUDA device topology differs from the checkpoint; exact RNG restoration is not possible "
                f"({len(cuda_states)} saved vs {torch.cuda.device_count()} available)."
            )
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])


def train(args: argparse.Namespace) -> None:
    if args.gradient_accumulation_steps < 1 or args.batch_size < 1:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive.")
    if args.epochs < 1 or args.patience < 1 or args.steps_per_epoch < 0:
        raise ValueError("epochs/patience must be positive and steps_per_epoch must be non-negative.")
    if not 0.0 < args.beta_start < args.beta_end < 1.0 or args.timesteps < 2:
        raise ValueError("Require 0 < beta_start < beta_end < 1 and timesteps >= 2.")
    if not 0.0 <= args.condition_dropout <= 1.0 or not 0.0 <= args.foreground_dropout <= 1.0:
        raise ValueError("Condition dropout probabilities must be within [0,1].")
    if min(args.lesion_loss_weight, args.foreground_loss_weight, args.weight_decay, args.min_delta) < 0:
        raise ValueError("Loss weights, weight decay and min_delta must be non-negative.")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("ema_decay must be within [0,1).")
    set_global_seed(args.seed, args.deterministic)
    device = torch.device(args.device)
    payload = torch_load_compatible(args.conditioned_dataset, "cpu")
    latents = payload.get("latents")
    conditions = payload.get("conditions")
    if conditions is None:
        conditions = payload.get("anatomy_conditions")
    metadata = payload.get("metadata") or []
    if not isinstance(latents, torch.Tensor) or not isinstance(conditions, torch.Tensor):
        raise RuntimeError("Conditioned payload lacks tensor latents/conditions.")
    latents, conditions = latents.float().contiguous(), conditions.float().contiguous()
    if tuple(latents.shape) != (82, *EXPECTED_LATENT_SHAPE):
        raise RuntimeError(f"Unexpected latent tensor shape: {tuple(latents.shape)}")
    if tuple(conditions.shape) != (82, 2, 64, 64, 64):
        raise RuntimeError(f"Unexpected condition tensor shape: {tuple(conditions.shape)}")
    if not torch.isfinite(latents).all() or not torch.isfinite(conditions).all():
        raise RuntimeError("Latents or conditions contain NaN/Inf.")
    indices = validate_metadata(metadata)
    if payload.get("condition_channel_names") != CONDITION_CHANNEL_NAMES:
        raise RuntimeError("Condition channel contract must be ['lesion', 'foreground'].")
    if payload.get("split_indices") != indices:
        raise RuntimeError("Conditioned payload split_indices do not match metadata; rebuild and audit the dataset.")
    condition_contract = payload.get("condition_contract") or {}
    required_contract = {
        "source_shape": [128, 128, 128],
        "target_shape": [64, 64, 64],
        "lesion_resampling": "max_pool3d_factor_2_binary",
        "foreground_resampling": "avg_pool3d_factor_2_threshold_0.25",
        "foreground_source": "autoencoder_robust_normalized_image_gt_minus_0.95",
    }
    if any(condition_contract.get(key) != value for key, value in required_contract.items()):
        raise RuntimeError("Conditioned payload does not satisfy the Step16B preprocessing contract.")
    if not torch.all((conditions == 0) | (conditions == 1)):
        raise RuntimeError("Conditions must be binary after deterministic downsampling.")
    mean, std = normalization_from_payload(payload, latents, indices["train"])
    args.latent_mean = mean.to(device)
    args.latent_std = std.to(device)
    train_set = FixedSplitDataset(latents, conditions, indices["train"])
    val_set = FixedSplitDataset(latents, conditions, indices["val"])
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = ConditionalUNet3D64(
        base_channels=args.base_channels,
        time_dim=args.time_dim,
        dropout=args.dropout,
        use_checkpoint=args.activation_checkpointing,
    ).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = amp_scaler(device, args.amp and device.type == "cuda")
    schedule = DiffusionSchedule(args.timesteps, args.beta_start, args.beta_end, device)
    run_dir = args.output_dir / args.run_name
    latest_path = run_dir / "latest.pt"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume and not args.overwrite:
        raise RuntimeError(f"Run exists: {run_dir}. Use --resume or a new run name.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    start_epoch, best_val, stale = 1, math.inf, 0
    if args.resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"Resume requested but latest checkpoint is missing: {latest_path}")
        state = torch_load_compatible(latest_path, device)
        validate_resume_contract(state, args, metadata, mean, std)
        model.load_state_dict(state["model_state"], strict=True)
        ema_model.load_state_dict(state["ema_model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        scaler.load_state_dict(state.get("scaler_state", {}))
        history = list(state.get("history", []))
        start_epoch = int(state["epoch"]) + 1
        best_val = min((float(row["val"]["weighted_noise_mse"]) for row in history), default=math.inf)
        best_epoch = max((int(row["epoch"]) for row in history if float(row["val"]["weighted_noise_mse"]) == best_val), default=0)
        stale = max(0, int(state["epoch"]) - best_epoch)
        restore_rng_state(state, loader_generator, device)
    config = {
        **{key: value for key, value in vars(args).items() if key not in {"latent_mean", "latent_std"}},
        "latent_shape": list(EXPECTED_LATENT_SHAPE),
        "condition_shape": [2, 64, 64, 64],
        "split_counts": {split: len(values) for split, values in indices.items()},
        "split_subjects": {split: [metadata[index]["subject_id"] for index in values] for split, values in indices.items()},
        "normalization_fit_split": "train",
        "latent_mean": mean.flatten(),
        "latent_std": std.flatten(),
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "test_used_for_training": False,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    write_json(run_dir / "run_config.json", config)
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, schedule, device, args, optimizer, scaler, ema_model, epoch)
        with torch.inference_mode():
            val_metrics = run_epoch(model, val_loader, schedule, device, args, None, scaler, ema_model, epoch)
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        val_loss = float(val_metrics["weighted_noise_mse"])
        print(
            f"[epoch {epoch:04d}] train={train_metrics['weighted_noise_mse']:.6f} "
            f"val_fixed={val_loss:.6f} batches={train_metrics['batches']}/{val_metrics['batches']}",
            flush=True,
        )
        improved = val_loss < best_val - args.min_delta
        if improved:
            best_val, stale = val_loss, 0
        else:
            stale += 1
        state = checkpoint_payload(model, ema_model, optimizer, scaler, epoch, history, args, metadata, row, loader_generator)
        torch.save(state, latest_path)
        if improved:
            torch.save(state, run_dir / "checkpoints" / "best.pt")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(state, run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt")
        write_json(run_dir / "training_history.json", history)
        write_json(run_dir / "training_summary.json", {
            "status": "running",
            "epochs_completed": epoch,
            "best_val_fixed_noise_mse": best_val,
            "stale_epochs": stale,
            "test_used_for_training": False,
        })
        if stale >= args.patience:
            print(f"[early-stop] epoch={epoch} best_val={best_val:.6f}", flush=True)
            break
    write_json(run_dir / "training_summary.json", {
        "status": "complete",
        "epochs_completed": len(history),
        "best_epoch": min(history, key=lambda item: item["val"]["weighted_noise_mse"])["epoch"],
        "best_val_fixed_noise_mse": min(item["val"]["weighted_noise_mse"] for item in history),
        "test_used_for_training": False,
        "checkpoint": run_dir / "checkpoints" / "best.pt",
    })
    print(f"[done] Step16B training: {run_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train fixed-split 2x64^3 conditional latent diffusion.")
    result.add_argument("--conditioned-dataset", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/conditioned_dataset/step16b_conditioned_latents.pt")
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/outputs")
    result.add_argument("--run-name", required=True)
    result.add_argument("--epochs", type=int, default=600)
    result.add_argument("--patience", type=int, default=60)
    result.add_argument("--min-delta", type=float, default=1e-5)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--gradient-accumulation-steps", type=int, default=4)
    result.add_argument("--steps-per-epoch", type=int, default=0, help="0 uses all 56 train cases; smoke may set 2.")
    result.add_argument("--base-channels", type=int, default=24)
    result.add_argument("--time-dim", type=int, default=192)
    result.add_argument("--dropout", type=float, default=0.0)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--timesteps", type=int, default=1000)
    result.add_argument("--beta-start", type=float, default=1e-4)
    result.add_argument("--beta-end", type=float, default=0.02)
    result.add_argument("--condition-dropout", type=float, default=0.10)
    result.add_argument("--foreground-dropout", type=float, default=0.05)
    result.add_argument("--lesion-loss-weight", type=float, default=3.0)
    result.add_argument("--foreground-loss-weight", type=float, default=0.25)
    result.add_argument("--ema-decay", type=float, default=0.999)
    result.add_argument("--save-every", type=int, default=25)
    result.add_argument("--validation-noise-seed", type=int, default=20260723)
    result.add_argument("--seed", type=int, default=20260723)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--activation-checkpointing", action="store_true", default=True)
    result.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    result.add_argument("--deterministic", action="store_true", default=True)
    result.add_argument("--non-deterministic", dest="deterministic", action="store_false")
    result.add_argument("--resume", action="store_true")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    train(parser().parse_args())
