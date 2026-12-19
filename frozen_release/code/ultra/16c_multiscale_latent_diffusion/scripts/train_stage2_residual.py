#!/usr/bin/env python3
"""Train Stage 2 full-volume Q-residual diffusion with a frozen 50/50 low mix."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import (
    CONDITION_CHANNEL_NAMES,
    atomic_torch_save,
    highpass_project,
    set_global_seed,
    sha256_file,
    torch_load_compatible,
    write_json,
)
from stage1_common import CosineVSchedule, clone_as_ema, low_normalization, normalize_low, update_ema
from stage2_common import (
    STAGE2_NAME,
    STAGE2_OOF_LOW_PROBABILITY,
    STAGE2_TRAINING_SEEDS,
    Stage2ResidualUNet,
    model_config,
    normalize_residual,
    project_unit_noise,
    residual_scale,
    selection_validation_lows,
    verify_stage2_inputs,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


class Stage2TrainDataset(Dataset):
    def __init__(
        self,
        residual: torch.Tensor,
        true_low: torch.Tensor,
        oof_low: torch.Tensor,
        condition64: torch.Tensor,
        train_indices: List[int],
    ):
        if len(train_indices) != len(oof_low):
            raise RuntimeError("OOF low must align one-to-one with the 56 train indices.")
        self.residual = residual
        self.true_low = true_low
        self.oof_low = oof_low
        self.condition64 = condition64
        self.train_indices = train_indices

    def __len__(self) -> int:
        return len(self.train_indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, ...]:
        source_index = self.train_indices[item]
        return (
            self.residual[source_index], self.true_low[source_index], self.oof_low[item],
            self.condition64[source_index], torch.tensor(source_index), torch.tensor(item),
        )


class Stage2ValidationDataset(Dataset):
    def __init__(
        self,
        residual: torch.Tensor,
        true_low: torch.Tensor,
        generated_low: torch.Tensor,
        condition64: torch.Tensor,
        val_indices: List[int],
    ):
        if tuple(generated_low.shape[:2]) != (len(val_indices), 2):
            raise RuntimeError("Validation generated low must provide two frozen variants per case.")
        self.residual = residual
        self.true_low = true_low
        self.generated_low = generated_low
        self.condition64 = condition64
        self.val_indices = val_indices

    def __len__(self) -> int:
        return len(self.val_indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, ...]:
        source_index = self.val_indices[item]
        return (
            self.residual[source_index], self.true_low[source_index], self.generated_low[item],
            self.condition64[source_index], torch.tensor(source_index), torch.tensor(item),
        )


def amp_scaler(device: torch.device, enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def augment_left_right(
    residual: torch.Tensor,
    true_low: torch.Tensor,
    oof_low: torch.Tensor,
    condition64: torch.Tensor,
    probability: float,
) -> Tuple[torch.Tensor, ...]:
    if probability <= 0:
        return residual, true_low, oof_low, condition64
    selected = torch.rand((residual.shape[0],), device=residual.device) < probability
    if selected.any():
        residual, true_low, oof_low, condition64 = (
            residual.clone(), true_low.clone(), oof_low.clone(), condition64.clone()
        )
        residual[selected] = torch.flip(residual[selected], dims=(2,))
        true_low[selected] = torch.flip(true_low[selected], dims=(2,))
        oof_low[selected] = torch.flip(oof_low[selected], dims=(2,))
        condition64[selected] = torch.flip(condition64[selected], dims=(2,))
    return residual, true_low, oof_low, condition64


def choose_training_low(
    true_low: torch.Tensor, oof_low: torch.Tensor, oof_probability: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    use_oof = torch.rand((true_low.shape[0],), device=true_low.device) < oof_probability
    shape = (true_low.shape[0],) + (1,) * (true_low.ndim - 1)
    selected = torch.where(use_oof.view(shape), oof_low, true_low)
    return selected, use_oof


def drop_conditions(
    low_normalized: torch.Tensor,
    condition64: torch.Tensor,
    full_probability: float,
    lesion_probability: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    low_result = low_normalized.clone()
    condition_result = condition64.clone()
    if full_probability > 0:
        full_drop = torch.rand((condition_result.shape[0],), device=condition_result.device) < full_probability
        low_result[full_drop] = 0
        condition_result[full_drop] = 0
    if lesion_probability > 0:
        lesion_drop = torch.rand((condition_result.shape[0],), device=condition_result.device) < lesion_probability
        condition_result[lesion_drop, 0:2] = 0
    return low_result, condition_result


def support_boundary(condition64: torch.Tensor) -> torch.Tensor:
    support = condition64[:, 2:3]
    dilated = F.max_pool3d(support, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool3d(-support, kernel_size=3, stride=1, padding=1)
    return (dilated - eroded).clamp(0, 1)


def weighted_projected_v_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    condition64: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    weight = torch.ones_like(condition64[:, 0:1], dtype=prediction.dtype)
    weight = weight + args.lesion_fraction_loss_weight * condition64[:, 0:1].to(prediction.dtype)
    weight = weight + args.lesion_presence_loss_weight * condition64[:, 1:2].to(prediction.dtype)
    weight = weight + args.support_loss_weight * condition64[:, 2:3].to(prediction.dtype)
    weight = weight + args.support_boundary_loss_weight * support_boundary(condition64).to(prediction.dtype)
    weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return ((prediction - target).square() * weight).mean()


def run_train_epoch(
    model: Stage2ResidualUNet,
    ema_model: Stage2ResidualUNet,
    loader: DataLoader,
    schedule: CosineVSchedule,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    residual_rms: torch.Tensor,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    losses: List[float] = []
    updates = 0
    oof_count = 0
    example_count = 0
    max_batches = len(loader) if args.limit_train_batches == 0 else min(len(loader), args.limit_train_batches)
    for batch_index, (raw_residual, true_low, oof_low, condition64, _, _) in enumerate(loader):
        if batch_index >= max_batches:
            break
        raw_residual = raw_residual.to(device, non_blocking=True).float()
        true_low = true_low.to(device, non_blocking=True).float()
        oof_low = oof_low.to(device, non_blocking=True).float()
        condition64 = condition64.to(device, non_blocking=True).float()
        raw_residual, true_low, oof_low, condition64 = augment_left_right(
            raw_residual, true_low, oof_low, condition64, args.left_right_flip_probability
        )
        selected_low, use_oof = choose_training_low(true_low, oof_low, args.oof_low_probability)
        oof_count += int(use_oof.sum().item())
        example_count += int(use_oof.numel())
        clean = normalize_residual(raw_residual, residual_rms)
        clean = highpass_project(clean)
        low_normalized = normalize_low(selected_low, low_mean, low_std)
        timesteps = torch.randint(0, schedule.timesteps, (clean.shape[0],), device=device)
        raw_noise = torch.randn_like(clean)
        noise = project_unit_noise(raw_noise)
        noisy = highpass_project(schedule.q_sample(clean, timesteps, noise))
        target = highpass_project(schedule.v_target(clean, timesteps, noise))
        model_low, model_condition = drop_conditions(
            low_normalized, condition64, args.condition_dropout, args.lesion_condition_dropout
        )
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            prediction = model(noisy, timesteps, model_low, model_condition)
            prediction = highpass_project(prediction.float())
            loss = weighted_projected_v_mse(prediction, target, condition64, args)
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
        "weighted_projected_v_mse": float(np.mean(losses)) if losses else math.nan,
        "batches": len(losses),
        "optimizer_updates": updates,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "oof_low_examples": oof_count,
        "true_low_examples": example_count - oof_count,
        "observed_oof_fraction": float(oof_count / example_count) if example_count else math.nan,
    }


@torch.inference_mode()
def fixed_validation(
    ema_model: Stage2ResidualUNet,
    loader: DataLoader,
    schedule: CosineVSchedule,
    residual_rms: torch.Tensor,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    ema_model.eval()
    generator = torch.Generator(device=device).manual_seed(args.validation_noise_seed)
    oracle_losses: List[float] = []
    generated_losses: List[float] = []
    for _ in range(args.validation_repeats):
        for raw_residual, true_low, generated_lows, condition64, _, _ in loader:
            raw_residual = raw_residual.to(device, non_blocking=True).float()
            true_low = true_low.to(device, non_blocking=True).float()
            generated_lows = generated_lows.to(device, non_blocking=True).float()
            condition64 = condition64.to(device, non_blocking=True).float()
            clean = highpass_project(normalize_residual(raw_residual, residual_rms))
            timesteps = torch.randint(
                0, schedule.timesteps, (clean.shape[0],), generator=generator, device=device
            )
            raw_noise = torch.randn(clean.shape, generator=generator, device=device, dtype=clean.dtype)
            noise = project_unit_noise(raw_noise)
            noisy = highpass_project(schedule.q_sample(clean, timesteps, noise))
            target = highpass_project(schedule.v_target(clean, timesteps, noise))
            oracle_low = normalize_low(true_low, low_mean, low_std)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                prediction = highpass_project(ema_model(noisy, timesteps, oracle_low, condition64).float())
                oracle_loss = weighted_projected_v_mse(prediction, target, condition64, args)
            oracle_losses.append(float(oracle_loss.cpu()))
            for variant in range(generated_lows.shape[1]):
                generated_low = normalize_low(generated_lows[:, variant], low_mean, low_std)
                with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                    prediction = highpass_project(ema_model(noisy, timesteps, generated_low, condition64).float())
                    generated_loss = weighted_projected_v_mse(prediction, target, condition64, args)
                generated_losses.append(float(generated_loss.cpu()))
    oracle = float(np.mean(oracle_losses))
    generated = float(np.mean(generated_losses))
    return {
        "fixed_oracle_weighted_projected_v_mse": oracle,
        "fixed_generated_low_weighted_projected_v_mse": generated,
        "fixed_mixed_selection_score": 0.5 * oracle + 0.5 * generated,
        "oracle_batches": len(oracle_losses),
        "generated_low_variant_batches": len(generated_losses),
    }


def capture_rng(loader_generator: torch.Generator) -> Dict[str, Any]:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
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
    model: Stage2ResidualUNet,
    verified: Dict[str, Any],
    optimizer_steps_per_epoch: int,
) -> Dict[str, Any]:
    payload = verified["payload"]
    metadata = payload["metadata"]
    scale = residual_scale(payload, "cpu")
    low_mean, low_std = low_normalization(payload, "cpu")
    return {
        "stage": STAGE2_NAME,
        "formal": bool(args.formal),
        "initialization": "fresh_random_no_step16b_or_stage1_weights",
        "model_config": model_config(model),
        "diffusion": {
            "schedule": "nichol_dhariwal_cosine", "prediction_type": "v",
            "timesteps": args.timesteps, "cosine_offset": args.cosine_offset,
            "projector": "Q=I-U(D), factor=4, applied_to_noise_prediction_and_every_sampling_step",
            "sampler_registered_for_gate": "deterministic_projected_ddim_v_eta0",
        },
        "training_condition_contract": {
            "true_low_probability": 1.0 - args.oof_low_probability,
            "oof_low_probability": args.oof_low_probability,
            "oof_low_is_random_not_paired_prediction": True,
            "low_condition_normalization": "global_56_train_low_mean_std_after_source_selection",
            "spatial_conditions": list(CONDITION_CHANNEL_NAMES),
        },
        "residual_contract": {
            "shape": [2, 64, 64, 64], "normalization": "56_train_channel_rms_scale_only_no_centering",
            "channel_rms_scale": scale.flatten().tolist(), "target_constraint": "D(residual)=0",
            "noise": "projected Gaussian Q noise with sqrt(64/63) marginal correction",
        },
        "training": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "learning_rate": args.learning_rate,
            "minimum_learning_rate_fraction": args.minimum_learning_rate_fraction,
            "weight_decay": args.weight_decay, "grad_clip": args.grad_clip, "ema_decay": args.ema_decay,
            "condition_dropout": args.condition_dropout,
            "lesion_condition_dropout": args.lesion_condition_dropout,
            "left_right_flip_probability": args.left_right_flip_probability,
            "lesion_fraction_loss_weight": args.lesion_fraction_loss_weight,
            "lesion_presence_loss_weight": args.lesion_presence_loss_weight,
            "support_loss_weight": args.support_loss_weight,
            "support_boundary_loss_weight": args.support_boundary_loss_weight,
            "validation_interval": args.validation_interval, "validation_repeats": args.validation_repeats,
            "validation_noise_seed": args.validation_noise_seed,
            "patience_evaluations": args.patience_evaluations, "min_delta": args.min_delta,
            "seed": args.seed, "amp": bool(args.amp), "deterministic": bool(args.deterministic),
            "limit_train_batches": args.limit_train_batches,
        },
        "selection": {
            "metric": "0.5*ema_fixed_true_low_projected_v_mse+0.5*ema_fixed_two_seed_generated_low_projected_v_mse",
            "split": "all_10_validation", "generated_low_variants_per_case": 2,
            "generated_low_sources": "first frozen sample from each independent Stage1 PASS seed",
            "test_used": False, "oracle_and_end_to_end_generation_gates_required": True,
        },
        "split_subjects": {
            split: [str(row["subject_id"]) for row in metadata if row["split"] == split]
            for split in ("train", "val")
        },
        "normalization": {
            "fit_split": "train", "low_mean": low_mean.flatten().tolist(),
            "low_std": low_std.flatten().tolist(), "residual_rms": scale.flatten().tolist(),
            "residual_centering": False,
        },
        "input_hashes": verified["stage2_input_hashes"],
        "implementation_hashes": {
            "stage2_common_sha256": sha256_file(HERE / "stage2_common.py"),
            "train_stage2_residual_sha256": sha256_file(Path(__file__).resolve()),
        },
        "official_validation_used_for_selection": True,
        "test_access_authorized": False, "test_used": False,
    }


def checkpoint_state(
    epoch: int,
    model: Stage2ResidualUNet,
    ema_model: Stage2ResidualUNet,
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
        "stage": STAGE2_NAME, "initialization": "fresh_random_no_step16b_or_stage1_weights",
        "epoch": epoch, "model_state": model.state_dict(), "ema_model_state": ema_model.state_dict(),
        "optimizer_state": optimizer.state_dict(), "lr_scheduler_state": lr_scheduler.state_dict(),
        "scaler_state": scaler.state_dict(), "history": history, "run_contract": run_contract,
        "model_config": run_contract["model_config"], "best_val": best_val, "best_epoch": best_epoch,
        "stale_evaluations": stale_evaluations, "rng_state": capture_rng(loader_generator),
        "test_used": False,
    }


def verify_formal_training_protocol(args: argparse.Namespace) -> None:
    """Reject silent deviations from the preregistered two-seed Stage 2 protocol."""
    registered: Dict[str, Any] = {
        "epochs": 400,
        "batch_size": 1,
        "validation_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "base_channels": 40,
        "time_dim": 192,
        "attention_heads": 4,
        "dropout": 0.10,
        "learning_rate": 1e-4,
        "minimum_learning_rate_fraction": 0.05,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "ema_decay": 0.999,
        "timesteps": 1000,
        "cosine_offset": 0.008,
        "oof_low_probability": STAGE2_OOF_LOW_PROBABILITY,
        "condition_dropout": 0.10,
        "lesion_condition_dropout": 0.10,
        "left_right_flip_probability": 0.50,
        "lesion_fraction_loss_weight": 2.0,
        "lesion_presence_loss_weight": 2.0,
        "support_loss_weight": 0.50,
        "support_boundary_loss_weight": 1.0,
        "validation_interval": 10,
        "validation_repeats": 2,
        "validation_noise_seed": 20260900,
        "patience_evaluations": 20,
        "min_delta": 1e-5,
        "save_every": 100,
        "limit_train_batches": 0,
        "num_workers": 0,
        "amp": True,
        "activation_checkpointing": True,
        "deterministic": True,
    }
    mismatches = {
        name: {"expected": expected, "observed": getattr(args, name)}
        for name, expected in registered.items()
        if getattr(args, name) != expected
    }
    if mismatches:
        raise ValueError(
            "Formal Stage 2 protocol differs from the preregistration: %r. "
            "Use the smoke run for feasibility changes; do not silently alter a formal seed."
            % mismatches
        )


def train(args: argparse.Namespace) -> None:
    if args.formal and args.seed not in STAGE2_TRAINING_SEEDS:
        raise ValueError("Formal Stage 2 seeds are frozen to %r." % (STAGE2_TRAINING_SEEDS,))
    if args.formal:
        verify_formal_training_protocol(args)
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.epochs < 1:
        raise ValueError("batch size, accumulation and epochs must be positive.")
    if args.validation_interval < 1 or args.validation_repeats < 1 or args.patience_evaluations < 1:
        raise ValueError("validation interval/repeats/patience must be positive.")
    probabilities = (
        args.oof_low_probability, args.condition_dropout,
        args.lesion_condition_dropout, args.left_right_flip_probability,
    )
    if any(value < 0 or value > 1 for value in probabilities):
        raise ValueError("Mix/dropout/augmentation probabilities must lie in [0,1].")
    if min(args.learning_rate, args.grad_clip, args.ema_decay) <= 0 or args.ema_decay >= 1:
        raise ValueError("learning rate/grad clip must be positive and EMA decay in (0,1).")

    set_global_seed(args.seed, args.deterministic)
    device = torch.device(args.device)
    verified = verify_stage2_inputs_from_args(args)
    payload = verified["payload"]
    residual = payload["residual_targets"].float().contiguous()
    low = payload["low_targets"].float().contiguous()
    condition64 = payload["conditions_64"].float().contiguous()
    indices = payload["split_indices"]
    generated_val_low = selection_validation_lows(verified)
    residual_rms = residual_scale(payload, device)
    low_mean, low_std = low_normalization(payload, device)
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Stage2TrainDataset(residual, low, verified["oof_low"], condition64, indices["train"]),
        batch_size=args.batch_size, shuffle=True, generator=loader_generator,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=False,
    )
    val_loader = DataLoader(
        Stage2ValidationDataset(residual, low, generated_val_low, condition64, indices["val"]),
        batch_size=args.validation_batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", drop_last=False,
    )
    max_batches = len(train_loader) if args.limit_train_batches == 0 else min(len(train_loader), args.limit_train_batches)
    updates_per_epoch = math.ceil(max_batches / args.gradient_accumulation_steps)
    if updates_per_epoch < 1:
        raise RuntimeError("Training configuration has no optimizer updates.")
    total_updates = args.epochs * updates_per_epoch
    model = Stage2ResidualUNet(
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
    run_contract = make_run_contract(args, model, verified, updates_per_epoch)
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
        if state.get("stage") != STAGE2_NAME or state.get("run_contract") != run_contract:
            raise RuntimeError("Stage 2 resume contract mismatch; evidence, code or hyperparameters changed.")
        model.load_state_dict(state["model_state"], strict=True)
        ema_model.load_state_dict(state["ema_model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        lr_scheduler.load_state_dict(state["lr_scheduler_state"])
        scaler.load_state_dict(state.get("scaler_state", {}))
        history = list(state.get("history", []))
        start_epoch = int(state["epoch"]) + 1
        best_val, best_epoch = float(state["best_val"]), int(state["best_epoch"])
        stale_evaluations = int(state["stale_evaluations"])
        restore_rng(state.get("rng_state"), loader_generator, device)
    write_json(run_dir / "run_contract.json", run_contract)
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_train_epoch(
            model, ema_model, train_loader, schedule, optimizer, lr_scheduler, scaler,
            residual_rms, low_mean, low_std, device, args,
        )
        evaluate = epoch == 1 or epoch % args.validation_interval == 0 or epoch == args.epochs
        validation = None
        improved = False
        if evaluate:
            validation = fixed_validation(
                ema_model, val_loader, schedule, residual_rms, low_mean, low_std, device, args
            )
            value = float(validation["fixed_mixed_selection_score"])
            improved = value < best_val - args.min_delta
            if improved:
                best_val, best_epoch, stale_evaluations = value, epoch, 0
            else:
                stale_evaluations += 1
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation})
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
            "best_fixed_mixed_selection_score": best_val, "stale_evaluations": stale_evaluations,
            "test_used": False, "generation_quality_not_yet_established": True,
        })
        oracle_text = "not-run" if validation is None else "%.6f" % validation["fixed_oracle_weighted_projected_v_mse"]
        generated_text = "not-run" if validation is None else "%.6f" % validation["fixed_generated_low_weighted_projected_v_mse"]
        print(
            "[epoch %04d] train_v=%.6f val_oracle=%s val_generated=%s lr=%.3e oof=%.3f best=%d"
            % (epoch, train_metrics["weighted_projected_v_mse"], oracle_text, generated_text,
               train_metrics["learning_rate"], train_metrics["observed_oof_fraction"], best_epoch), flush=True,
        )
        if evaluate and stale_evaluations >= args.patience_evaluations:
            print("[early-stop] no mixed validation improvement across %d evaluations" % stale_evaluations, flush=True)
            break
    if not best_path.is_file():
        raise RuntimeError("Training ended without a validation-selected best checkpoint.")
    write_json(run_dir / "training_summary.json", {
        "status": "TRAINING_COMPLETE_REQUIRES_ORACLE_AND_END_TO_END_GATES",
        "epochs_completed": int(history[-1]["epoch"]), "best_epoch": best_epoch,
        "best_fixed_mixed_selection_score": best_val, "best_checkpoint": best_path,
        "best_checkpoint_sha256": sha256_file(best_path), "test_used": False,
        "generation_quality_not_yet_established": True,
    })
    print("[done] Stage 2 training complete; oracle/end-to-end quality remains unproven: %s" % run_dir, flush=True)


def add_input_arguments(result: argparse.ArgumentParser, root: Path) -> None:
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
    result.add_argument("--promotion", type=Path, default=root / "evaluation/STAGE1_TWO_SEED_PROMOTION.json")
    result.add_argument("--stage1-gate-a", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260724_val_gate/STAGE1_VISUAL_GATE.json")
    result.add_argument("--stage1-gate-b", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260725_val_gate/STAGE1_VISUAL_GATE.json")
    result.add_argument("--stage1-sample-a", type=Path, default=root / "samples/step16c_stage1_low16_seed20260724_val_ddim100_g1p5/stage1_validation_samples.pt")
    result.add_argument("--stage1-sample-b", type=Path, default=root / "samples/step16c_stage1_low16_seed20260725_val_ddim100_g1p5/stage1_validation_samples.pt")
    result.add_argument("--oof-payload", type=Path, default=root / "oof/step16c_stage1_crossfit_v1/stage1_train_oof_low.pt")
    result.add_argument("--oof-audit", type=Path, default=root / "evaluation/step16c_stage1_crossfit_oof_gate/stage1_oof_audit_summary.json")
    result.add_argument("--oof-gate", type=Path, default=root / "evaluation/step16c_stage1_crossfit_oof_gate/OOF_VISUAL_GATE.json")
    result.add_argument("--oof-montage-sagittal", type=Path, default=root / "evaluation/step16c_stage1_crossfit_oof_gate/stage1_oof_sagittal.png")
    result.add_argument("--oof-montage-coronal", type=Path, default=root / "evaluation/step16c_stage1_crossfit_oof_gate/stage1_oof_coronal.png")
    result.add_argument("--oof-montage-axial", type=Path, default=root / "evaluation/step16c_stage1_crossfit_oof_gate/stage1_oof_axial.png")


def verify_stage2_inputs_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    return verify_stage2_inputs(
        args.dataset, args.numeric_audit, args.support_gate, args.support_montage,
        args.scale_summary, args.scale_metrics,
        {"sagittal": args.scale_montage_sagittal, "coronal": args.scale_montage_coronal, "axial": args.scale_montage_axial},
        args.scale_gate, args.autoencoder_checkpoint, args.autoencoder_implementation, args.latent_path,
        args.promotion, args.stage1_gate_a, args.stage1_gate_b, args.stage1_sample_a, args.stage1_sample_b,
        args.oof_payload, args.oof_audit, args.oof_gate,
        {"sagittal": args.oof_montage_sagittal, "coronal": args.oof_montage_coronal, "axial": args.oof_montage_axial},
    )


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
    result = argparse.ArgumentParser(description="Train Step16C Stage 2 projected 64^3 residual diffusion.")
    add_input_arguments(result, root)
    result.add_argument("--output-dir", type=Path, default=root / "outputs")
    result.add_argument("--run-name", required=True)
    result.add_argument("--formal", action="store_true")
    result.add_argument("--epochs", type=int, default=400)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--validation-batch-size", type=int, default=1)
    result.add_argument("--gradient-accumulation-steps", type=int, default=4)
    result.add_argument("--base-channels", type=int, default=40)
    result.add_argument("--time-dim", type=int, default=192)
    result.add_argument("--attention-heads", type=int, default=4)
    result.add_argument("--dropout", type=float, default=0.10)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--minimum-learning-rate-fraction", type=float, default=0.05)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--ema-decay", type=float, default=0.999)
    result.add_argument("--timesteps", type=int, default=1000)
    result.add_argument("--cosine-offset", type=float, default=0.008)
    result.add_argument("--oof-low-probability", type=float, default=STAGE2_OOF_LOW_PROBABILITY)
    result.add_argument("--condition-dropout", type=float, default=0.10)
    result.add_argument("--lesion-condition-dropout", type=float, default=0.10)
    result.add_argument("--left-right-flip-probability", type=float, default=0.50)
    result.add_argument("--lesion-fraction-loss-weight", type=float, default=2.0)
    result.add_argument("--lesion-presence-loss-weight", type=float, default=2.0)
    result.add_argument("--support-loss-weight", type=float, default=0.50)
    result.add_argument("--support-boundary-loss-weight", type=float, default=1.0)
    result.add_argument("--validation-interval", type=int, default=10)
    result.add_argument("--validation-repeats", type=int, default=2)
    result.add_argument("--validation-noise-seed", type=int, default=20260900)
    result.add_argument("--patience-evaluations", type=int, default=20)
    result.add_argument("--min-delta", type=float, default=1e-5)
    result.add_argument("--save-every", type=int, default=100)
    result.add_argument("--limit-train-batches", type=int, default=0)
    result.add_argument("--seed", type=int, default=STAGE2_TRAINING_SEEDS[0])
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
