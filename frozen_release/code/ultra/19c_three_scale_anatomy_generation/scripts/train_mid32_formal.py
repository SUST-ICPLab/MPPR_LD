#!/usr/bin/env python3
"""Formal two-seed trainer for Step19C 16-to-32 Q2 residual diffusion."""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mid32_common import (
    MID32_STAGE,
    CosineVSchedule,
    Mid32ResidualUNet,
    low16_normalization,
    model_config,
    project_q2,
    project_unit_noise_q2,
    residual_scale,
)
from mid32_formal_inputs import verify_formal_inputs
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import atomic_torch_save, set_global_seed, sha256_file, torch_load_compatible, write_json  # noqa: E402
from stage1_common import clone_as_ema, update_ema  # noqa: E402


FORMAL_SEEDS = (20260734, 20260735)
OOF_PROBABILITY = 0.5


class TrainDataset(Dataset):
    def __init__(self, payload: Dict[str, Any], oof_low: torch.Tensor, indices: List[int]):
        if len(indices) != len(oof_low):
            raise RuntimeError("OOF low must align one-to-one with all train indices.")
        self.payload, self.oof_low, self.indices = payload, oof_low, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, ...]:
        source = self.indices[item]
        return (
            self.payload["mid_residual32_targets"][source], self.payload["low16_targets"][source],
            self.oof_low[item], self.payload["conditions_32"][source],
        )


class ValidationDataset(Dataset):
    def __init__(self, payload: Dict[str, Any], generated_low: torch.Tensor, indices: List[int]):
        if tuple(generated_low.shape[:2]) != (len(indices), 2):
            raise RuntimeError("Validation low must have two frozen generated variants per case.")
        self.payload, self.generated_low, self.indices = payload, generated_low, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, ...]:
        source = self.indices[item]
        return (
            self.payload["mid_residual32_targets"][source], self.payload["low16_targets"][source],
            self.generated_low[item], self.payload["conditions_32"][source],
        )


def amp_scaler(device: torch.device, enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def augment_left_right(*values: torch.Tensor, probability: float) -> Tuple[torch.Tensor, ...]:
    if probability <= 0:
        return values
    selected = torch.rand((values[0].shape[0],), device=values[0].device) < probability
    outputs = [value.clone() for value in values]
    if selected.any():
        for value in outputs:
            value[selected] = torch.flip(value[selected], dims=(2,))
    return tuple(outputs)


def choose_low(true_low: torch.Tensor, oof_low: torch.Tensor, probability: float) -> Tuple[torch.Tensor, torch.Tensor]:
    use_oof = torch.rand((true_low.shape[0],), device=true_low.device) < probability
    shape = (true_low.shape[0],) + (1,) * (true_low.ndim - 1)
    return torch.where(use_oof.view(shape), oof_low, true_low), use_oof


def drop_conditions(low: torch.Tensor, condition: torch.Tensor, full_probability: float, lesion_probability: float) -> Tuple[torch.Tensor, torch.Tensor]:
    low, condition = low.clone(), condition.clone()
    if full_probability > 0:
        selected = torch.rand((len(low),), device=low.device) < full_probability
        low[selected], condition[selected] = 0, 0
    if lesion_probability > 0:
        selected = torch.rand((len(low),), device=low.device) < lesion_probability
        condition[selected, 0:2] = 0
    return low, condition


def weighted_loss(prediction: torch.Tensor, target: torch.Tensor, condition: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    support = condition[:, 2:3]
    boundary = (F.max_pool3d(support, 3, 1, 1) + F.max_pool3d(-support, 3, 1, 1)).clamp(0, 1)
    weight = torch.ones_like(condition[:, 0:1], dtype=prediction.dtype)
    weight = weight + args.lesion_fraction_loss_weight * condition[:, 0:1]
    weight = weight + args.lesion_presence_loss_weight * condition[:, 1:2]
    weight = weight + args.support_loss_weight * support
    weight = weight + args.support_boundary_loss_weight * boundary
    weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return ((prediction - target).square() * weight).mean()


def run_train_epoch(model: Mid32ResidualUNet, ema: Mid32ResidualUNet, loader: DataLoader, schedule: CosineVSchedule, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any, residual_rms: torch.Tensor, low_mean: torch.Tensor, low_std: torch.Tensor, device: torch.device, args: argparse.Namespace) -> Dict[str, float]:
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    losses: List[float] = []
    oof_count = examples = updates = 0
    for batch_index, (raw_residual, true_low, oof_low, condition) in enumerate(loader):
        raw_residual, true_low, oof_low, condition = [value.to(device, non_blocking=True).float() for value in (raw_residual, true_low, oof_low, condition)]
        raw_residual, true_low, oof_low, condition = augment_left_right(raw_residual, true_low, oof_low, condition, probability=args.left_right_flip_probability)
        selected_low, selected_oof = choose_low(true_low, oof_low, args.oof_low_probability)
        oof_count += int(selected_oof.sum()); examples += int(selected_oof.numel())
        clean = project_q2(raw_residual / residual_rms)
        low = (selected_low - low_mean) / low_std
        timesteps = torch.randint(0, schedule.timesteps, (len(clean),), device=device)
        noise = project_unit_noise_q2(torch.randn_like(clean))
        noisy = project_q2(schedule.q_sample(clean, timesteps, noise))
        target = project_q2(schedule.v_target(clean, timesteps, noise))
        model_low, model_condition = drop_conditions(low, condition, args.condition_dropout, args.lesion_condition_dropout)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            prediction = project_q2(model(noisy, timesteps, model_low, model_condition).float())
            loss = weighted_loss(prediction, target, condition, args)
        group_start = (batch_index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
        group_size = min(args.gradient_accumulation_steps, len(loader) - group_start)
        scaler.scale(loss / group_size).backward()
        should_step = (batch_index + 1) % args.gradient_accumulation_steps == 0 or batch_index + 1 == len(loader)
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            scheduler.step(); update_ema(ema, model, args.ema_decay); updates += 1
        losses.append(float(loss.detach().cpu()))
    return {
        "weighted_projected_v_mse": float(np.mean(losses)), "batches": len(losses),
        "optimizer_updates": updates, "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "oof_low_examples": oof_count, "true_low_examples": examples - oof_count,
        "observed_oof_fraction": float(oof_count / examples),
    }


@torch.inference_mode()
def fixed_validation(ema: Mid32ResidualUNet, loader: DataLoader, schedule: CosineVSchedule, residual_rms: torch.Tensor, low_mean: torch.Tensor, low_std: torch.Tensor, device: torch.device, args: argparse.Namespace) -> Dict[str, float]:
    ema.eval()
    generator = torch.Generator(device=device).manual_seed(args.validation_noise_seed)
    oracle_losses: List[float] = []
    generated_losses: List[float] = []
    for _ in range(args.validation_repeats):
        for raw_residual, true_low, generated_lows, condition in loader:
            raw_residual, true_low, generated_lows, condition = [value.to(device, non_blocking=True).float() for value in (raw_residual, true_low, generated_lows, condition)]
            clean = project_q2(raw_residual / residual_rms)
            timesteps = torch.randint(0, schedule.timesteps, (len(clean),), generator=generator, device=device)
            noise = project_unit_noise_q2(torch.randn(clean.shape, generator=generator, device=device, dtype=clean.dtype))
            noisy = project_q2(schedule.q_sample(clean, timesteps, noise))
            target = project_q2(schedule.v_target(clean, timesteps, noise))
            lows = [(true_low - low_mean) / low_std] + [(generated_lows[:, index] - low_mean) / low_std for index in range(2)]
            for index, low in enumerate(lows):
                with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                    prediction = project_q2(ema(noisy, timesteps, low, condition).float())
                    value = float(weighted_loss(prediction, target, condition, args).cpu())
                (oracle_losses if index == 0 else generated_losses).append(value)
    oracle, generated = float(np.mean(oracle_losses)), float(np.mean(generated_losses))
    return {
        "fixed_oracle_weighted_projected_v_mse": oracle,
        "fixed_generated_low_weighted_projected_v_mse": generated,
        "fixed_mixed_selection_score": 0.5 * oracle + 0.5 * generated,
        "oracle_batches": len(oracle_losses), "generated_low_variant_batches": len(generated_losses),
    }


def capture_rng(generator: torch.Generator) -> Dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], "loader_generator": generator.get_state()}


def restore_rng(value: Dict[str, Any], generator: torch.Generator, device: torch.device) -> None:
    random.setstate(value["python"]); np.random.set_state(value["numpy"]); torch.set_rng_state(value["torch_cpu"].cpu()); generator.set_state(value["loader_generator"].cpu())
    if device.type == "cuda":
        states = value.get("torch_cuda") or []
        if len(states) != torch.cuda.device_count():
            raise RuntimeError("CUDA topology differs; exact resume is impossible.")
        torch.cuda.set_rng_state_all([state.cpu() for state in states])


def verify_protocol(args: argparse.Namespace) -> None:
    if not args.formal or args.seed not in FORMAL_SEEDS:
        raise ValueError("Formal Mid32 requires --formal and seed %r." % (FORMAL_SEEDS,))
    expected = {
        "epochs": 400, "batch_size": 1, "validation_batch_size": 1, "gradient_accumulation_steps": 4,
        "base_channels": 40, "time_dim": 192, "attention_heads": 4, "dropout": 0.10,
        "learning_rate": 1e-4, "minimum_learning_rate_fraction": 0.05, "weight_decay": 1e-4,
        "grad_clip": 1.0, "ema_decay": 0.999, "timesteps": 1000, "cosine_offset": 0.008,
        "oof_low_probability": OOF_PROBABILITY, "condition_dropout": 0.10, "lesion_condition_dropout": 0.10,
        "left_right_flip_probability": 0.50, "lesion_fraction_loss_weight": 2.0,
        "lesion_presence_loss_weight": 2.0, "support_loss_weight": 0.50,
        "support_boundary_loss_weight": 1.0, "validation_interval": 10, "validation_repeats": 2,
        "validation_noise_seed": 20260910, "patience_evaluations": 20, "min_delta": 1e-5,
        "save_every": 100, "num_workers": 0, "amp": True, "deterministic": True,
    }
    mismatches = {name: {"expected": value, "observed": getattr(args, name)} for name, value in expected.items() if getattr(args, name) != value}
    if mismatches:
        raise ValueError("Formal Mid32 protocol changed: %r" % mismatches)


def make_contract(args: argparse.Namespace, model: Mid32ResidualUNet, verified: Dict[str, Any], input_audit: Dict[str, Any], steps_per_epoch: int) -> Dict[str, Any]:
    payload = verified["payload"]
    scale = residual_scale(payload, "cpu")
    low_mean, low_std = low16_normalization(payload, "cpu")
    return {
        "stage": MID32_STAGE, "formal": True, "initialization": "fresh_random_no_step19b_stage2_weights",
        "model_config": model_config(model),
        "diffusion": {"schedule": "nichol_dhariwal_cosine", "prediction_type": "v", "timesteps": args.timesteps, "cosine_offset": args.cosine_offset, "projector": "Q2=I-U2(D2), applied throughout training and sampling"},
        "training_condition_contract": {"true_low16_probability": 0.5, "oof_low16_probability": 0.5, "spatial_conditions": list(payload["condition_channel_names"])},
        "target_contract": {"shape": [2, 32, 32, 32], "constraint": "D2(mid_residual32)=0", "normalization": "56_train_channel_rms_scale_only_no_centering", "channel_rms_scale": scale.flatten().tolist()},
        "training": {"epochs": args.epochs, "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps, "effective_batch_size": args.batch_size * args.gradient_accumulation_steps, "optimizer_steps_per_epoch": steps_per_epoch, "learning_rate": args.learning_rate, "minimum_learning_rate_fraction": args.minimum_learning_rate_fraction, "weight_decay": args.weight_decay, "grad_clip": args.grad_clip, "ema_decay": args.ema_decay, "condition_dropout": args.condition_dropout, "lesion_condition_dropout": args.lesion_condition_dropout, "left_right_flip_probability": args.left_right_flip_probability, "validation_interval": args.validation_interval, "validation_repeats": args.validation_repeats, "validation_noise_seed": args.validation_noise_seed, "patience_evaluations": args.patience_evaluations, "seed": args.seed, "amp": args.amp, "deterministic": args.deterministic},
        "selection": {"metric": "0.5*ema_fixed_true_low16_v_mse+0.5*ema_fixed_two_seed_generated_low16_v_mse", "split": "all_10_validation", "test_used": False, "generation_gates_required": True},
        "normalization": {"fit_split": "train", "low16_mean": low_mean.flatten().tolist(), "low16_std": low_std.flatten().tolist(), "mid_residual32_rms": scale.flatten().tolist(), "residual_centering": False},
        "input_hashes": verified["hashes"], "formal_input_audit_sha256": sha256_file(args.formal_input_audit),
        "implementation_hashes": {"mid32_common_sha256": sha256_file(Path(__file__).with_name("mid32_common.py")), "mid32_formal_inputs_sha256": sha256_file(Path(__file__).with_name("mid32_formal_inputs.py")), "trainer_sha256": sha256_file(Path(__file__).resolve())},
        "official_validation_used_for_selection": True, "test_access_authorized": False, "test_used": False,
    }


def train(args: argparse.Namespace) -> None:
    verify_protocol(args)
    input_audit = load_json(args.formal_input_audit)
    if input_audit.get("status") != "FORMAL_INPUT_PASS_READY_FOR_MID32_TRAINING" or input_audit.get("flags") != [] or input_audit.get("test_used") is not False:
        raise RuntimeError("Formal Mid32 input audit is not PASS.")
    verified = verify_formal_inputs(args.dataset, args.build_summary, args.dataset_audit, args.smoke_audit)
    if input_audit.get("dataset_sha256") != sha256_file(args.dataset) or input_audit.get("smoke_audit_sha256") != sha256_file(args.smoke_audit):
        raise RuntimeError("Formal input audit is stale.")
    set_global_seed(args.seed, args.deterministic)
    device = torch.device(args.device)
    payload = verified["payload"]
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(TrainDataset(payload, verified["oof_low"], verified["train_indices"]), batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(ValidationDataset(payload, verified["validation_generated_low"], verified["val_indices"]), batch_size=args.validation_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    model = Mid32ResidualUNet(args.base_channels, args.time_dim, args.dropout, args.attention_heads).to(device)
    ema = clone_as_ema(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps_per_epoch, eta_min=args.learning_rate * args.minimum_learning_rate_fraction)
    scaler = amp_scaler(device, args.amp and device.type == "cuda")
    schedule = CosineVSchedule(args.timesteps, device, args.cosine_offset)
    residual_rms = residual_scale(payload, device); low_mean, low_std = low16_normalization(payload, device)
    contract = make_contract(args, model, verified, input_audit, steps_per_epoch)
    run_dir = args.output_dir / args.run_name; latest = run_dir / "latest.pt"; best_path = run_dir / "checkpoints/best.pt"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise RuntimeError("Run directory is non-empty; use --resume or a new run name: %s" % run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []; start_epoch = 1; best = math.inf; best_epoch = stale = 0
    if args.resume:
        state = torch_load_compatible(latest, device)
        if state.get("stage") != MID32_STAGE or state.get("run_contract") != contract:
            raise RuntimeError("Mid32 resume contract mismatch.")
        model.load_state_dict(state["model_state"]); ema.load_state_dict(state["ema_model_state"]); optimizer.load_state_dict(state["optimizer_state"]); scheduler.load_state_dict(state["lr_scheduler_state"]); scaler.load_state_dict(state.get("scaler_state", {}))
        history = list(state["history"]); start_epoch = int(state["epoch"]) + 1; best = float(state["best_val"]); best_epoch = int(state["best_epoch"]); stale = int(state["stale_evaluations"]); restore_rng(state["rng_state"], generator, device)
    write_json(run_dir / "run_contract.json", contract)
    for epoch in range(start_epoch, args.epochs + 1):
        training = run_train_epoch(model, ema, train_loader, schedule, optimizer, scheduler, scaler, residual_rms, low_mean, low_std, device, args)
        validation = fixed_validation(ema, val_loader, schedule, residual_rms, low_mean, low_std, device, args) if epoch == 1 or epoch % args.validation_interval == 0 or epoch == args.epochs else None
        improved = validation is not None and validation["fixed_mixed_selection_score"] < best - args.min_delta
        if validation is not None:
            if improved: best, best_epoch, stale = float(validation["fixed_mixed_selection_score"]), epoch, 0
            else: stale += 1
        history.append({"epoch": epoch, "train": training, "validation": validation})
        state = {"stage": MID32_STAGE, "epoch": epoch, "model_state": model.state_dict(), "ema_model_state": ema.state_dict(), "optimizer_state": optimizer.state_dict(), "lr_scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(), "history": history, "run_contract": contract, "model_config": contract["model_config"], "best_val": best, "best_epoch": best_epoch, "stale_evaluations": stale, "rng_state": capture_rng(generator), "test_used": False}
        atomic_torch_save(state, latest)
        if improved: atomic_torch_save(state, best_path)
        if epoch % args.save_every == 0 or epoch == args.epochs: atomic_torch_save(state, run_dir / ("checkpoints/epoch_%04d.pt" % epoch))
        write_json(run_dir / "training_history.json", history)
        write_json(run_dir / "training_summary.json", {"status": "running", "epoch": epoch, "best_epoch": best_epoch, "best_fixed_mixed_selection_score": best, "test_used": False, "generation_quality_not_yet_established": True})
        print("[epoch %04d] train=%.6f val=%s oof=%.3f best=%d" % (epoch, training["weighted_projected_v_mse"], "not-run" if validation is None else "%.6f" % validation["fixed_mixed_selection_score"], training["observed_oof_fraction"], best_epoch), flush=True)
        if validation is not None and stale >= args.patience_evaluations:
            print("[early-stop] stale evaluations=%d" % stale, flush=True); break
    if not best_path.is_file():
        raise RuntimeError("Training ended without a validation-selected checkpoint.")
    write_json(run_dir / "training_summary.json", {"status": "TRAINING_COMPLETE_REQUIRES_MID32_GENERATION_GATES", "epochs_completed": int(history[-1]["epoch"]), "best_epoch": best_epoch, "best_fixed_mixed_selection_score": best, "best_checkpoint": repo_path(best_path), "best_checkpoint_sha256": sha256_file(best_path), "test_used": False, "generation_quality_not_yet_established": True})
    print("[done] formal Mid32 training complete; generation quality remains unproven: %s" % run_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train formal Step19C Mid32 diffusion.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--smoke-audit", type=Path, default=STEP_ROOT / "audit/mid32_smoke/audit_summary.json")
    result.add_argument("--formal-input-audit", type=Path, default=STEP_ROOT / "audit/mid32_formal_inputs/audit_summary.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs")
    result.add_argument("--run-name", required=True); result.add_argument("--formal", action="store_true")
    result.add_argument("--epochs", type=int, default=400); result.add_argument("--batch-size", type=int, default=1); result.add_argument("--validation-batch-size", type=int, default=1); result.add_argument("--gradient-accumulation-steps", type=int, default=4)
    result.add_argument("--base-channels", type=int, default=40); result.add_argument("--time-dim", type=int, default=192); result.add_argument("--attention-heads", type=int, default=4); result.add_argument("--dropout", type=float, default=0.10)
    result.add_argument("--learning-rate", type=float, default=1e-4); result.add_argument("--minimum-learning-rate-fraction", type=float, default=0.05); result.add_argument("--weight-decay", type=float, default=1e-4); result.add_argument("--grad-clip", type=float, default=1.0); result.add_argument("--ema-decay", type=float, default=0.999)
    result.add_argument("--timesteps", type=int, default=1000); result.add_argument("--cosine-offset", type=float, default=0.008); result.add_argument("--oof-low-probability", type=float, default=OOF_PROBABILITY); result.add_argument("--condition-dropout", type=float, default=0.10); result.add_argument("--lesion-condition-dropout", type=float, default=0.10); result.add_argument("--left-right-flip-probability", type=float, default=0.50)
    result.add_argument("--lesion-fraction-loss-weight", type=float, default=2.0); result.add_argument("--lesion-presence-loss-weight", type=float, default=2.0); result.add_argument("--support-loss-weight", type=float, default=0.50); result.add_argument("--support-boundary-loss-weight", type=float, default=1.0)
    result.add_argument("--validation-interval", type=int, default=10); result.add_argument("--validation-repeats", type=int, default=2); result.add_argument("--validation-noise-seed", type=int, default=20260910); result.add_argument("--patience-evaluations", type=int, default=20); result.add_argument("--min-delta", type=float, default=1e-5); result.add_argument("--save-every", type=int, default=100)
    result.add_argument("--seed", type=int, default=FORMAL_SEEDS[0]); result.add_argument("--num-workers", type=int, default=0); result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True); result.add_argument("--no-amp", dest="amp", action="store_false"); result.add_argument("--deterministic", action="store_true", default=True); result.add_argument("--non-deterministic", dest="deterministic", action="store_false"); result.add_argument("--resume", action="store_true")
    return result


if __name__ == "__main__":
    train(parser().parse_args())
