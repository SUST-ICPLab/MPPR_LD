#!/usr/bin/env python3
"""Train the deterministic true-low32 to paired-high64 oracle refiner."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from refiner_common import (
    FORMAL_SEEDS,
    STAGE,
    STEP19C_ROOT,
    STEP_ROOT,
    DeterministicHigh64Refiner,
    high64_scale,
    low32_normalization,
    model_config,
    paired_refiner_loss,
    project_q2,
    repo_path,
    verify_inputs,
)

import sys

if str(STEP19C_ROOT.parent / "19b_external_anatomy_generation/scripts") not in sys.path:
    sys.path.insert(0, str(STEP19C_ROOT.parent / "19b_external_anatomy_generation/scripts"))

from common import atomic_torch_save, set_global_seed, sha256_file, write_json  # noqa: E402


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


def flip_batch(low: torch.Tensor, target: torch.Tensor, condition: torch.Tensor, probability: float):
    if probability <= 0:
        return low, target, condition
    selected = torch.rand((low.shape[0],), device=low.device) < probability
    if selected.any():
        low, target, condition = low.clone(), target.clone(), condition.clone()
        low[selected] = torch.flip(low[selected], dims=(2,))
        target[selected] = torch.flip(target[selected], dims=(2,))
        condition[selected] = torch.flip(condition[selected], dims=(2,))
    return low, target, condition


def scalar_metrics(values: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {key: float(value.detach().cpu()) for key, value in values.items()}


def mean_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def train_epoch(model, ema, loader, optimizer, scaler, mean, std, residual_scale, device, args):
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    rows: List[Dict[str, float]] = []
    max_batches = len(loader) if args.limit_train_batches == 0 else min(len(loader), args.limit_train_batches)
    for batch_index, (low, target_raw, condition, _) in enumerate(loader):
        if batch_index >= max_batches:
            break
        low = low.to(device, non_blocking=True).float()
        target_raw = target_raw.to(device, non_blocking=True).float()
        condition = condition.to(device, non_blocking=True).float()
        low, target_raw, condition = flip_batch(low, target_raw, condition, args.flip_probability)
        low_normalized = (low - mean) / std
        target_normalized = project_q2(target_raw / residual_scale)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            prediction = model(low_normalized, condition)
            losses = paired_refiner_loss(
                prediction,
                target_normalized,
                condition,
                residual_scale,
                args.gradient_weight,
                args.correlation_weight,
                args.outside_support_weight,
                args.charbonnier_epsilon,
            )
        group_start = (batch_index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
        group_size = min(args.gradient_accumulation_steps, max_batches - group_start)
        scaler.scale(losses["total"] / group_size).backward()
        if (batch_index + 1) % args.gradient_accumulation_steps == 0 or batch_index + 1 == max_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
                    ema_parameter.lerp_(parameter, 1.0 - args.ema_decay)
                for ema_buffer, model_buffer in zip(ema.buffers(), model.buffers()):
                    ema_buffer.copy_(model_buffer)
        rows.append(scalar_metrics(losses))
    if not rows:
        raise RuntimeError("No Step19D training batches were processed.")
    return mean_rows(rows)


@torch.inference_mode()
def validate(model, loader, mean, std, residual_scale, device, args):
    model.eval()
    rows: List[Dict[str, float]] = []
    max_batches = len(loader) if args.limit_val_batches == 0 else min(len(loader), args.limit_val_batches)
    for batch_index, (low, target_raw, condition, _) in enumerate(loader):
        if batch_index >= max_batches:
            break
        low = low.to(device).float()
        target_raw = target_raw.to(device).float()
        condition = condition.to(device).float()
        prediction = model((low - mean) / std, condition)
        losses = paired_refiner_loss(
            prediction,
            project_q2(target_raw / residual_scale),
            condition,
            residual_scale,
            args.gradient_weight,
            args.correlation_weight,
            args.outside_support_weight,
            args.charbonnier_epsilon,
        )
        rows.append(scalar_metrics(losses))
    if not rows:
        raise RuntimeError("No Step19D validation batches were processed.")
    return mean_rows(rows)


def make_scaler(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train(args: argparse.Namespace) -> None:
    if args.formal and args.seed not in FORMAL_SEEDS:
        raise RuntimeError("Formal Step19D seed must be one of %r." % (FORMAL_SEEDS,))
    if args.formal and (args.max_train_cases or args.max_val_cases or args.limit_train_batches or args.limit_val_batches):
        raise RuntimeError("Formal Step19D cannot limit cases or batches.")
    run_dir = args.output_dir / args.run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError("Step19D output directory is non-empty: %s" % run_dir)
    set_global_seed(args.seed, True)
    verified = verify_inputs(
        args.dataset,
        args.build_summary,
        args.dataset_audit,
        args.diagnosis_gate,
        args.baseline_gate,
        args.baseline_samples,
    )
    payload = verified["payload"]
    train_indices = verified["train_indices"][: args.max_train_cases or None]
    val_indices = verified["val_indices"][: args.max_val_cases or None]
    train_loader = DataLoader(
        PairedDataset(payload, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        PairedDataset(payload, val_indices),
        batch_size=args.validation_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    device = torch.device(args.device)
    mean, std = low32_normalization(payload, device)
    residual_scale = high64_scale(payload, device)
    model = DeterministicHigh64Refiner(
        base_channels=args.base_channels,
        dropout=args.dropout,
        use_checkpoint=args.activation_checkpointing,
    ).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.gradient_accumulation_steps))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs * steps_per_epoch),
        eta_min=args.learning_rate * args.minimum_learning_rate_fraction,
    )
    scaler = make_scaler(device, args.amp and device.type == "cuda")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    history: List[Dict[str, Any]] = []
    best_score = math.inf
    best_epoch = -1
    stale = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(
            model, ema, train_loader, optimizer, scaler, mean, std, residual_scale, device, args
        )
        for _ in range(steps_per_epoch):
            scheduler.step()
        val_metrics = validate(ema, val_loader, mean, std, residual_scale, device, args)
        score = val_metrics["total"]
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "selection_score": score,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(
            "[epoch %d] train=%.6f val=%.6f val_mae=%.6f val_cos=%.4f pred/target_rms=%.4f"
            % (
                epoch,
                train_metrics["total"],
                score,
                val_metrics["raw_mae"],
                val_metrics["cosine_similarity"],
                val_metrics["prediction_rms"] / max(val_metrics["target_rms"], 1e-8),
            ),
            flush=True,
        )
        state = {
            "stage": STAGE,
            "status": "FORMAL_CHECKPOINT" if args.formal else "SMOKE_CHECKPOINT_NOT_QUALITY_EVIDENCE",
            "epoch": epoch,
            "model_state": model.state_dict(),
            "ema_model_state": ema.state_dict(),
            "model_config": model_config(model),
            "loss_config": {
                "charbonnier_epsilon": args.charbonnier_epsilon,
                "gradient_weight": args.gradient_weight,
                "correlation_weight": args.correlation_weight,
                "outside_support_weight": args.outside_support_weight,
            },
            "evidence_hashes": verified["evidence_hashes"],
            "test_access_authorized": False,
            "test_used": False,
        }
        if score < best_score - args.min_delta:
            best_score = score
            best_epoch = epoch
            stale = 0
            atomic_torch_save(state, run_dir / "checkpoints/best.pt")
        else:
            stale += 1
        if epoch == args.epochs or epoch % args.save_every == 0:
            atomic_torch_save(state, run_dir / ("checkpoints/epoch_%04d.pt" % epoch))
        if stale >= args.patience_evaluations:
            print("[early-stop] patience=%d" % args.patience_evaluations, flush=True)
            break
    write_json(run_dir / "training_history.json", history)
    checkpoint_path = run_dir / "checkpoints/best.pt"
    write_json(
        run_dir / "run_contract.json",
        {
            "stage": STAGE,
            "formal": bool(args.formal),
            "run_name": args.run_name,
            "seed": args.seed,
            "model_config": model_config(model),
            "training_pair": "same_subject_true_low32_to_true_high_residual64",
            "stochastic_sampling": False,
            "external_data_role": "already_frozen_transfer_autoencoder_representation_only",
            "selection_split": "validation" if args.formal else "limited_validation_smoke",
            "selection_metric": "paired_charbonnier_plus_gradient_plus_correlation_plus_outside_support",
            "step16c_is_non_degradation_floor": True,
            "quality_claim_authorized": False,
            "evidence_hashes": verified["evidence_hashes"],
            "implementation_hashes": {
                "refiner_common_sha256": sha256_file(Path(__file__).with_name("refiner_common.py")),
                "train_oracle_refiner_sha256": sha256_file(Path(__file__).resolve()),
            },
            "test_access_authorized": False,
            "test_used": False,
        },
    )
    write_json(
        run_dir / "training_summary.json",
        {
            "status": (
                "STEP19D_ORACLE_TRAINING_COMPLETE_REQUIRES_VALIDATION"
                if args.formal
                else "STEP19D_ORACLE_SMOKE_COMPLETE_NOT_QUALITY_EVIDENCE"
            ),
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_selection_score": best_score,
            "best_checkpoint": repo_path(checkpoint_path),
            "best_checkpoint_sha256": sha256_file(checkpoint_path),
            "train_case_count": len(train_indices),
            "val_case_count": len(val_indices),
            "deterministic_output": True,
            "additional_step19c_high64_epochs_used": False,
            "quality_claim_authorized": False,
            "next_step": (
                "sample_and_audit_full_validation_against_step16c"
                if args.formal
                else "inspect_smoke_then_authorize_first_formal_seed"
            ),
            "test_access_authorized": False,
            "test_used": False,
        },
    )
    print("[done] Step19D deterministic oracle training -> %s" % run_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP19C_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP19C_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--diagnosis-gate", type=Path, default=STEP19C_ROOT / "evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json")
    result.add_argument("--baseline-gate", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json")
    result.add_argument("--baseline-samples", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs")
    result.add_argument("--run-name", required=True)
    result.add_argument("--formal", action="store_true")
    result.add_argument("--epochs", type=int, default=300)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--validation-batch-size", type=int, default=1)
    result.add_argument("--gradient-accumulation-steps", type=int, default=4)
    result.add_argument("--base-channels", type=int, default=24)
    result.add_argument("--dropout", type=float, default=0.05)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--minimum-learning-rate-fraction", type=float, default=0.05)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--ema-decay", type=float, default=0.999)
    result.add_argument("--charbonnier-epsilon", type=float, default=1e-3)
    result.add_argument("--gradient-weight", type=float, default=0.50)
    result.add_argument("--correlation-weight", type=float, default=0.10)
    result.add_argument("--outside-support-weight", type=float, default=0.10)
    result.add_argument("--flip-probability", type=float, default=0.50)
    result.add_argument("--patience-evaluations", type=int, default=30)
    result.add_argument("--min-delta", type=float, default=1e-5)
    result.add_argument("--save-every", type=int, default=50)
    result.add_argument("--max-train-cases", type=int, default=0)
    result.add_argument("--max-val-cases", type=int, default=0)
    result.add_argument("--limit-train-batches", type=int, default=0)
    result.add_argument("--limit-val-batches", type=int, default=0)
    result.add_argument("--seed", type=int, required=True)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--activation-checkpointing", action="store_true", default=True)
    result.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    return result


if __name__ == "__main__":
    train(parser().parse_args())
