#!/usr/bin/env python3
"""Smoke-only trainer for the Step19C 16-to-32 Q2 residual stage."""

from __future__ import annotations

import argparse
import copy
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mid32_common import MID32_STAGE, CosineVSchedule, Mid32ResidualUNet, low16_normalization, model_config, project_q2, project_unit_noise_q2, residual_scale
from three_scale_common import STEP_ROOT, load_json, repo_path

import sys
from three_scale_common import STEP19B_SCRIPTS
if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))
from common import atomic_torch_save, set_global_seed, sha256_file, torch_load_compatible, write_json  # noqa: E402


class Mid32Dataset(Dataset):
    def __init__(self, payload: Dict[str, Any], indices: List[int]):
        self.payload, self.indices = payload, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, ...]:
        index = self.indices[item]
        return self.payload["mid_residual32_targets"][index], self.payload["low16_targets"][index], self.payload["conditions_32"][index]


def verify_inputs(args: argparse.Namespace) -> tuple[Dict[str, Any], Dict[str, Any]]:
    if args.formal:
        raise RuntimeError("Formal Mid32 training is locked until generated-low16 OOF and validation conditioning are implemented and audited.")
    build = load_json(args.build_summary)
    audit = load_json(args.audit_summary)
    if build.get("output_sha256") != sha256_file(args.dataset):
        raise RuntimeError("Dataset differs from the build receipt.")
    if audit.get("status") != "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" or audit.get("flags") != []:
        raise RuntimeError("Mid32 smoke requires the independent dataset PASS.")
    if audit.get("dataset_sha256") != sha256_file(args.dataset) or audit.get("test_used") is not False:
        raise RuntimeError("Dataset audit identity/test-isolation changed.")
    payload = torch_load_compatible(args.dataset, "cpu")
    isolation = payload.get("test_isolation") or {}
    if isolation.get("test_physically_excluded_from_payload") is not True or isolation.get("test_permanently_forbidden_for_step19c_model_selection") is not True:
        raise RuntimeError("Step19C payload lacks test isolation.")
    return payload, audit


def run_epoch(model: Mid32ResidualUNet, ema: Mid32ResidualUNet, loader: DataLoader, schedule: CosineVSchedule, optimizer: torch.optim.Optimizer, scale: torch.Tensor, low_mean: torch.Tensor, low_std: torch.Tensor, device: torch.device, limit: int, train: bool) -> float:
    model.train(train)
    losses: List[float] = []
    context = torch.enable_grad() if train else torch.inference_mode()
    with context:
        for batch_index, (raw_residual, low16, condition32) in enumerate(loader):
            if limit and batch_index >= limit:
                break
            raw_residual = raw_residual.to(device).float()
            low16 = low16.to(device).float()
            condition32 = condition32.to(device).float()
            clean = project_q2(raw_residual / scale)
            low_normalized = (low16 - low_mean) / low_std
            timesteps = torch.randint(0, schedule.timesteps, (len(clean),), device=device)
            noise = project_unit_noise_q2(torch.randn_like(clean))
            noisy = project_q2(schedule.q_sample(clean, timesteps, noise))
            target = project_q2(schedule.v_target(clean, timesteps, noise))
            prediction = project_q2(model(noisy, timesteps, low_normalized, condition32))
            weight = 1.0 + 2.0 * condition32[:, 0:1] + 2.0 * condition32[:, 1:2] + 0.5 * condition32[:, 2:3]
            weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
            loss = ((prediction - target).square() * weight).mean()
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                with torch.no_grad():
                    for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
                        ema_parameter.lerp_(parameter, 0.01)
                    for ema_buffer, model_buffer in zip(ema.buffers(), model.buffers()):
                        ema_buffer.copy_(model_buffer)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else math.nan


def train(args: argparse.Namespace) -> None:
    set_global_seed(args.seed, args.deterministic)
    payload, audit = verify_inputs(args)
    device = torch.device(args.device)
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(Mid32Dataset(payload, train_indices), batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(Mid32Dataset(payload, val_indices), batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = Mid32ResidualUNet(args.base_channels, args.time_dim, args.dropout, args.attention_heads).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    schedule = CosineVSchedule(args.timesteps, device)
    scale = residual_scale(payload, device)
    low_mean, low_std = low16_normalization(payload, device)
    history: List[Dict[str, Any]] = []
    best = math.inf
    output_dir = STEP_ROOT / "outputs" / args.run_name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Output directory is non-empty: %s" % output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, ema, train_loader, schedule, optimizer, scale, low_mean, low_std, device, args.limit_train_batches, True)
        val_loss = run_epoch(ema, ema, val_loader, schedule, optimizer, scale, low_mean, low_std, device, args.limit_val_batches, False)
        row = {"epoch": epoch, "train_weighted_projected_v_mse": train_loss, "val_weighted_projected_v_mse": val_loss}
        history.append(row)
        print("[epoch %d] train=%.6f val=%.6f" % (epoch, train_loss, val_loss), flush=True)
        if val_loss < best:
            best = val_loss
            checkpoint_dir = output_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            atomic_torch_save({
                "stage": MID32_STAGE, "status": "SMOKE_CHECKPOINT_NOT_FORMAL",
                "epoch": epoch, "model_state": model.state_dict(), "ema_model_state": ema.state_dict(),
                "model_config": model_config(model), "dataset_sha256": sha256_file(args.dataset),
                "audit_summary_sha256": sha256_file(args.audit_summary), "test_used": False,
            }, checkpoint_dir / "best.pt")
    write_json(output_dir / "training_history.json", history)
    write_json(output_dir / "run_contract.json", {
        "stage": MID32_STAGE, "formal": False, "smoke_only": True,
        "run_name": args.run_name, "seed": args.seed, "epochs": args.epochs,
        "dataset": repo_path(args.dataset), "dataset_sha256": sha256_file(args.dataset),
        "dataset_audit": repo_path(args.audit_summary), "dataset_audit_sha256": sha256_file(args.audit_summary),
        "dataset_audit_status": audit.get("status"), "model_config": model_config(model),
        "training_condition": "true_low16_only_smoke",
        "generated_low16_oof_used": False, "official_validation_selection_authorized": False,
        "formal_training_authorized": False, "test_used": False,
        "next_step": "audit_smoke_then_implement_generated_low16_oof_conditioning",
    })
    (output_dir / "SMOKE_STATUS.txt").write_text("SMOKE_PASS_NOT_FORMAL\n", encoding="utf-8")
    print("[done] Mid32 smoke -> %s" % output_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run Step19C Mid32 Q2 smoke training.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--audit-summary", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--run-name", default="step19c_mid32_q2_smoke")
    result.add_argument("--epochs", type=int, default=1)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--base-channels", type=int, default=8)
    result.add_argument("--time-dim", type=int, default=32)
    result.add_argument("--dropout", type=float, default=0.0)
    result.add_argument("--attention-heads", type=int, default=4)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--timesteps", type=int, default=100)
    result.add_argument("--limit-train-batches", type=int, default=2)
    result.add_argument("--limit-val-batches", type=int, default=2)
    result.add_argument("--seed", type=int, default=20260734)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--deterministic", action="store_true", default=True)
    result.add_argument("--formal", action="store_true")
    return result


if __name__ == "__main__":
    train(parser().parse_args())
