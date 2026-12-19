#!/usr/bin/env python3
"""Formal Step19C High64 residual training with leakage-free OOF mixing."""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from high64_common import (
    HIGH64_STAGE,
    High64ResidualUNet,
    high_scale,
    low32_normalization,
    model_config,
    project_q2,
    project_unit_noise_q2,
)
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import atomic_torch_save, set_global_seed, sha256_file, torch_load_compatible, write_json  # noqa: E402
from stage1_common import CosineVSchedule  # noqa: E402


class High64TrainDataset(Dataset):
    def __init__(self, payload: Dict[str, Any], oof: torch.Tensor, indices: List[int]):
        self.payload = payload
        self.oof_by_index = {source: value for source, value in zip(indices, oof)}
        self.indices = list(indices)
        self.generated_mask = torch.zeros(len(indices), dtype=torch.bool)

    def set_epoch(self, seed: int, epoch: int) -> None:
        generator = torch.Generator().manual_seed(seed + epoch * 1009)
        order = torch.randperm(len(self.indices), generator=generator)
        self.generated_mask.zero_()
        self.generated_mask[order[: len(self.indices) // 2]] = True

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        source = self.indices[item]
        return (
            self.payload["high_residual64_targets"][source],
            self.payload["low32_targets"][source],
            self.oof_by_index[source],
            self.payload["conditions_64"][source],
            self.generated_mask[item],
        )


class ValidationDataset(Dataset):
    def __init__(self, payload: Dict[str, Any], indices: List[int]):
        self.payload, self.indices = payload, list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        source = self.indices[item]
        return (
            self.payload["high_residual64_targets"][source],
            self.payload["low32_targets"][source],
            self.payload["conditions_64"][source],
        )


def verify_inputs(args: argparse.Namespace):
    build = load_json(args.build_summary)
    audit = load_json(args.dataset_audit)
    gate = load_json(args.mid32_oof_gate)
    dataset_hash = sha256_file(args.dataset)
    if build.get("output_sha256") != dataset_hash:
        raise RuntimeError("High64 dataset differs from the build receipt.")
    if audit.get("status") != "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" or audit.get("flags") != []:
        raise RuntimeError("High64 dataset audit is not PASS.")
    if audit.get("dataset_sha256") != dataset_hash or audit.get("test_used") is not False:
        raise RuntimeError("High64 dataset audit is stale or used test data.")
    if gate.get("gate") != "step19c_mid32_crossfit_oof_visual" or gate.get("status") != "PASS":
        raise RuntimeError("Mid32 OOF visual gate is not PASS.")
    if gate.get("high64_formal_training_authorized") is not True or gate.get("official_validation_used") is not False or gate.get("test_used") is not False:
        raise RuntimeError("Mid32 OOF gate does not authorize formal High64 training.")
    if not args.mid32_oof.exists() or gate.get("oof_payload_sha256") != sha256_file(args.mid32_oof):
        raise RuntimeError("Mid32 OOF payload differs from the gated payload.")
    payload = torch_load_compatible(args.dataset, "cpu")
    oof = torch_load_compatible(args.mid32_oof, "cpu")
    if (payload.get("test_isolation") or {}).get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("High64 dataset lacks physical test isolation.")
    train_indices = [int(x) for x in payload["split_indices"]["train"]]
    val_indices = [int(x) for x in payload["split_indices"]["val"]]
    generated = oof.get("generated_low32")
    metadata = oof.get("metadata") or []
    if tuple(generated.shape) != (len(train_indices), 2, 32, 32, 32) or len(metadata) != len(train_indices):
        raise RuntimeError("OOF generated-low32 shape/count is invalid.")
    source_indices = [int(row.get("source_index", -1)) for row in metadata]
    if source_indices != train_indices or any(row.get("split") != "train" for row in metadata):
        raise RuntimeError("OOF metadata is not aligned to the frozen train split.")
    if not torch.isfinite(generated).all() or oof.get("official_validation_used") is not False or oof.get("test_used") is not False:
        raise RuntimeError("OOF generated-low32 contains invalid values or unauthorized split use.")
    return payload, generated.float().contiguous(), train_indices, val_indices, dataset_hash, sha256_file(args.mid32_oof), sha256_file(args.mid32_oof_gate)


def weighted_loss(prediction: torch.Tensor, target: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    weight = 1.0 + 2.0 * condition[:, 0:1] + 2.0 * condition[:, 1:2] + 0.5 * condition[:, 2:3]
    weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return ((prediction - target).square() * weight).mean()


def train_epoch(model, ema, loader, schedule, optimizer, scale, mean, std, device, accumulation, grad_clip):
    model.train(True)
    losses: List[float] = []
    optimizer.zero_grad(set_to_none=True)
    for batch_index, (raw, true_low, generated_low, condition, generated_mask) in enumerate(loader):
        raw, true_low, generated_low, condition = [x.to(device).float() for x in (raw, true_low, generated_low, condition)]
        generated_mask = generated_mask.to(device).bool().view(-1, 1, 1, 1, 1)
        low = torch.where(generated_mask, generated_low, true_low)
        clean = project_q2(raw / scale)
        low = (low - mean) / std
        timesteps = torch.randint(0, schedule.timesteps, (len(clean),), device=device)
        noise = project_unit_noise_q2(torch.randn_like(clean))
        noisy = project_q2(schedule.q_sample(clean, timesteps, noise))
        target = project_q2(schedule.v_target(clean, timesteps, noise))
        prediction = project_q2(model(noisy, timesteps, low, condition))
        loss = weighted_loss(prediction, target, condition)
        (loss / accumulation).backward()
        if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for ema_param, param in zip(ema.parameters(), model.parameters()):
                    ema_param.lerp_(param, 1.0 - 0.999)
                for ema_buffer, model_buffer in zip(ema.buffers(), model.buffers()):
                    ema_buffer.copy_(model_buffer)
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)), int(sum(int(x) for x in loader.dataset.generated_mask))


@torch.inference_mode()
def validate(ema, loader, schedule, scale, mean, std, device, seed):
    ema.eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values: List[float] = []
    for raw, low, condition in loader:
        raw, low, condition = [x.to(device).float() for x in (raw, low, condition)]
        clean = project_q2(raw / scale)
        low = (low - mean) / std
        timesteps = torch.randint(0, schedule.timesteps, (len(clean),), generator=generator, device=device)
        noise = project_unit_noise_q2(torch.randn(clean.shape, generator=generator, device=device))
        noisy = project_q2(schedule.q_sample(clean, timesteps, noise))
        target = project_q2(schedule.v_target(clean, timesteps, noise))
        values.append(float(weighted_loss(project_q2(ema(noisy, timesteps, low, condition)), target, condition).cpu()))
    return float(np.mean(values)) if values else math.nan


def train(args: argparse.Namespace) -> None:
    set_global_seed(args.seed, True)
    payload, oof, train_indices, val_indices, dataset_hash, oof_hash, gate_hash = verify_inputs(args)
    device = torch.device(args.device)
    train_data = High64TrainDataset(payload, oof, train_indices)
    val_data = ValidationDataset(payload, val_indices)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.validation_batch_size, shuffle=False, num_workers=0)
    model = High64ResidualUNet(args.base_channels, args.time_dim, args.dropout, args.attention_heads).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * max(1, math.ceil(len(train_loader) / args.gradient_accumulation_steps)))
    diffusion = CosineVSchedule(args.timesteps, device, args.cosine_offset)
    scale = high_scale(payload, device)
    mean, std = low32_normalization(payload, device)
    out = args.output_dir / args.run_name
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    best = math.inf
    stale = 0
    for epoch in range(1, args.epochs + 1):
        train_data.set_epoch(args.seed, epoch)
        train_loss, generated_count = train_epoch(model, ema, train_loader, diffusion, optimizer, scale, mean, std, device, args.gradient_accumulation_steps, args.grad_clip)
        scheduler.step()
        val_loss = validate(ema, val_loader, diffusion, scale, mean, std, device, args.validation_noise_seed + epoch)
        history.append({"epoch": epoch, "train_weighted_projected_v_mse": train_loss, "val_weighted_projected_v_mse": val_loss, "generated_low32_count": generated_count, "true_low32_count": len(train_indices) - generated_count})
        print("[epoch %d] train=%.6f val=%.6f generated=%d true=%d" % (epoch, train_loss, val_loss, generated_count, len(train_indices) - generated_count), flush=True)
        state = {"stage": HIGH64_STAGE, "status": "FORMAL_CHECKPOINT", "epoch": epoch, "model_state": model.state_dict(), "ema_model_state": ema.state_dict(), "model_config": model_config(model), "dataset_sha256": dataset_hash, "mid32_oof_sha256": oof_hash, "mid32_oof_gate_sha256": gate_hash, "test_used": False}
        if val_loss < best - args.min_delta:
            best, stale = val_loss, 0
            atomic_torch_save(state, out / "checkpoints/best.pt")
        else:
            stale += 1
        if epoch % args.save_every == 0 or epoch == args.epochs:
            atomic_torch_save(state, out / ("checkpoints/epoch_%04d.pt" % epoch))
        if stale >= args.patience_evaluations:
            print("[early-stop] patience=%d" % args.patience_evaluations, flush=True)
            break
    atomic_torch_save(state, out / "checkpoints/final.pt")
    write_json(out / "training_history.json", history)
    write_json(out / "run_contract.json", {"stage": HIGH64_STAGE, "formal": True, "run_name": args.run_name, "seed": args.seed, "epochs_requested": args.epochs, "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps, "dataset": repo_path(args.dataset), "dataset_sha256": dataset_hash, "dataset_audit": repo_path(args.dataset_audit), "dataset_audit_sha256": sha256_file(args.dataset_audit), "mid32_oof": repo_path(args.mid32_oof), "mid32_oof_sha256": oof_hash, "mid32_oof_gate": repo_path(args.mid32_oof_gate), "mid32_oof_gate_sha256": gate_hash, "training_condition": "50_percent_true_low32_plus_50_percent_generated_low32_oof", "generated_low32_fraction_per_epoch": 0.5, "validation_condition": "true_low32_only", "official_validation_used": False, "test_used": False, "model_config": model_config(model)})
    write_json(out / "training_summary.json", {"status": "HIGH64_FORMAL_TRAINING_COMPLETE_REQUIRES_VALIDATION_AUDIT", "best_val_weighted_projected_v_mse": best, "epochs_completed": len(history), "dataset_sha256": dataset_hash, "mid32_oof_sha256": oof_hash, "mid32_oof_gate_sha256": gate_hash, "generated_low32_fraction_per_epoch": 0.5, "official_validation_used": False, "test_used": False})
    print("[done] High64 formal training -> %s" % out, flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    p.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    p.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    p.add_argument("--mid32-oof", type=Path, default=STEP_ROOT / "oof/step19c_mid32_crossfit_v1/mid32_train_oof_low32.pt")
    p.add_argument("--mid32-oof-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_crossfit_oof_gate/MID32_OOF_VISUAL_GATE.json")
    p.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs")
    p.add_argument("--run-name", required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--validation-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--base-channels", type=int, default=40)
    p.add_argument("--time-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--attention-heads", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--cosine-offset", type=float, default=0.008)
    p.add_argument("--validation-noise-seed", type=int, default=20260910)
    p.add_argument("--patience-evaluations", type=int, default=20)
    p.add_argument("--min-delta", type=float, default=1e-5)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
