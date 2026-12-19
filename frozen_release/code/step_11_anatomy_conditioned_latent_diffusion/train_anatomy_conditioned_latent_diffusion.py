#!/usr/bin/env python
"""Train a lesion + weak-anatomy conditioned DDPM in frozen VAE latent space."""

from __future__ import annotations

import argparse
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

STEP9_DIR = Path(__file__).resolve().parents[1] / "step_9_latent_diffusion"
sys.path.insert(0, str(STEP9_DIR))

from train_unconditional_latent_diffusion import (  # noqa: E402
    DiffusionSchedule,
    LatentUNet3D,
    apply_latent_normalization,
    normalize_latents,
    split_indices,
    torch_load_compatible,
    unique_run_dir,
    write_json,
)


class AnatomyConditionedLatentDataset(Dataset):
    def __init__(self, latents: torch.Tensor, conditions: torch.Tensor):
        if int(latents.shape[0]) != int(conditions.shape[0]):
            raise ValueError(f"Latents and conditions must have same length: {latents.shape[0]} vs {conditions.shape[0]}")
        if tuple(latents.shape[2:]) != tuple(conditions.shape[2:]):
            raise ValueError(f"Latent and condition spatial shapes differ: {latents.shape[2:]} vs {conditions.shape[2:]}")
        self.latents = latents.float()
        self.conditions = conditions.float().clamp(0.0, 1.0)

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.latents[index], self.conditions[index]


class AnatomyConditionedUNet3D(nn.Module):
    """Condition by concatenating lesion and foreground masks to the noisy latent."""

    def __init__(
        self,
        latent_channels: int,
        condition_channels: int = 2,
        model_channels: int = 64,
        time_dim: int = 256,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.condition_channels = condition_channels
        self.backbone = LatentUNet3D(latent_channels + condition_channels, model_channels, time_dim)
        self.backbone.out = nn.Conv3d(model_channels, latent_channels, kernel_size=3, padding=1)

    def forward(self, noisy_latent: torch.Tensor, timesteps: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if condition.shape[2:] != noisy_latent.shape[2:]:
            condition = F.interpolate(condition, size=noisy_latent.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([noisy_latent, condition.to(noisy_latent.dtype)], dim=1)
        return self.backbone(x, timesteps)


def sanitize_local_name(text: str) -> str:
    chars = []
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            chars.append(char)
        elif char in {",", ".", "/", "\\", " "}:
            chars.append("_")
    return "".join(chars).strip("_") or "run"


def timestamped_run_name(base_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{sanitize_local_name(base_name)}_{timestamp}"


def prepare_conditioned_run_dir(args: argparse.Namespace) -> Path:
    if args.run_name:
        base_name = args.run_name
    else:
        base_name = f"anatomy_cond_ldm_bc{args.model_channels}_bs{args.batch_size}_t{args.timesteps}"
    run_name = timestamped_run_name(base_name)
    run_dir = args.output_dir / run_name
    if run_dir.exists() and not args.overwrite:
        run_dir = unique_run_dir(args.output_dir, run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    latest = args.output_dir / "latest_run.txt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(str(run_dir).replace("\\", "/") + "\n", encoding="utf-8")
    return run_dir


def load_conditioned_payload(path: Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    payload = torch_load_compatible(path, map_location="cpu")
    latents = payload["latents"].float()
    if "anatomy_conditions" in payload:
        conditions = payload["anatomy_conditions"].float()
    else:
        conditions = torch.cat([payload["lesion_conditions"].float(), payload["foreground_conditions"].float()], dim=1)
    return latents, conditions, payload


def maybe_drop_condition(
    condition: torch.Tensor,
    condition_dropout: float,
    lesion_dropout: float,
    foreground_dropout: float,
) -> torch.Tensor:
    if condition_dropout > 0.0:
        keep = (torch.rand((condition.shape[0], 1, 1, 1, 1), device=condition.device) >= condition_dropout).float()
        condition = condition * keep
    channel_dropouts = [lesion_dropout, foreground_dropout]
    for channel, dropout in enumerate(channel_dropouts):
        if dropout <= 0.0 or channel >= condition.shape[1]:
            continue
        keep = (torch.rand((condition.shape[0], 1, 1, 1, 1), device=condition.device) >= dropout).float()
        condition[:, channel : channel + 1] = condition[:, channel : channel + 1] * keep
    return condition


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
    condition_dropout: float,
    lesion_dropout: float,
    foreground_dropout: float,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    losses = []
    for x0, condition in loader:
        x0 = x0.to(device)
        condition = condition.to(device)
        if is_train:
            condition = maybe_drop_condition(condition, condition_dropout, lesion_dropout, foreground_dropout)
        t = torch.randint(0, schedule.timesteps, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        xt = schedule.q_sample(x0, t, noise)
        with torch.set_grad_enabled(is_train):
            pred = model(xt, t, condition)
            loss = F.mse_loss(pred, noise)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else math.nan


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run_dir = prepare_conditioned_run_dir(args)

    raw_latents, raw_conditions, payload = load_conditioned_payload(args.conditioned_latent_path)
    train_indices, val_indices = split_indices(int(raw_latents.shape[0]), args.val_fraction, args.seed)
    train_raw = raw_latents[train_indices]
    val_raw = raw_latents[val_indices] if val_indices else raw_latents.new_empty((0, *raw_latents.shape[1:]))
    train_conditions = raw_conditions[train_indices]
    val_conditions = raw_conditions[val_indices] if val_indices else raw_conditions.new_empty((0, *raw_conditions.shape[1:]))

    train_latents, latent_mean, latent_std = normalize_latents(train_raw)
    val_latents = apply_latent_normalization(val_raw, latent_mean, latent_std)
    train_set = AnatomyConditionedLatentDataset(train_latents, train_conditions)
    val_set = AnatomyConditionedLatentDataset(val_latents, val_conditions)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    latent_channels = int(raw_latents.shape[1])
    condition_channels = int(raw_conditions.shape[1])
    model = AnatomyConditionedUNet3D(
        latent_channels=latent_channels,
        condition_channels=condition_channels,
        model_channels=args.model_channels,
        time_dim=args.time_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    schedule = DiffusionSchedule(args.timesteps, args.beta_start, args.beta_end, device)

    history = []
    best_val = math.inf
    config = {
        **vars(args),
        "run_dir": run_dir,
        "latent_shape": list(raw_latents.shape[1:]),
        "condition_shape": list(raw_conditions.shape[1:]),
        "condition_channel_names": payload.get("condition_channel_names", ["lesion", "foreground"]),
        "num_latents": int(raw_latents.shape[0]),
        "train_count": len(train_set),
        "val_count": len(val_set),
        "train_indices": train_indices,
        "val_indices": val_indices,
        "normalization_source": "train_split_only",
        "conditioning": "lesion_plus_foreground_concat_to_noisy_latent",
        "vae_config": payload.get("vae_config", {}),
    }
    write_json(run_dir / "run_config.json", config)
    torch.save({"mean": latent_mean, "std": latent_std, "source": "train_split_only"}, run_dir / "latent_normalization.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            schedule,
            device,
            optimizer,
            args.grad_clip,
            args.condition_dropout,
            args.lesion_dropout,
            args.foreground_dropout,
        )
        val_loss = run_epoch(model, val_loader, schedule, device, None, args.grad_clip, 0.0, 0.0, 0.0)
        row = {"epoch": epoch, "train_noise_mse": train_loss, "val_noise_mse": val_loss}
        history.append(row)
        print(f"[epoch {epoch:04d}] train_noise_mse={train_loss:.6f} val_noise_mse={val_loss:.6f}", flush=True)

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
        if is_best or epoch % args.save_every == 0 or epoch == args.epochs:
            name = "best.pt" if is_best else f"epoch_{epoch:04d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "model_config": {
                        "latent_channels": latent_channels,
                        "condition_channels": condition_channels,
                        "model_channels": args.model_channels,
                        "time_dim": args.time_dim,
                        "conditioning": "lesion_plus_foreground_concat_to_noisy_latent",
                    },
                    "latent_shape": list(raw_latents.shape[1:]),
                    "condition_shape": list(raw_conditions.shape[1:]),
                    "condition_channel_names": payload.get("condition_channel_names", ["lesion", "foreground"]),
                    "schedule_config": {
                        "timesteps": args.timesteps,
                        "beta_start": args.beta_start,
                        "beta_end": args.beta_end,
                    },
                    "latent_mean": latent_mean,
                    "latent_std": latent_std,
                    "metrics": row,
                    "vae_config": payload.get("vae_config", {}),
                },
                run_dir / "checkpoints" / name,
            )
        write_json(run_dir / "training_history.json", {"history": history})


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train lesion + foreground conditioned latent DDPM.")
    parser.add_argument(
        "--conditioned-latent-path",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("code/step_11_anatomy_conditioned_latent_diffusion/outputs"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--model-channels", type=int, default=64)
    parser.add_argument("--time-dim", type=int, default=256)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.02)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--condition-dropout", type=float, default=0.05)
    parser.add_argument("--lesion-dropout", type=float, default=0.0)
    parser.add_argument("--foreground-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
