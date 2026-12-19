#!/usr/bin/env python
"""Train a lesion-aware lesion+foreground conditioned DDPM in frozen VAE latent space."""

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
    ResBlock3D,
    apply_latent_normalization,
    normalize_latents,
    sinusoidal_embedding,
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


class LesionAwareConditionedUNet3D(nn.Module):
    """A Step 12 U-Net that injects condition features at multiple spatial scales.

    Step 11 only concatenated lesion/foreground maps at the input. This model keeps
    the noisy latent stream separate and adds a zero-bias condition encoder at full,
    half, and quarter latent resolutions, making it harder for small lesion signals
    to disappear behind the broad foreground mask.
    """

    def __init__(
        self,
        latent_channels: int,
        condition_channels: int = 2,
        model_channels: int = 64,
        time_dim: int = 256,
        lesion_condition_scale: float = 2.0,
        foreground_condition_scale: float = 0.5,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.condition_channels = condition_channels
        self.time_dim = time_dim
        self.lesion_condition_scale = lesion_condition_scale
        self.foreground_condition_scale = foreground_condition_scale

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.cond_full = nn.Sequential(
            nn.Conv3d(condition_channels, model_channels, kernel_size=3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv3d(model_channels, model_channels, kernel_size=3, padding=1, bias=False),
        )
        self.cond_down1 = nn.Sequential(
            nn.Conv3d(model_channels, model_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv3d(model_channels * 2, model_channels * 2, kernel_size=3, padding=1, bias=False),
        )
        self.cond_down2 = nn.Sequential(
            nn.Conv3d(model_channels * 2, model_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv3d(model_channels * 4, model_channels * 4, kernel_size=3, padding=1, bias=False),
        )

        self.input = nn.Conv3d(latent_channels, model_channels, kernel_size=3, padding=1)
        self.rb1 = ResBlock3D(model_channels, model_channels, time_dim)
        self.down1 = nn.Conv3d(model_channels, model_channels * 2, kernel_size=4, stride=2, padding=1)
        self.rb2 = ResBlock3D(model_channels * 2, model_channels * 2, time_dim)
        self.down2 = nn.Conv3d(model_channels * 2, model_channels * 4, kernel_size=4, stride=2, padding=1)
        self.mid1 = ResBlock3D(model_channels * 4, model_channels * 4, time_dim)
        self.mid2 = ResBlock3D(model_channels * 4, model_channels * 4, time_dim)
        self.up2 = nn.ConvTranspose3d(model_channels * 4, model_channels * 2, kernel_size=4, stride=2, padding=1)
        self.rb_up2 = ResBlock3D(model_channels * 4, model_channels * 2, time_dim)
        self.up1 = nn.ConvTranspose3d(model_channels * 2, model_channels, kernel_size=4, stride=2, padding=1)
        self.rb_up1 = ResBlock3D(model_channels * 2, model_channels, time_dim)
        self.out_norm = nn.GroupNorm(min(8, model_channels), model_channels)
        self.out = nn.Conv3d(model_channels, latent_channels, kernel_size=3, padding=1)

    def scale_condition(self, condition: torch.Tensor) -> torch.Tensor:
        condition = condition.clone()
        if condition.shape[1] >= 1:
            condition[:, 0:1] = condition[:, 0:1] * self.lesion_condition_scale
        if condition.shape[1] >= 2:
            condition[:, 1:2] = condition[:, 1:2] * self.foreground_condition_scale
        return condition

    def forward(self, noisy_latent: torch.Tensor, timesteps: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if condition.shape[2:] != noisy_latent.shape[2:]:
            condition = F.interpolate(condition, size=noisy_latent.shape[2:], mode="trilinear", align_corners=False)
        condition = self.scale_condition(condition.to(noisy_latent.dtype))
        c1 = self.cond_full(condition)
        c2 = self.cond_down1(c1)
        c3 = self.cond_down2(c2)

        time_emb = self.time_mlp(sinusoidal_embedding(timesteps, self.time_dim))
        h0 = self.input(noisy_latent) + c1
        h1 = self.rb1(h0, time_emb)
        h2 = self.rb2(self.down1(h1) + c2, time_emb)
        h3 = self.mid2(self.mid1(self.down2(h2) + c3, time_emb), time_emb)
        u2 = self.up2(h3)
        u2 = self.rb_up2(torch.cat([u2, h2], dim=1), time_emb)
        u1 = self.up1(u2)
        u1 = self.rb_up1(torch.cat([u1, h1], dim=1), time_emb)
        return self.out(F.silu(self.out_norm(u1)))


def sanitize_local_name(text: str) -> str:
    chars = []
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            chars.append(char)
        elif char in {",", ".", "/", "\\", " "}:
            chars.append("_")
    return "".join(chars).strip("_") or "run"


def timestamped_run_name(base_name: str) -> str:
    return f"{sanitize_local_name(base_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def prepare_run_dir(args: argparse.Namespace) -> Path:
    base_name = args.run_name or f"lesion_aware_ldm_bc{args.model_channels}_bs{args.batch_size}_t{args.timesteps}"
    run_name = timestamped_run_name(base_name)
    run_dir = args.output_dir / run_name
    if run_dir.exists() and not args.overwrite:
        run_dir = unique_run_dir(args.output_dir, run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "latest_run.txt").write_text(str(run_dir).replace("\\", "/") + "\n", encoding="utf-8")
    return run_dir


def load_payload(path: Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    payload = torch_load_compatible(path, map_location="cpu")
    latents = payload["latents"].float()
    if "anatomy_conditions" in payload:
        conditions = payload["anatomy_conditions"].float()
    else:
        conditions = torch.cat([payload["lesion_conditions"].float(), payload["foreground_conditions"].float()], dim=1)
    return latents, conditions, payload


def maybe_drop_condition(condition: torch.Tensor, condition_dropout: float, foreground_dropout: float) -> torch.Tensor:
    if condition_dropout > 0.0:
        keep = (torch.rand((condition.shape[0], 1, 1, 1, 1), device=condition.device) >= condition_dropout).float()
        condition = condition * keep
    if foreground_dropout > 0.0 and condition.shape[1] >= 2:
        keep_fg = (torch.rand((condition.shape[0], 1, 1, 1, 1), device=condition.device) >= foreground_dropout).float()
        condition[:, 1:2] = condition[:, 1:2] * keep_fg
    return condition


def lesion_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    condition: torch.Tensor,
    lesion_loss_weight: float,
    foreground_loss_weight: float,
) -> torch.Tensor:
    weight = torch.ones((condition.shape[0], 1, *condition.shape[2:]), device=condition.device, dtype=pred.dtype)
    if condition.shape[1] >= 1 and lesion_loss_weight != 0.0:
        weight = weight + lesion_loss_weight * condition[:, 0:1].to(pred.dtype)
    if condition.shape[1] >= 2 and foreground_loss_weight != 0.0:
        weight = weight + foreground_loss_weight * condition[:, 1:2].to(pred.dtype)
    weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return ((pred - target) ** 2 * weight).mean()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
    condition_dropout: float,
    foreground_dropout: float,
    lesion_loss_weight: float,
    foreground_loss_weight: float,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    losses = []
    for x0, condition in loader:
        x0 = x0.to(device)
        condition = condition.to(device)
        loss_condition = condition
        model_condition = condition
        if is_train:
            model_condition = maybe_drop_condition(condition.clone(), condition_dropout, foreground_dropout)
        t = torch.randint(0, schedule.timesteps, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        xt = schedule.q_sample(x0, t, noise)
        with torch.set_grad_enabled(is_train):
            pred = model(xt, t, model_condition)
            loss = lesion_weighted_mse(pred, noise, loss_condition, lesion_loss_weight, foreground_loss_weight)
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
    run_dir = prepare_run_dir(args)

    raw_latents, raw_conditions, payload = load_payload(args.conditioned_latent_path)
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
    model = LesionAwareConditionedUNet3D(
        latent_channels=latent_channels,
        condition_channels=condition_channels,
        model_channels=args.model_channels,
        time_dim=args.time_dim,
        lesion_condition_scale=args.lesion_condition_scale,
        foreground_condition_scale=args.foreground_condition_scale,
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
        "conditioning": "multi_scale_condition_encoder_plus_lesion_weighted_loss",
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
            args.foreground_dropout,
            args.lesion_loss_weight,
            args.foreground_loss_weight,
        )
        val_loss = run_epoch(
            model,
            val_loader,
            schedule,
            device,
            None,
            args.grad_clip,
            0.0,
            0.0,
            args.lesion_loss_weight,
            args.foreground_loss_weight,
        )
        row = {"epoch": epoch, "train_weighted_noise_mse": train_loss, "val_weighted_noise_mse": val_loss}
        history.append(row)
        print(f"[epoch {epoch:04d}] train_weighted_noise_mse={train_loss:.6f} val_weighted_noise_mse={val_loss:.6f}", flush=True)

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
                        "lesion_condition_scale": args.lesion_condition_scale,
                        "foreground_condition_scale": args.foreground_condition_scale,
                        "conditioning": "multi_scale_condition_encoder_plus_lesion_weighted_loss",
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
    parser = argparse.ArgumentParser(description="Train Step 12 lesion-aware conditioned latent DDPM.")
    parser.add_argument(
        "--conditioned-latent-path",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("code/step_12_lesion_aware_latent_diffusion/outputs"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--save-every", type=int, default=25)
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
    parser.add_argument("--foreground-dropout", type=float, default=0.10)
    parser.add_argument("--lesion-condition-scale", type=float, default=2.0)
    parser.add_argument("--foreground-condition-scale", type=float, default=0.5)
    parser.add_argument("--lesion-loss-weight", type=float, default=3.0)
    parser.add_argument("--foreground-loss-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
