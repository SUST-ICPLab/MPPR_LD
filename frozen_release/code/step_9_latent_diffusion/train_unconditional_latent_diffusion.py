#!/usr/bin/env python
"""Train an unconditional DDPM baseline in frozen VAE latent space."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def torch_load_compatible(path: Path, map_location: torch.device | str) -> Any:
    import pathlib

    original_posix_path = pathlib.PosixPath
    original_windows_path = pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)
    finally:
        pathlib.PosixPath = original_posix_path
        pathlib.WindowsPath = original_windows_path


def sanitize_run_name(text: str) -> str:
    chars = []
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            chars.append(char)
        elif char in {",", ".", "/", "\\", " "}:
            chars.append("_")
    return "".join(chars).strip("_") or "run"


def unique_run_dir(base_dir: Path, run_name: str) -> Path:
    run_dir = base_dir / run_name
    if not run_dir.exists():
        return run_dir
    for suffix in range(2, 1000):
        candidate = base_dir / f"{run_name}_{suffix:02d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not create a unique run directory under {base_dir} for {run_name}.")


def timestamped_run_name(base_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{sanitize_run_name(base_name)}_{timestamp}"


def prepare_run_dir(args: argparse.Namespace) -> Path:
    if args.run_name:
        base_name = args.run_name
    else:
        base_name = f"uncond_ldm_bc{args.model_channels}_bs{args.batch_size}_t{args.timesteps}"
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


class LatentDataset(Dataset):
    def __init__(self, latents: torch.Tensor):
        self.latents = latents.float()

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.latents[index]


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, device=timesteps.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_channels), in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(min(8, out_channels), out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(time_emb))[:, :, None, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class LatentUNet3D(nn.Module):
    def __init__(self, latent_channels: int, model_channels: int = 64, time_dim: int = 256):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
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

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t = self.time_mlp(sinusoidal_embedding(timesteps, self.time_dim))
        h0 = self.input(x)
        h1 = self.rb1(h0, t)
        h2 = self.rb2(self.down1(h1), t)
        h3 = self.mid2(self.mid1(self.down2(h2), t), t)
        u2 = self.up2(h3)
        u2 = self.rb_up2(torch.cat([u2, h2], dim=1), t)
        u1 = self.up1(u2)
        u1 = self.rb_up1(torch.cat([u1, h1], dim=1), t)
        return self.out(F.silu(self.out_norm(u1)))


class DiffusionSchedule:
    def __init__(self, timesteps: int, beta_start: float, beta_end: float, device: torch.device):
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]], dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.alpha_bar_prev = alpha_bar_prev
        self.posterior_variance = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_alpha_bar[t].view(-1, 1, 1, 1, 1)
        b = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1, 1)
        return a * x0 + b * noise


def load_latents(path: Path) -> tuple[torch.Tensor, dict[str, Any]]:
    payload = torch_load_compatible(path, map_location="cpu")
    latents = payload["latents"].float()
    return latents, payload


def normalize_latents(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = latents.mean(dim=(0, 2, 3, 4), keepdim=True)
    std = latents.std(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return (latents - mean) / std, mean, std


def apply_latent_normalization(latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (latents - mean) / std


def split_indices(num_items: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if num_items < 1:
        raise RuntimeError("Latent dataset is empty.")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("--val-fraction must be >= 0 and < 1.")
    val_count = max(1, int(round(num_items * val_fraction))) if num_items > 1 and val_fraction > 0 else 0
    train_count = num_items - val_count
    if train_count < 1:
        raise RuntimeError(f"Need at least one training latent after split, got train={train_count}, val={val_count}.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(num_items, generator=generator).tolist()
    return indices[:train_count], indices[train_count:]


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    losses = []
    for x0 in loader:
        x0 = x0.to(device)
        t = torch.randint(0, schedule.timesteps, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        xt = schedule.q_sample(x0, t, noise)
        with torch.set_grad_enabled(is_train):
            pred = model(xt, t)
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
    run_dir = prepare_run_dir(args)
    raw_latents, latent_payload = load_latents(args.latent_path)
    train_indices, val_indices = split_indices(int(raw_latents.shape[0]), args.val_fraction, args.seed)
    train_raw = raw_latents[train_indices]
    val_raw = raw_latents[val_indices] if val_indices else raw_latents.new_empty((0, *raw_latents.shape[1:]))
    train_latents, latent_mean, latent_std = normalize_latents(train_raw)
    val_latents = apply_latent_normalization(val_raw, latent_mean, latent_std)
    train_set = LatentDataset(train_latents)
    val_set = LatentDataset(val_latents)
    train_count = len(train_set)
    val_count = len(val_set)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    latent_channels = int(raw_latents.shape[1])
    model = LatentUNet3D(latent_channels, args.model_channels, args.time_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    schedule = DiffusionSchedule(args.timesteps, args.beta_start, args.beta_end, device)
    history = []
    best_val = math.inf
    write_json(
        run_dir / "run_config.json",
        {
            **vars(args),
            "run_dir": run_dir,
            "latent_shape": list(raw_latents.shape[1:]),
            "num_latents": int(raw_latents.shape[0]),
            "train_count": train_count,
            "val_count": val_count,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "normalization_source": "train_split_only",
            "vae_config": latent_payload.get("vae_config", {}),
        },
    )
    torch.save({"mean": latent_mean, "std": latent_std, "source": "train_split_only"}, run_dir / "latent_normalization.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, schedule, device, optimizer, args.grad_clip)
        val_loss = run_epoch(model, val_loader, schedule, device, None, args.grad_clip)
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
                        "model_channels": args.model_channels,
                        "time_dim": args.time_dim,
                    },
                    "latent_shape": list(raw_latents.shape[1:]),
                    "schedule_config": {
                        "timesteps": args.timesteps,
                        "beta_start": args.beta_start,
                        "beta_end": args.beta_end,
                    },
                    "latent_mean": latent_mean,
                    "latent_std": latent_std,
                    "metrics": row,
                    "vae_config": latent_payload.get("vae_config", {}),
                },
                run_dir / "checkpoints" / name,
            )
        write_json(run_dir / "training_history.json", {"history": history})


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train unconditional latent DDPM baseline.")
    parser.add_argument("--latent-path", type=Path, default=Path("code/step_9_latent_diffusion/latent_dataset/latents.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("code/step_9_latent_diffusion/outputs"))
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
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
