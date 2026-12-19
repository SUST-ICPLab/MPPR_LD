#!/usr/bin/env python
"""Shared contracts and model code for Step16B 2x64^3 latent diffusion."""

from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


EXPECTED_SPLIT_COUNTS = {"train": 56, "val": 10, "test": 16}
EXPECTED_LATENT_SHAPE = (2, 64, 64, 64)
CONDITION_CHANNEL_NAMES = ["lesion", "foreground"]


def torch_load_compatible(path: Path, map_location: str | torch.device = "cpu") -> Any:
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


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def validate_metadata(
    metadata: list[dict[str, Any]],
    expected_counts: dict[str, int] | None = None,
) -> dict[str, list[int]]:
    expected_counts = expected_counts or EXPECTED_SPLIT_COUNTS
    if not metadata:
        raise RuntimeError("Metadata is empty; fixed subject splits cannot be enforced.")
    subject_ids = [str(row.get("subject_id", "")).strip() for row in metadata]
    if any(not subject_id for subject_id in subject_ids):
        raise RuntimeError("At least one metadata row has an empty subject_id.")
    if len(set(subject_ids)) != len(subject_ids):
        duplicates = sorted({value for value in subject_ids if subject_ids.count(value) > 1})
        raise RuntimeError(f"Duplicate subject IDs: {duplicates}")
    by_split = {split: [] for split in expected_counts}
    for index, row in enumerate(metadata):
        split = str(row.get("split", "")).strip().lower()
        if split not in by_split:
            raise RuntimeError(f"Invalid or missing split for subject {subject_ids[index]}: {split!r}")
        by_split[split].append(index)
    counts = {split: len(indices) for split, indices in by_split.items()}
    if counts != expected_counts:
        raise RuntimeError(f"Fixed split counts must be {expected_counts}; got {counts}.")
    return by_split


def channel_stats(latents: torch.Tensor, indices: Iterable[int]) -> tuple[torch.Tensor, torch.Tensor]:
    selected = latents[list(indices)].float()
    mean = selected.mean(dim=(0, 2, 3, 4))
    std = selected.std(dim=(0, 2, 3, 4), unbiased=False).clamp_min(1e-6)
    return mean, std


def normalization_from_payload(
    payload: dict[str, Any], latents: torch.Tensor, train_indices: list[int], tolerance: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor]:
    normalization = payload.get("normalization") or {}
    if normalization.get("fit_split") != "train":
        raise RuntimeError("Latent normalization must declare fit_split='train'.")
    mean = torch.as_tensor(normalization.get("channel_mean"), dtype=torch.float32).flatten()
    std = torch.as_tensor(normalization.get("channel_std"), dtype=torch.float32).flatten()
    if mean.numel() != latents.shape[1] or std.numel() != latents.shape[1]:
        raise RuntimeError(f"Normalization channel count does not match latent channels: {mean.shape}, {std.shape}.")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise RuntimeError("Normalization contains non-finite mean/std or non-positive std.")
    actual_mean, actual_std = channel_stats(latents, train_indices)
    if not torch.allclose(mean, actual_mean, atol=tolerance, rtol=tolerance):
        raise RuntimeError(f"Stored train mean differs from recomputed mean: stored={mean}, actual={actual_mean}")
    if not torch.allclose(std, actual_std, atol=tolerance, rtol=tolerance):
        raise RuntimeError(f"Stored train std differs from recomputed std: stored={std}, actual={actual_std}")
    return mean.view(1, -1, 1, 1, 1), std.view(1, -1, 1, 1, 1)


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    scale = math.log(10000.0) / max(half - 1, 1)
    frequencies = torch.exp(torch.arange(half, device=timesteps.device, dtype=torch.float32) * -scale)
    angles = timesteps.float()[:, None] * frequencies[None]
    embedding = torch.cat([angles.sin(), angles.cos()], dim=1)
    if embedding.shape[1] < dim:
        embedding = F.pad(embedding, (0, dim - embedding.shape[1]))
    return embedding


def group_count(channels: int) -> int:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups


class FiLMResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(group_count(in_channels), in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(group_count(out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, value: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(value)))
        scale, shift = self.time(F.silu(time_embedding)).chunk(2, dim=1)
        hidden = self.norm2(hidden) * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        hidden = self.conv2(self.dropout(F.silu(hidden)))
        return self.skip(value) + hidden


class ConditionalUNet3D64(nn.Module):
    """Memory-conscious full-volume 3D U-Net for 2x64^3 latent diffusion."""

    def __init__(
        self,
        latent_channels: int = 2,
        condition_channels: int = 2,
        base_channels: int = 24,
        time_dim: int = 192,
        dropout: float = 0.0,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        if latent_channels != 2:
            raise ValueError(f"Step16B expects 2 latent channels; got {latent_channels}.")
        self.latent_channels = latent_channels
        self.condition_channels = condition_channels
        self.base_channels = base_channels
        self.time_dim = time_dim
        self.dropout = dropout
        self.use_checkpoint = use_checkpoint
        b = base_channels
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim * 2), nn.SiLU(), nn.Linear(time_dim * 2, time_dim))
        self.stem = nn.Conv3d(latent_channels + condition_channels, b, 3, padding=1)
        self.cond1 = nn.Conv3d(condition_channels, b * 2, 3, padding=1)
        self.cond2 = nn.Conv3d(condition_channels, b * 4, 3, padding=1)
        self.cond3 = nn.Conv3d(condition_channels, b * 4, 3, padding=1)
        self.enc0 = FiLMResBlock3D(b, b, time_dim, dropout)
        self.down0 = nn.Conv3d(b, b * 2, 4, stride=2, padding=1)
        self.enc1 = FiLMResBlock3D(b * 2, b * 2, time_dim, dropout)
        self.down1 = nn.Conv3d(b * 2, b * 4, 4, stride=2, padding=1)
        self.enc2 = FiLMResBlock3D(b * 4, b * 4, time_dim, dropout)
        self.down2 = nn.Conv3d(b * 4, b * 4, 4, stride=2, padding=1)
        self.mid1 = FiLMResBlock3D(b * 4, b * 4, time_dim, dropout)
        self.mid2 = FiLMResBlock3D(b * 4, b * 4, time_dim, dropout)
        self.up2 = nn.Conv3d(b * 4, b * 4, 3, padding=1)
        self.dec2 = FiLMResBlock3D(b * 8, b * 4, time_dim, dropout)
        self.up1 = nn.Conv3d(b * 4, b * 2, 3, padding=1)
        self.dec1 = FiLMResBlock3D(b * 4, b * 2, time_dim, dropout)
        self.up0 = nn.Conv3d(b * 2, b, 3, padding=1)
        self.dec0 = FiLMResBlock3D(b * 2, b, time_dim, dropout)
        self.out_norm = nn.GroupNorm(group_count(b), b)
        self.out = nn.Conv3d(b, latent_channels, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _block(self, block: FiLMResBlock3D, value: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(block, value, time_embedding, use_reentrant=False)
        return block(value, time_embedding)

    @staticmethod
    def _resize(value: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
        return F.interpolate(value, size=size, mode="trilinear", align_corners=False)

    def forward(self, noisy_latent: torch.Tensor, timesteps: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if tuple(noisy_latent.shape[1:]) != EXPECTED_LATENT_SHAPE:
            raise RuntimeError(f"Expected latent BCHWD with sample shape {EXPECTED_LATENT_SHAPE}; got {tuple(noisy_latent.shape[1:])}")
        if condition.shape[1] != self.condition_channels:
            raise RuntimeError(f"Expected {self.condition_channels} condition channels; got {condition.shape[1]}")
        if condition.shape[2:] != noisy_latent.shape[2:]:
            raise RuntimeError(f"Condition and latent spatial shapes differ: {condition.shape[2:]} vs {noisy_latent.shape[2:]}")
        time_embedding = self.time_mlp(sinusoidal_embedding(timesteps, self.time_dim).to(noisy_latent.dtype))
        h0 = self._block(self.enc0, self.stem(torch.cat([noisy_latent, condition], dim=1)), time_embedding)
        c1 = self.cond1(self._resize(condition, tuple(size // 2 for size in condition.shape[2:])))
        h1 = self._block(self.enc1, self.down0(h0) + c1, time_embedding)
        c2 = self.cond2(self._resize(condition, tuple(size // 4 for size in condition.shape[2:])))
        h2 = self._block(self.enc2, self.down1(h1) + c2, time_embedding)
        c3 = self.cond3(self._resize(condition, tuple(size // 8 for size in condition.shape[2:])))
        hidden = self.down2(h2) + c3
        hidden = self._block(self.mid1, hidden, time_embedding)
        hidden = self._block(self.mid2, hidden, time_embedding)
        hidden = self.up2(self._resize(hidden, h2.shape[2:]))
        hidden = self._block(self.dec2, torch.cat([hidden, h2], dim=1), time_embedding)
        hidden = self.up1(self._resize(hidden, h1.shape[2:]))
        hidden = self._block(self.dec1, torch.cat([hidden, h1], dim=1), time_embedding)
        hidden = self.up0(self._resize(hidden, h0.shape[2:]))
        hidden = self._block(self.dec0, torch.cat([hidden, h0], dim=1), time_embedding)
        return self.out(F.silu(self.out_norm(hidden)))


class DiffusionSchedule:
    def __init__(self, timesteps: int, beta_start: float, beta_end: float, device: torch.device):
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).sqrt()

    def q_sample(self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_alpha_bar[timesteps].view(-1, 1, 1, 1, 1)
        b = self.sqrt_one_minus_alpha_bar[timesteps].view(-1, 1, 1, 1, 1)
        return a * clean + b * noise


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    ema_parameters = dict(ema_model.named_parameters())
    model_parameters = dict(model.named_parameters())
    for name, ema_parameter in ema_parameters.items():
        ema_parameter.lerp_(model_parameters[name].detach(), 1.0 - decay)
    for ema_buffer, model_buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(model_buffer)

