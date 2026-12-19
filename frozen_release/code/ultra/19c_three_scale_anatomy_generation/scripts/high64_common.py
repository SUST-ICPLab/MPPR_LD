#!/usr/bin/env python3
"""Model and Q2 diffusion contracts for the Step19C 32-to-64 high stage."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from mid32_common import project_q2, project_unit_noise_q2
from three_scale_common import STEP19B_SCRIPTS

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import downsample_blocks, upsample_blocks  # noqa: E402
from stage1_common import BottleneckAttention3D, CosineVSchedule, FiLMBlock3D, sinusoidal_embedding  # noqa: E402


HIGH64_STAGE = "step19c_high64_q2_residual_v1"
HIGH64_TARGET_SHAPE = (2, 64, 64, 64)
HIGH64_LOW_SHAPE = (2, 32, 32, 32)
HIGH64_CONDITION_SHAPE = (3, 64, 64, 64)
Q2_NOISE_CORRECTION = math.sqrt(8.0 / 7.0)


def high_scale(payload: Dict[str, Any], device: torch.device | str = "cpu") -> torch.Tensor:
    values = payload.get("normalization", {}).get("high_residual64", {})
    if values.get("fit_split") != "train" or values.get("centering") is not False:
        raise RuntimeError("High64 residual normalization must be train-only and scale-only.")
    scale = torch.as_tensor(values.get("channel_rms_scale"), dtype=torch.float32, device=device).flatten()
    if scale.shape != (2,) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise RuntimeError("High64 residual scale is invalid.")
    return scale.view(1, 2, 1, 1, 1)


def low32_normalization(payload: Dict[str, Any], device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    values = payload.get("normalization", {}).get("low32", {})
    if values.get("fit_split") != "train":
        raise RuntimeError("Low32 normalization must be train-only.")
    mean = torch.as_tensor(values.get("channel_mean"), dtype=torch.float32, device=device).view(1, 2, 1, 1, 1)
    std = torch.as_tensor(values.get("channel_std"), dtype=torch.float32, device=device).view(1, 2, 1, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise RuntimeError("Low32 normalization is invalid.")
    return mean, std


class High64ResidualUNet(nn.Module):
    def __init__(self, base_channels: int = 16, time_dim: int = 128, dropout: float = 0.10, attention_heads: int = 4):
        super().__init__()
        if base_channels < 8 or base_channels % 4:
            raise ValueError("base_channels must be >=8 and divisible by 4.")
        self.base_channels, self.time_dim, self.dropout, self.attention_heads = base_channels, time_dim, dropout, attention_heads
        b = base_channels
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim * 2), nn.SiLU(), nn.Linear(time_dim * 2, time_dim))
        self.stem = nn.Conv3d(7, b, 3, padding=1)
        self.enc0a = FiLMBlock3D(b, b, time_dim, dropout); self.enc0b = FiLMBlock3D(b, b, time_dim, dropout)
        self.down0 = nn.Conv3d(b, b * 2, 4, stride=2, padding=1); self.cond32 = nn.Conv3d(5, b * 2, 3, padding=1)
        self.enc1a = FiLMBlock3D(b * 2, b * 2, time_dim, dropout); self.enc1b = FiLMBlock3D(b * 2, b * 2, time_dim, dropout)
        self.down1 = nn.Conv3d(b * 2, b * 3, 4, stride=2, padding=1); self.cond16 = nn.Conv3d(5, b * 3, 3, padding=1)
        self.enc2a = FiLMBlock3D(b * 3, b * 3, time_dim, dropout); self.enc2b = FiLMBlock3D(b * 3, b * 3, time_dim, dropout)
        self.down2 = nn.Conv3d(b * 3, b * 4, 4, stride=2, padding=1); self.cond8 = nn.Conv3d(5, b * 4, 3, padding=1)
        self.mid1 = FiLMBlock3D(b * 4, b * 4, time_dim, dropout); self.attention = BottleneckAttention3D(b * 4, attention_heads); self.mid2 = FiLMBlock3D(b * 4, b * 4, time_dim, dropout)
        self.up2 = nn.Conv3d(b * 4, b * 3, 3, padding=1); self.dec2a = FiLMBlock3D(b * 6, b * 3, time_dim, dropout); self.dec2b = FiLMBlock3D(b * 3, b * 3, time_dim, dropout)
        self.up1 = nn.Conv3d(b * 3, b * 2, 3, padding=1); self.dec1a = FiLMBlock3D(b * 4, b * 2, time_dim, dropout); self.dec1b = FiLMBlock3D(b * 2, b * 2, time_dim, dropout)
        self.up0 = nn.Conv3d(b * 2, b, 3, padding=1); self.dec0a = FiLMBlock3D(b * 2, b, time_dim, dropout); self.dec0b = FiLMBlock3D(b, b, time_dim, dropout)
        self.out_norm = nn.GroupNorm(min(8, b), b); self.out = nn.Conv3d(b, 2, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, noisy: torch.Tensor, timesteps: torch.Tensor, low32_normalized: torch.Tensor, condition64: torch.Tensor) -> torch.Tensor:
        if tuple(noisy.shape[1:]) != HIGH64_TARGET_SHAPE or tuple(low32_normalized.shape[1:]) != HIGH64_LOW_SHAPE or tuple(condition64.shape[1:]) != HIGH64_CONDITION_SHAPE:
            raise RuntimeError("High64 tensor shape contract mismatch.")
        low64 = upsample_blocks(low32_normalized, 2); conditioning = torch.cat([low64, condition64], dim=1)
        time_value = self.time_mlp(sinusoidal_embedding(timesteps, self.time_dim).to(noisy.dtype))
        h0 = self.enc0b(self.enc0a(self.stem(torch.cat([noisy, conditioning], dim=1)), time_value), time_value)
        c32 = F.avg_pool3d(conditioning, 2, 2); h1 = self.enc1b(self.enc1a(self.down0(h0) + self.cond32(c32), time_value), time_value)
        c16 = F.avg_pool3d(c32, 2, 2); h2 = self.enc2b(self.enc2a(self.down1(h1) + self.cond16(c16), time_value), time_value)
        c8 = F.avg_pool3d(c16, 2, 2); hidden = self.down2(h2) + self.cond8(c8); hidden = self.mid2(self.attention(self.mid1(hidden, time_value)), time_value)
        hidden = self.up2(F.interpolate(hidden, size=h2.shape[2:], mode="trilinear", align_corners=False)); hidden = self.dec2b(self.dec2a(torch.cat([hidden, h2], dim=1), time_value), time_value)
        hidden = self.up1(F.interpolate(hidden, size=h1.shape[2:], mode="trilinear", align_corners=False)); hidden = self.dec1b(self.dec1a(torch.cat([hidden, h1], dim=1), time_value), time_value)
        hidden = self.up0(F.interpolate(hidden, size=h0.shape[2:], mode="trilinear", align_corners=False)); hidden = self.dec0b(self.dec0a(torch.cat([hidden, h0], dim=1), time_value), time_value)
        return self.out(F.silu(self.out_norm(hidden)))


def model_config(model: High64ResidualUNet) -> Dict[str, Any]:
    return {"architecture": "High64ResidualUNet", "target_channels": 2, "low_condition_channels": 2, "spatial_condition_channels": 3, "target_shape": list(HIGH64_TARGET_SHAPE), "low_shape": list(HIGH64_LOW_SHAPE), "base_channels": model.base_channels, "time_dim": model.time_dim, "dropout": model.dropout, "attention_heads": model.attention_heads}


def build_model(config: Dict[str, Any]) -> High64ResidualUNet:
    expected = {"architecture": "High64ResidualUNet", "target_channels": 2, "low_condition_channels": 2, "spatial_condition_channels": 3, "target_shape": list(HIGH64_TARGET_SHAPE), "low_shape": list(HIGH64_LOW_SHAPE)}
    if any(config.get(key) != value for key, value in expected.items()): raise RuntimeError("Checkpoint is not Step19C High64 architecture.")
    return High64ResidualUNet(int(config["base_channels"]), int(config["time_dim"]), float(config["dropout"]), int(config["attention_heads"]))


@torch.no_grad()
def ddim_v_sample(model: High64ResidualUNet, schedule: CosineVSchedule, low32_normalized: torch.Tensor, condition64: torch.Tensor, raw_noise: torch.Tensor, steps: int, guidance_scale: float) -> torch.Tensor:
    latent = project_unit_noise_q2(raw_noise); indices = torch.linspace(schedule.timesteps - 1, 0, steps, device=latent.device).round().long().unique_consecutive()
    for position, timestep in enumerate(indices):
        batch_t = torch.full((latent.shape[0],), int(timestep), device=latent.device, dtype=torch.long)
        conditional = model(latent, batch_t, low32_normalized, condition64)
        if guidance_scale != 1.0:
            unconditional = model(latent, batch_t, torch.zeros_like(low32_normalized), torch.zeros_like(condition64)); prediction = unconditional + guidance_scale * (conditional - unconditional)
        else: prediction = conditional
        prediction = project_q2(prediction.float()); clean, noise = schedule.x0_eps_from_v(latent, batch_t, prediction); clean, noise = project_q2(clean), project_q2(noise)
        latent = project_q2(schedule.alpha[int(indices[position + 1])] * clean + schedule.sigma[int(indices[position + 1])] * noise) if position + 1 < len(indices) else clean
    return project_q2(latent.float())
