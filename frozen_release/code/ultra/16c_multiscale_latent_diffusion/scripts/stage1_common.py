#!/usr/bin/env python3
"""Immutable contracts and model code for Step16C Stage 1 low16 diffusion."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common import (
    CONDITION_CHANNEL_NAMES,
    EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256,
    EXPECTED_FROZEN_AUTOENCODER_SHA256,
    EXPECTED_FROZEN_LATENT_SHA256,
    EXPECTED_LOW_SHAPE,
    FULL_PAYLOAD_KEYS,
    atomic_torch_save,
    channel_mean_std,
    expected_decomposition_contract,
    expected_support_contract,
    sha256_file,
    torch_load_compatible,
    validate_metadata,
    validate_numeric_audit_summary,
    validate_support_visual_gate,
)


STAGE1_NAME = "step16c_stage1_low16_v1"
STAGE1_TARGET_SHAPE = EXPECTED_LOW_SHAPE
STAGE1_CONDITION_SHAPE = (3, 16, 16, 16)
STAGE1_SPLIT_COUNTS = {"train": 56, "val": 10}
STAGE1_SAMPLE_SEEDS = (20260731, 20260732, 20260733, 20260734)
FORBIDDEN_CHECKPOINT_MARKERS = ("16b_64_latent_diffusion", "step16b")


def _load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected a JSON object: %s" % path)
    return value


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def verify_phase_a(
    dataset_path: Path,
    numeric_audit_path: Path,
    support_gate_path: Path,
    support_montage_path: Path,
    scale_summary_path: Path,
    scale_metrics_path: Path,
    scale_montage_paths: Dict[str, Path],
    scale_gate_path: Path,
    autoencoder_checkpoint: Path,
    autoencoder_implementation: Path,
    latent_path: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify every Phase-A artifact before training, resuming, sampling or auditing."""
    required = [
        dataset_path,
        numeric_audit_path,
        support_gate_path,
        support_montage_path,
        scale_summary_path,
        scale_metrics_path,
        scale_gate_path,
        autoencoder_checkpoint,
        autoencoder_implementation,
        latent_path,
        *scale_montage_paths.values(),
    ]
    for path in required:
        _require_file(path)

    dataset_sha = sha256_file(dataset_path)
    numeric_sha = sha256_file(numeric_audit_path)
    support_gate_sha = sha256_file(support_gate_path)
    support_montage_sha = sha256_file(support_montage_path)
    scale_summary_sha = sha256_file(scale_summary_path)
    scale_metrics_sha = sha256_file(scale_metrics_path)
    scale_gate_sha = sha256_file(scale_gate_path)
    autoencoder_sha = sha256_file(autoencoder_checkpoint)
    implementation_sha = sha256_file(autoencoder_implementation)
    latent_sha = sha256_file(latent_path)
    scale_montage_sha = {name: sha256_file(path) for name, path in scale_montage_paths.items()}

    if autoencoder_sha != EXPECTED_FROZEN_AUTOENCODER_SHA256:
        raise RuntimeError("Frozen Autoencoder SHA256 mismatch.")
    if implementation_sha != EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256:
        raise RuntimeError("Frozen decoder implementation SHA256 mismatch.")
    if latent_sha != EXPECTED_FROZEN_LATENT_SHA256:
        raise RuntimeError("Frozen latent SHA256 mismatch.")

    payload = torch_load_compatible(dataset_path, "cpu")
    if not isinstance(payload, dict) or set(payload) != FULL_PAYLOAD_KEYS:
        raise RuntimeError("Stage 1 requires the strict full Step16C payload schema.")
    if payload.get("schema_version") != "step16c_multiscale_v1":
        raise RuntimeError("Unexpected Step16C dataset schema version.")
    low = payload.get("low_targets")
    residual = payload.get("residual_targets")
    condition = payload.get("conditions_16")
    if not isinstance(low, torch.Tensor) or tuple(low.shape) != (66, *STAGE1_TARGET_SHAPE):
        raise RuntimeError("low_targets must have shape [66,2,16,16,16].")
    if not isinstance(residual, torch.Tensor) or tuple(residual.shape) != (66, 2, 64, 64, 64):
        raise RuntimeError("residual_targets must have shape [66,2,64,64,64].")
    if not isinstance(condition, torch.Tensor) or tuple(condition.shape) != (66, *STAGE1_CONDITION_SHAPE):
        raise RuntimeError("conditions_16 must have shape [66,3,16,16,16].")
    if not torch.isfinite(low).all() or not torch.isfinite(residual).all() or not torch.isfinite(condition).all():
        raise RuntimeError("Step16C tensors contain NaN/Inf.")
    if payload.get("condition_channel_names") != CONDITION_CHANNEL_NAMES:
        raise RuntimeError("Stage 1 condition channel order changed.")
    if float(condition.min()) < 0.0 or float(condition.max()) > 1.0:
        raise RuntimeError("Stage 1 conditions must be fractions/presence in [0,1].")
    if not torch.all((condition[:, 1] == 0) | (condition[:, 1] == 1)):
        raise RuntimeError("lesion_presence must remain binary.")

    metadata = payload.get("metadata") or []
    split_indices = validate_metadata(metadata, STAGE1_SPLIT_COUNTS)
    if payload.get("split_indices") != split_indices:
        raise RuntimeError("Stored split_indices differ from metadata.")
    if payload.get("decomposition_contract") != expected_decomposition_contract():
        raise RuntimeError("Exact factor-4 decomposition contract changed.")
    if payload.get("support_contract") != expected_support_contract():
        raise RuntimeError("Anatomical-support contract changed.")
    isolation = payload.get("test_isolation") or {}
    required_isolation = {
        "test_physically_excluded_from_payload": True,
        "payload_splits": ["train", "val"],
        "locked_test_count": 16,
        "test_used_for_statistics": False,
        "test_used_for_training": False,
        "test_used_for_checkpoint_selection": False,
    }
    if any(isolation.get(key) != value for key, value in required_isolation.items()):
        raise RuntimeError("Test-isolation contract is incomplete.")
    locked_ids = [str(value) for value in isolation.get("locked_test_subject_ids", [])]
    active_ids = {str(row["subject_id"]) for row in metadata}
    if len(locked_ids) != 16 or len(set(locked_ids)) != 16 or active_ids.intersection(locked_ids):
        raise RuntimeError("Locked test IDs are invalid or leaked into the active payload.")

    source = payload.get("source_provenance") or {}
    if source.get("autoencoder_sha256") != autoencoder_sha:
        raise RuntimeError("Dataset provenance points to another Autoencoder.")
    if source.get("autoencoder_implementation_sha256") != implementation_sha:
        raise RuntimeError("Dataset provenance points to another decoder implementation.")
    if source.get("latent_sha256") != latent_sha:
        raise RuntimeError("Dataset provenance points to another latent export.")

    normalization = payload.get("normalization") or {}
    low_norm = normalization.get("low") or {}
    if low_norm.get("fit_split") != "train":
        raise RuntimeError("low normalization is not train-only.")
    stored_mean = torch.as_tensor(low_norm.get("channel_mean"), dtype=torch.float32).flatten()
    stored_std = torch.as_tensor(low_norm.get("channel_std"), dtype=torch.float32).flatten()
    actual_mean, actual_std = channel_mean_std(low.float(), split_indices["train"])
    if stored_mean.shape != (2,) or stored_std.shape != (2,):
        raise RuntimeError("low normalization channel count is invalid.")
    if not torch.allclose(stored_mean, actual_mean, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Stored low mean differs from the 56-train recomputation.")
    if not torch.allclose(stored_std, actual_std, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Stored low std differs from the 56-train recomputation.")
    if not torch.isfinite(stored_std).all() or (stored_std <= 0).any():
        raise RuntimeError("Stored low standard deviation is invalid.")

    numeric = _load_json(numeric_audit_path)
    validate_numeric_audit_summary(
        numeric,
        dataset_sha,
        montage_sha256=support_montage_sha,
        train_subject_ids=[metadata[index]["subject_id"] for index in split_indices["train"]],
    )
    support_gate = _load_json(support_gate_path)
    validate_support_visual_gate(support_gate, dataset_sha, support_montage_sha, numeric_sha)

    scale_summary = _load_json(scale_summary_path)
    if scale_summary.get("status") != "READY_REQUIRES_SCALE16_VISUAL_DECISION":
        raise RuntimeError("Deterministic scale audit is incomplete.")
    expected_scale = {
        "dataset_sha256": dataset_sha,
        "numeric_audit_sha256": numeric_sha,
        "support_visual_gate_sha256": support_gate_sha,
        "autoencoder_sha256": autoencoder_sha,
        "autoencoder_implementation_sha256": implementation_sha,
        "latent_sha256": latent_sha,
        "metrics_sha256": scale_metrics_sha,
        "montage_sha256": scale_montage_sha,
        "split_used": "train_only",
        "num_cases": 6,
    }
    if any(scale_summary.get(key) != value for key, value in expected_scale.items()):
        raise RuntimeError("Scale-audit provenance or train-only contract mismatch.")

    scale_gate = _load_json(scale_gate_path)
    if scale_gate.get("gate") != "decomposition_scale_visual" or scale_gate.get("status") != "PASS":
        raise RuntimeError("A PASS decomposition_scale_visual gate is required.")
    if scale_gate.get("selected_low_size") != 16 or scale_gate.get("manual_decision") is not True:
        raise RuntimeError("Stage 1 is registered only for the manually frozen low16 scale.")
    expected_gate = {
        "dataset_sha256": dataset_sha,
        "scale_audit_summary_sha256": scale_summary_sha,
        "scale_metrics_sha256": scale_metrics_sha,
        "montage_sha256": scale_montage_sha,
        "numeric_audit_sha256": numeric_sha,
        "support_visual_gate_sha256": support_gate_sha,
        "autoencoder_sha256": autoencoder_sha,
        "autoencoder_implementation_sha256": implementation_sha,
        "latent_sha256": latent_sha,
    }
    if any(scale_gate.get(key) != value for key, value in expected_gate.items()):
        raise RuntimeError("SCALE_VISUAL_GATE is not bound to the current evidence chain.")

    hashes = {
        "dataset_sha256": dataset_sha,
        "numeric_audit_sha256": numeric_sha,
        "support_visual_gate_sha256": support_gate_sha,
        "support_montage_sha256": support_montage_sha,
        "scale_audit_summary_sha256": scale_summary_sha,
        "scale_metrics_sha256": scale_metrics_sha,
        "scale_montage_sha256": scale_montage_sha,
        "scale_visual_gate_sha256": scale_gate_sha,
        "autoencoder_sha256": autoencoder_sha,
        "autoencoder_implementation_sha256": implementation_sha,
        "latent_sha256": latent_sha,
    }
    return payload, hashes


def sinusoidal_embedding(timesteps: torch.Tensor, dimension: int) -> torch.Tensor:
    half = dimension // 2
    scale = math.log(10000.0) / max(half - 1, 1)
    frequencies = torch.exp(torch.arange(half, device=timesteps.device, dtype=torch.float32) * -scale)
    angles = timesteps.float()[:, None] * frequencies[None]
    value = torch.cat([angles.sin(), angles.cos()], dim=1)
    return F.pad(value, (0, dimension - value.shape[1])) if value.shape[1] < dimension else value


def _groups(channels: int) -> int:
    result = min(8, channels)
    while channels % result:
        result -= 1
    return result


class FiLMBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_channels), in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, value: torch.Tensor, time_value: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(value)))
        scale, shift = self.time(F.silu(time_value)).chunk(2, dim=1)
        hidden = self.norm2(hidden) * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        hidden = self.conv2(self.dropout(F.silu(hidden)))
        return self.skip(value) + hidden


class BottleneckAttention3D(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        if channels % heads:
            raise ValueError("Attention channels must be divisible by heads.")
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.output = nn.Linear(channels, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, channels, x, y, z = value.shape
        sequence = self.norm(value).reshape(batch, channels, x * y * z).transpose(1, 2)
        attended, _ = self.attention(sequence, sequence, sequence, need_weights=False)
        attended = self.output(attended).transpose(1, 2).reshape(batch, channels, x, y, z)
        return value + attended


class Stage1Low16UNet(nn.Module):
    """Fresh 3D conditional U-Net for the 2x16^3 low-frequency target."""

    def __init__(
        self,
        base_channels: int = 48,
        time_dim: int = 192,
        dropout: float = 0.10,
        attention_heads: int = 4,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        if base_channels < 8 or base_channels % 4:
            raise ValueError("base_channels must be >=8 and divisible by 4.")
        self.base_channels = base_channels
        self.time_dim = time_dim
        self.dropout = dropout
        self.attention_heads = attention_heads
        self.use_checkpoint = use_checkpoint
        b = base_channels
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim * 2), nn.SiLU(), nn.Linear(time_dim * 2, time_dim))
        self.stem = nn.Conv3d(2 + 3, b, 3, padding=1)
        self.enc0a = FiLMBlock3D(b, b, time_dim, dropout)
        self.enc0b = FiLMBlock3D(b, b, time_dim, dropout)
        self.down0 = nn.Conv3d(b, b * 2, 4, stride=2, padding=1)
        self.cond8 = nn.Conv3d(3, b * 2, 3, padding=1)
        self.enc1a = FiLMBlock3D(b * 2, b * 2, time_dim, dropout)
        self.enc1b = FiLMBlock3D(b * 2, b * 2, time_dim, dropout)
        self.down1 = nn.Conv3d(b * 2, b * 4, 4, stride=2, padding=1)
        self.cond4 = nn.Conv3d(3, b * 4, 3, padding=1)
        self.mid1 = FiLMBlock3D(b * 4, b * 4, time_dim, dropout)
        self.attention = BottleneckAttention3D(b * 4, attention_heads)
        self.mid2 = FiLMBlock3D(b * 4, b * 4, time_dim, dropout)
        self.up1 = nn.Conv3d(b * 4, b * 2, 3, padding=1)
        self.dec1a = FiLMBlock3D(b * 4, b * 2, time_dim, dropout)
        self.dec1b = FiLMBlock3D(b * 2, b * 2, time_dim, dropout)
        self.up0 = nn.Conv3d(b * 2, b, 3, padding=1)
        self.dec0a = FiLMBlock3D(b * 2, b, time_dim, dropout)
        self.dec0b = FiLMBlock3D(b, b, time_dim, dropout)
        self.out_norm = nn.GroupNorm(_groups(b), b)
        self.out = nn.Conv3d(b, 2, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _block(self, block: FiLMBlock3D, value: torch.Tensor, time_value: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(block, value, time_value, use_reentrant=False)
        return block(value, time_value)

    def forward(self, noisy: torch.Tensor, timesteps: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if tuple(noisy.shape[1:]) != STAGE1_TARGET_SHAPE:
            raise RuntimeError("Stage 1 noisy target must be BCHWD with sample shape 2x16x16x16.")
        if tuple(condition.shape[1:]) != STAGE1_CONDITION_SHAPE:
            raise RuntimeError("Stage 1 condition must be BCHWD with sample shape 3x16x16x16.")
        time_value = self.time_mlp(sinusoidal_embedding(timesteps, self.time_dim).to(noisy.dtype))
        h0 = self._block(self.enc0a, self.stem(torch.cat([noisy, condition], dim=1)), time_value)
        h0 = self._block(self.enc0b, h0, time_value)
        condition8 = F.avg_pool3d(condition, 2, 2)
        h1 = self._block(self.enc1a, self.down0(h0) + self.cond8(condition8), time_value)
        h1 = self._block(self.enc1b, h1, time_value)
        condition4 = F.avg_pool3d(condition8, 2, 2)
        hidden = self.down1(h1) + self.cond4(condition4)
        hidden = self._block(self.mid1, hidden, time_value)
        hidden = self.attention(hidden)
        hidden = self._block(self.mid2, hidden, time_value)
        hidden = self.up1(F.interpolate(hidden, size=h1.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._block(self.dec1a, torch.cat([hidden, h1], dim=1), time_value)
        hidden = self._block(self.dec1b, hidden, time_value)
        hidden = self.up0(F.interpolate(hidden, size=h0.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._block(self.dec0a, torch.cat([hidden, h0], dim=1), time_value)
        hidden = self._block(self.dec0b, hidden, time_value)
        return self.out(F.silu(self.out_norm(hidden)))


def model_config(model: Stage1Low16UNet) -> Dict[str, Any]:
    return {
        "architecture": "Stage1Low16UNet",
        "target_channels": 2,
        "condition_channels": 3,
        "target_shape": list(STAGE1_TARGET_SHAPE),
        "base_channels": model.base_channels,
        "time_dim": model.time_dim,
        "dropout": model.dropout,
        "attention_heads": model.attention_heads,
        "use_checkpoint": model.use_checkpoint,
    }


def build_model(config: Dict[str, Any], use_checkpoint: bool | None = None) -> Stage1Low16UNet:
    if config.get("architecture") != "Stage1Low16UNet":
        raise RuntimeError("Checkpoint is not a Step16C Stage 1 model.")
    if config.get("target_channels") != 2 or config.get("condition_channels") != 3:
        raise RuntimeError("Stage 1 model channel contract mismatch.")
    if config.get("target_shape") != list(STAGE1_TARGET_SHAPE):
        raise RuntimeError("Stage 1 model target shape mismatch.")
    return Stage1Low16UNet(
        base_channels=int(config["base_channels"]),
        time_dim=int(config["time_dim"]),
        dropout=float(config["dropout"]),
        attention_heads=int(config["attention_heads"]),
        use_checkpoint=bool(config["use_checkpoint"] if use_checkpoint is None else use_checkpoint),
    )


class CosineVSchedule:
    """Nichol-Dhariwal cosine VP schedule with v-prediction targets."""

    def __init__(self, timesteps: int, device: torch.device, offset: float = 0.008):
        if timesteps < 10 or not 0.0 <= offset < 1.0:
            raise ValueError("Invalid cosine schedule.")
        steps = torch.arange(timesteps + 1, device=device, dtype=torch.float64)
        cumulative = torch.cos(((steps / timesteps + offset) / (1.0 + offset)) * math.pi / 2.0).square()
        cumulative = cumulative / cumulative[0]
        betas = (1.0 - cumulative[1:] / cumulative[:-1]).clamp(1e-8, 0.999).float()
        self.timesteps = timesteps
        self.offset = offset
        self.betas = betas
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        self.alpha = self.alpha_bar.sqrt()
        self.sigma = (1.0 - self.alpha_bar).sqrt()

    def coefficients(self, timesteps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = (-1, 1, 1, 1, 1)
        return self.alpha[timesteps].view(shape), self.sigma[timesteps].view(shape)

    def q_sample(self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        alpha, sigma = self.coefficients(timesteps)
        return alpha * clean + sigma * noise

    def v_target(self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        alpha, sigma = self.coefficients(timesteps)
        return alpha * noise - sigma * clean

    def x0_eps_from_v(
        self, noisy: torch.Tensor, timesteps: torch.Tensor, prediction: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha, sigma = self.coefficients(timesteps)
        clean = alpha * noisy - sigma * prediction
        noise = sigma * noisy + alpha * prediction
        return clean, noise


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    ema_parameters = dict(ema_model.named_parameters())
    for name, parameter in model.named_parameters():
        ema_parameters[name].lerp_(parameter.detach(), 1.0 - decay)
    for ema_buffer, model_buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(model_buffer)


def clone_as_ema(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model).eval().requires_grad_(False)


def low_normalization(payload: Dict[str, Any], device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    values = payload["normalization"]["low"]
    mean = torch.as_tensor(values["channel_mean"], dtype=torch.float32, device=device).view(1, 2, 1, 1, 1)
    std = torch.as_tensor(values["channel_std"], dtype=torch.float32, device=device).view(1, 2, 1, 1, 1)
    return mean, std


def normalize_low(value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (value - mean) / std


def denormalize_low(value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return value * std + mean


@torch.no_grad()
def ddim_v_sample(
    model: Stage1Low16UNet,
    schedule: CosineVSchedule,
    condition: torch.Tensor,
    initial_noise: torch.Tensor,
    steps: int,
    guidance_scale: float,
    amp: bool,
) -> torch.Tensor:
    if not 2 <= steps <= schedule.timesteps:
        raise ValueError("DDIM steps must be within [2,timesteps].")
    if guidance_scale < 0:
        raise ValueError("guidance_scale must be non-negative.")
    latent = initial_noise.float()
    device = latent.device
    condition = condition.to(device=device, dtype=torch.float32)
    indices = torch.linspace(schedule.timesteps - 1, 0, steps, device=device).round().long().unique_consecutive()
    for position, timestep in enumerate(indices):
        batch_t = torch.full((latent.shape[0],), int(timestep), device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            conditional_v = model(latent, batch_t, condition)
            if guidance_scale != 1.0:
                unconditional_v = model(latent, batch_t, torch.zeros_like(condition))
                prediction_v = unconditional_v + guidance_scale * (conditional_v - unconditional_v)
            else:
                prediction_v = conditional_v
        clean, noise = schedule.x0_eps_from_v(latent, batch_t, prediction_v.float())
        if position + 1 < len(indices):
            previous = int(indices[position + 1])
            latent = schedule.alpha[previous] * clean + schedule.sigma[previous] * noise
        else:
            latent = clean
    return latent.float()


def reject_step16b_checkpoint(state: Dict[str, Any], path: Path) -> None:
    text = (str(path) + " " + str(state.get("stage", "")) + " " + str(state.get("model_config", {}))).lower()
    if any(marker in text for marker in FORBIDDEN_CHECKPOINT_MARKERS):
        raise RuntimeError("Step16B checkpoints are scientifically incompatible and explicitly forbidden.")
    if state.get("stage") != STAGE1_NAME or state.get("initialization") != "fresh_random_no_step16b_weights":
        raise RuntimeError("Checkpoint does not prove fresh Step16C Stage 1 initialization.")
