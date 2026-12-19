#!/usr/bin/env python3
"""Contracts, model, and losses for the Step19D deterministic paired refiner."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP_ROOT = REPO_ROOT / "code/ultra/19d_deterministic_paired_high_frequency_refiner"
STEP19C_ROOT = REPO_ROOT / "code/ultra/19c_three_scale_anatomy_generation"
STEP19C_SCRIPTS = STEP19C_ROOT / "scripts"
STEP19B_SCRIPTS = REPO_ROOT / "code/ultra/19b_external_anatomy_generation/scripts"
if str(STEP19C_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19C_SCRIPTS))
if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from mid32_common import project_q2  # noqa: E402
from three_scale_common import load_json, repo_path  # noqa: E402
from common import sha256_file, torch_load_compatible, upsample_blocks  # noqa: E402


STAGE = "step19d_deterministic_paired_high64_refiner_v1"
TARGET_SHAPE = (2, 64, 64, 64)
LOW_SHAPE = (2, 32, 32, 32)
CONDITION_SHAPE = (3, 64, 64, 64)
FORMAL_SEEDS = (20260738, 20260739)


def _require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError("Missing %s: %s" % (label, path))
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError("%s SHA256 mismatch: observed=%s expected=%s" % (label, observed, expected))


def verify_inputs(
    dataset_path: Path,
    build_summary_path: Path,
    dataset_audit_path: Path,
    diagnosis_gate_path: Path,
    baseline_gate_path: Path,
    baseline_sample_path: Path,
) -> Dict[str, Any]:
    build = load_json(build_summary_path)
    audit = load_json(dataset_audit_path)
    diagnosis = load_json(diagnosis_gate_path)
    baseline_gate = load_json(baseline_gate_path)
    dataset_hash = sha256_file(dataset_path)
    if build.get("status") != "BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT":
        raise RuntimeError("Step19C build receipt is not PASS.")
    if build.get("output_sha256") != dataset_hash:
        raise RuntimeError("Step19C dataset differs from its build receipt.")
    if audit.get("status") != "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" or audit.get("flags") != []:
        raise RuntimeError("Step19C dataset audit is not PASS.")
    if audit.get("dataset_sha256") != dataset_hash or audit.get("test_used") is not False:
        raise RuntimeError("Step19C dataset audit is stale or used test.")
    required_diagnosis = {
        "status": "FAIL_HIGH64_STOCHASTIC_STAGE",
        "manual_decision": True,
        "oracle_true_low32_also_noisy": True,
        "high64_stochastic_stage_failed": True,
        "additional_epochs_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
        "next_stage_authorized": "step19d_deterministic_paired_high_frequency_refiner",
    }
    if any(diagnosis.get(key) != value for key, value in required_diagnosis.items()):
        raise RuntimeError("Step19C failure diagnosis does not authorize Step19D.")
    required_baseline = {
        "gate": "step16c_stage2_oracle_and_end_to_end_visual",
        "status": "PASS",
        "manual_decision": True,
        "training_seed": 20260727,
        "stage2_seed_validated": True,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(baseline_gate.get(key) != value for key, value in required_baseline.items()):
        raise RuntimeError("Frozen Step16C validation baseline is not the selected PASS gate.")
    _require_hash(
        baseline_sample_path,
        str(baseline_gate.get("sample_payload_sha256")),
        "Step16C validation baseline payload",
    )
    payload = torch_load_compatible(dataset_path, "cpu")
    isolation = payload.get("test_isolation") or {}
    if isolation.get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Step19D requires physical test exclusion.")
    if isolation.get("payload_splits") != ["train", "val"]:
        raise RuntimeError("Step19D payload may contain only train and validation.")
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    if len(train_indices) != 56 or len(val_indices) != 10:
        raise RuntimeError("Frozen Step19D split counts changed.")
    expected = {
        "low32_targets": (66,) + LOW_SHAPE,
        "high_residual64_targets": (66,) + TARGET_SHAPE,
        "conditions_64": (66,) + CONDITION_SHAPE,
    }
    for key, shape in expected.items():
        value = payload.get(key)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise RuntimeError("%s shape changed: %r" % (key, getattr(value, "shape", None)))
        if not torch.isfinite(value).all():
            raise RuntimeError("%s contains NaN/Inf." % key)
    return {
        "payload": payload,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "evidence_hashes": {
            "dataset_sha256": dataset_hash,
            "build_summary_sha256": sha256_file(build_summary_path),
            "dataset_audit_sha256": sha256_file(dataset_audit_path),
            "high64_failure_diagnosis_sha256": sha256_file(diagnosis_gate_path),
            "step16c_baseline_gate_sha256": sha256_file(baseline_gate_path),
            "step16c_baseline_sample_sha256": sha256_file(baseline_sample_path),
        },
    }


def low32_normalization(payload: Dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    values = payload["normalization"]["low32"]
    if values.get("fit_split") != "train":
        raise RuntimeError("Low32 normalization must be train-only.")
    mean = torch.as_tensor(values["channel_mean"], dtype=torch.float32, device=device).view(1, 2, 1, 1, 1)
    std = torch.as_tensor(values["channel_std"], dtype=torch.float32, device=device).view(1, 2, 1, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise RuntimeError("Low32 normalization is invalid.")
    return mean, std


def high64_scale(payload: Dict[str, Any], device: torch.device) -> torch.Tensor:
    values = payload["normalization"]["high_residual64"]
    if values.get("fit_split") != "train" or values.get("centering") is not False:
        raise RuntimeError("High64 scale must be train-only and non-centered.")
    scale = torch.as_tensor(values["channel_rms_scale"], dtype=torch.float32, device=device).view(1, 2, 1, 1, 1)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise RuntimeError("High64 scale is invalid.")
    return scale


def _groups(channels: int) -> int:
    result = min(8, channels)
    while channels % result:
        result -= 1
    return result


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_channels), in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.dropout = nn.Dropout3d(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(value)))
        hidden = self.conv2(self.dropout(F.silu(self.norm2(hidden))))
        return self.skip(value) + hidden


class DeterministicHigh64Refiner(nn.Module):
    """Paired 32-to-64 residual refiner with no sampling noise."""

    def __init__(self, base_channels: int = 24, dropout: float = 0.05, use_checkpoint: bool = True):
        super().__init__()
        if base_channels < 8 or base_channels % 4:
            raise ValueError("base_channels must be >=8 and divisible by 4.")
        self.base_channels = base_channels
        self.dropout = dropout
        self.use_checkpoint = use_checkpoint
        b = base_channels
        self.stem = nn.Conv3d(5, b, 3, padding=1)
        self.enc0a = ResidualBlock3D(b, b, dropout)
        self.enc0b = ResidualBlock3D(b, b, dropout)
        self.down0 = nn.Conv3d(b, b * 2, 4, stride=2, padding=1)
        self.cond32 = nn.Conv3d(5, b * 2, 3, padding=1)
        self.enc1a = ResidualBlock3D(b * 2, b * 2, dropout)
        self.enc1b = ResidualBlock3D(b * 2, b * 2, dropout)
        self.down1 = nn.Conv3d(b * 2, b * 3, 4, stride=2, padding=1)
        self.cond16 = nn.Conv3d(5, b * 3, 3, padding=1)
        self.enc2a = ResidualBlock3D(b * 3, b * 3, dropout)
        self.enc2b = ResidualBlock3D(b * 3, b * 3, dropout)
        self.down2 = nn.Conv3d(b * 3, b * 4, 4, stride=2, padding=1)
        self.cond8 = nn.Conv3d(5, b * 4, 3, padding=1)
        self.mid1 = ResidualBlock3D(b * 4, b * 4, dropout)
        self.mid2 = ResidualBlock3D(b * 4, b * 4, dropout)
        self.up2 = nn.Conv3d(b * 4, b * 3, 3, padding=1)
        self.dec2a = ResidualBlock3D(b * 6, b * 3, dropout)
        self.dec2b = ResidualBlock3D(b * 3, b * 3, dropout)
        self.up1 = nn.Conv3d(b * 3, b * 2, 3, padding=1)
        self.dec1a = ResidualBlock3D(b * 4, b * 2, dropout)
        self.dec1b = ResidualBlock3D(b * 2, b * 2, dropout)
        self.up0 = nn.Conv3d(b * 2, b, 3, padding=1)
        self.dec0a = ResidualBlock3D(b * 2, b, dropout)
        self.dec0b = ResidualBlock3D(b, b, dropout)
        self.out_norm = nn.GroupNorm(_groups(b), b)
        self.out = nn.Conv3d(b, 2, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _run(self, block: nn.Module, value: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(block, value, use_reentrant=False)
        return block(value)

    def forward(self, low32_normalized: torch.Tensor, condition64: torch.Tensor) -> torch.Tensor:
        if tuple(low32_normalized.shape[1:]) != LOW_SHAPE:
            raise RuntimeError("Step19D low32 shape mismatch.")
        if tuple(condition64.shape[1:]) != CONDITION_SHAPE:
            raise RuntimeError("Step19D condition64 shape mismatch.")
        low64 = upsample_blocks(low32_normalized, 2)
        conditioning = torch.cat([low64, condition64], dim=1)
        h0 = self._run(self.enc0a, self.stem(conditioning))
        h0 = self._run(self.enc0b, h0)
        c32 = F.avg_pool3d(conditioning, 2, 2)
        h1 = self._run(self.enc1a, self.down0(h0) + self.cond32(c32))
        h1 = self._run(self.enc1b, h1)
        c16 = F.avg_pool3d(c32, 2, 2)
        h2 = self._run(self.enc2a, self.down1(h1) + self.cond16(c16))
        h2 = self._run(self.enc2b, h2)
        c8 = F.avg_pool3d(c16, 2, 2)
        hidden = self._run(self.mid1, self.down2(h2) + self.cond8(c8))
        hidden = self._run(self.mid2, hidden)
        hidden = self.up2(F.interpolate(hidden, size=h2.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._run(self.dec2a, torch.cat([hidden, h2], dim=1))
        hidden = self._run(self.dec2b, hidden)
        hidden = self.up1(F.interpolate(hidden, size=h1.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._run(self.dec1a, torch.cat([hidden, h1], dim=1))
        hidden = self._run(self.dec1b, hidden)
        hidden = self.up0(F.interpolate(hidden, size=h0.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._run(self.dec0a, torch.cat([hidden, h0], dim=1))
        hidden = self._run(self.dec0b, hidden)
        return project_q2(self.out(F.silu(self.out_norm(hidden))).float())


def model_config(model: DeterministicHigh64Refiner) -> Dict[str, Any]:
    return {
        "architecture": "DeterministicHigh64Refiner",
        "target_shape": list(TARGET_SHAPE),
        "low_shape": list(LOW_SHAPE),
        "condition_shape": list(CONDITION_SHAPE),
        "base_channels": model.base_channels,
        "dropout": model.dropout,
        "use_checkpoint": model.use_checkpoint,
        "stochastic_sampling": False,
    }


def build_model(config: Dict[str, Any], use_checkpoint: Optional[bool] = None) -> DeterministicHigh64Refiner:
    required = {
        "architecture": "DeterministicHigh64Refiner",
        "target_shape": list(TARGET_SHAPE),
        "low_shape": list(LOW_SHAPE),
        "condition_shape": list(CONDITION_SHAPE),
        "stochastic_sampling": False,
    }
    if any(config.get(key) != value for key, value in required.items()):
        raise RuntimeError("Checkpoint is not the frozen Step19D deterministic architecture.")
    return DeterministicHigh64Refiner(
        base_channels=int(config["base_channels"]),
        dropout=float(config["dropout"]),
        use_checkpoint=bool(config["use_checkpoint"] if use_checkpoint is None else use_checkpoint),
    )


def support_boundary(condition64: torch.Tensor) -> torch.Tensor:
    support = condition64[:, 2:3]
    dilated = F.max_pool3d(support, 3, 1, 1)
    eroded = -F.max_pool3d(-support, 3, 1, 1)
    return (dilated - eroded).clamp(0, 1)


def gradient_l1(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.stack([F.l1_loss(left.diff(dim=axis), right.diff(dim=axis)) for axis in (2, 3, 4)]).mean()


def paired_refiner_loss(
    prediction_normalized: torch.Tensor,
    target_normalized: torch.Tensor,
    condition64: torch.Tensor,
    residual_scale: torch.Tensor,
    gradient_weight: float,
    correlation_weight: float,
    outside_support_weight: float,
    epsilon: float,
) -> Dict[str, torch.Tensor]:
    prediction_normalized = project_q2(prediction_normalized.float())
    target_normalized = project_q2(target_normalized.float())
    weight = (
        1.0
        + 2.0 * condition64[:, 0:1]
        + 2.0 * condition64[:, 1:2]
        + 0.5 * condition64[:, 2:3]
        + 1.0 * support_boundary(condition64)
    )
    weight = weight / weight.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    difference = prediction_normalized - target_normalized
    charbonnier = (torch.sqrt(difference.square() + epsilon * epsilon) * weight).mean()
    prediction_raw = prediction_normalized * residual_scale
    target_raw = target_normalized * residual_scale
    gradient = gradient_l1(prediction_raw, target_raw)
    flat_prediction = prediction_normalized.flatten(1)
    flat_target = target_normalized.flatten(1)
    cosine = F.cosine_similarity(flat_prediction, flat_target, dim=1, eps=1e-6)
    correlation = (1.0 - cosine).mean()
    outside = (prediction_raw.abs() * (1.0 - condition64[:, 2:3]).clamp(0, 1)).mean()
    total = (
        charbonnier
        + gradient_weight * gradient
        + correlation_weight * correlation
        + outside_support_weight * outside
    )
    return {
        "total": total,
        "charbonnier": charbonnier,
        "gradient_l1": gradient,
        "correlation_loss": correlation,
        "outside_support_l1": outside,
        "cosine_similarity": cosine.mean(),
        "prediction_rms": prediction_raw.square().mean().sqrt(),
        "target_rms": target_raw.square().mean().sqrt(),
        "raw_mae": F.l1_loss(prediction_raw, target_raw),
    }
