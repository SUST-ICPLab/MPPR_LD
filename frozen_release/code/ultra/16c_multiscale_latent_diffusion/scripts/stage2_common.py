#!/usr/bin/env python3
"""Frozen contracts and model code for Step16C Stage 2 Q-residual diffusion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common import (
    ALGEBRA_TOLERANCE,
    CONDITION_CHANNEL_NAMES,
    EXPECTED_FULL_SHAPE,
    EXPECTED_LOW_SHAPE,
    channel_rms,
    downsample_blocks,
    highpass_project,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
)
from crossfit_common import CROSSFIT_FOLD_COUNTS, CROSSFIT_STAGE, verify_promotion
from stage1_common import (
    BottleneckAttention3D,
    CosineVSchedule,
    FiLMBlock3D,
    STAGE1_NAME,
    low_normalization,
    normalize_low,
    sinusoidal_embedding,
    verify_phase_a,
)


STAGE2_NAME = "step16c_stage2_qres64_v1"
STAGE2_TARGET_SHAPE = EXPECTED_FULL_SHAPE
STAGE2_LOW_SHAPE = EXPECTED_LOW_SHAPE
STAGE2_CONDITION_SHAPE = (3, 64, 64, 64)
STAGE2_TRAINING_SEEDS = (20260726, 20260727)
STAGE2_ORACLE_SAMPLE_SEEDS = (20260901, 20260902)
STAGE2_E2E_SAMPLE_SEEDS = (20260901, 20260902, 20260903, 20260904)
STAGE2_DDIM_STEPS = 100
STAGE2_GUIDANCE_SCALE = 1.0
STAGE2_TRUE_LOW_PROBABILITY = 0.5
STAGE2_OOF_LOW_PROBABILITY = 0.5
PROJECTED_NOISE_CORRECTION = math.sqrt(64.0 / 63.0)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected JSON object: %s" % path)
    return value


def _require_hash(path: Path, expected: str, label: str) -> None:
    if sha256_file(path) != expected:
        raise RuntimeError("%s SHA256 mismatch: %s" % (label, path))


def residual_scale(
    payload: Dict[str, Any], device: Union[torch.device, str] = "cpu"
) -> torch.Tensor:
    values = payload.get("normalization", {}).get("residual", {})
    if values.get("fit_split") != "train" or values.get("centering") is not False:
        raise RuntimeError("Residual normalization must be train-only and scale-only.")
    scale = torch.as_tensor(values.get("channel_rms_scale"), dtype=torch.float32, device=device).flatten()
    if scale.shape != (2,) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise RuntimeError("Residual RMS scale is invalid.")
    return scale.view(1, 2, 1, 1, 1)


def normalize_residual(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return value / scale


def denormalize_residual(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return value * scale


def project_unit_noise(value: torch.Tensor) -> torch.Tensor:
    """Project arbitrary Gaussian noise into Q and restore unit marginal variance."""
    return highpass_project(value) * PROJECTED_NOISE_CORRECTION


def verify_stage2_inputs(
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
    promotion_path: Path,
    stage1_gate_a_path: Path,
    stage1_gate_b_path: Path,
    stage1_sample_a_path: Path,
    stage1_sample_b_path: Path,
    oof_payload_path: Path,
    oof_audit_path: Path,
    oof_gate_path: Path,
    oof_montage_paths: Dict[str, Path],
) -> Dict[str, Any]:
    """Verify the complete Stage 1/OOF chain before any Stage 2 action."""
    payload, phase_hashes = verify_phase_a(
        dataset_path, numeric_audit_path, support_gate_path, support_montage_path,
        scale_summary_path, scale_metrics_path, scale_montage_paths, scale_gate_path,
        autoencoder_checkpoint, autoencoder_implementation, latent_path,
    )
    promotion = verify_promotion(promotion_path, stage1_gate_a_path, stage1_gate_b_path, phase_hashes)
    promotion_sha = sha256_file(promotion_path)

    oof_gate = load_json(oof_gate_path)
    required_gate = {
        "gate": "step16c_stage1_crossfit_oof_visual",
        "status": "PASS",
        "manual_decision": True,
        "stage2_authorized": True,
        "test_access_authorized": False,
        "test_used": False,
        "next_authorized_stage": "stage2_residual_implementation_and_validation",
        "promotion_sha256": promotion_sha,
    }
    if any(oof_gate.get(key) != value for key, value in required_gate.items()):
        raise RuntimeError("OOF visual gate is incomplete, stale, or over-authorized.")
    if not str(oof_gate.get("reviewer", "")).strip() or len(str(oof_gate.get("note", "")).strip()) < 40:
        raise RuntimeError("OOF visual gate lacks a substantive manual review.")
    _require_hash(oof_payload_path, str(oof_gate.get("oof_payload_sha256")), "OOF payload")
    _require_hash(oof_audit_path, str(oof_gate.get("audit_summary_sha256")), "OOF audit")
    for name, path in oof_montage_paths.items():
        _require_hash(path, str((oof_gate.get("montage_sha256") or {}).get(name)), "OOF %s montage" % name)

    oof_audit = load_json(oof_audit_path)
    if oof_audit.get("status") != "NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW" or oof_audit.get("flags") != []:
        raise RuntimeError("Stage 2 requires the frozen numeric OOF PASS.")
    if oof_audit.get("promotion_sha256") != promotion_sha or oof_audit.get("test_used") is not False:
        raise RuntimeError("OOF audit promotion/test contract mismatch.")

    oof = torch_load_compatible(oof_payload_path, "cpu")
    if oof.get("stage") != CROSSFIT_STAGE or oof.get("status") != "OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT":
        raise RuntimeError("Stage 2 requires the formal Stage 1 cross-fit OOF payload.")
    if oof.get("phase_a_hashes") != phase_hashes or oof.get("promotion_sha256") != promotion_sha:
        raise RuntimeError("OOF payload provenance differs from the current evidence chain.")
    if oof.get("official_validation_used") is not False or oof.get("test_used") is not False:
        raise RuntimeError("OOF payload does not prove validation/test isolation.")
    if int(oof.get("ddim_steps", -1)) != 100 or float(oof.get("guidance_scale", -1)) != 1.5:
        raise RuntimeError("OOF low must use the frozen DDIM100/CFG1.5 sampler.")
    if oof.get("precision") != "fp32" or oof.get("random_generated_to_real_paired_error_is_valid") is not False:
        raise RuntimeError("OOF precision or non-paired interpretation changed.")

    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    metadata = payload["metadata"]
    expected_train_subjects = [str(metadata[index]["subject_id"]) for index in train_indices]
    expected_val_subjects = [str(metadata[index]["subject_id"]) for index in val_indices]
    rows = oof.get("metadata") or []
    observed_train_subjects = [str(row.get("subject_id")) for row in rows]
    if len(rows) != 56 or observed_train_subjects != expected_train_subjects:
        raise RuntimeError("OOF rows do not exactly align with the 56 frozen training subjects.")
    if len(set(int(row.get("source_index", -1)) for row in rows)) != 56:
        raise RuntimeError("OOF source coverage is not unique.")
    fold_counts = [sum(int(row.get("oof_fold", -1)) == fold for row in rows) for fold in range(5)]
    if fold_counts != CROSSFIT_FOLD_COUNTS:
        raise RuntimeError("OOF fold counts changed.")
    for output_index, (row, source_index) in enumerate(zip(rows, train_indices)):
        if int(row.get("output_index", -1)) != output_index or int(row.get("source_index", -1)) != source_index:
            raise RuntimeError("OOF output/source index order changed.")
        if str(row.get("subject_id")) in {str(value) for value in row.get("fit_subjects", [])}:
            raise RuntimeError("OOF row leaked its own subject into the fit set.")

    oof_low = oof.get("oof_low")
    oof_low_normalized = oof.get("oof_low_normalized")
    if not isinstance(oof_low, torch.Tensor) or tuple(oof_low.shape) != (56, 2, 16, 16, 16):
        raise RuntimeError("OOF low tensor shape mismatch.")
    if not isinstance(oof_low_normalized, torch.Tensor) or tuple(oof_low_normalized.shape) != tuple(oof_low.shape):
        raise RuntimeError("OOF normalized low tensor shape mismatch.")
    if not torch.isfinite(oof_low).all() or not torch.isfinite(oof_low_normalized).all():
        raise RuntimeError("OOF low contains NaN/Inf.")
    if not torch.equal(oof.get("conditions_16"), payload["conditions_16"][train_indices].float()):
        raise RuntimeError("OOF conditions differ from the frozen training conditions.")

    low_mean, low_std = low_normalization(payload, "cpu")
    expected_global_normalized = normalize_low(oof_low.float(), low_mean, low_std)
    if not torch.isfinite(expected_global_normalized).all():
        raise RuntimeError("OOF low is invalid under the frozen global Stage 2 conditioning normalization.")

    residual = payload["residual_targets"].float()
    scale = residual_scale(payload, "cpu")
    actual_scale = channel_rms(residual, train_indices).view_as(scale)
    if not torch.allclose(scale, actual_scale, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Residual RMS scale differs from the 56-train recomputation.")
    if float(downsample_blocks(residual).abs().max()) >= ALGEBRA_TOLERANCE:
        raise RuntimeError("Frozen residual targets violate D(residual)=0.")

    stage1_gates = [load_json(stage1_gate_a_path), load_json(stage1_gate_b_path)]
    sample_paths = [stage1_sample_a_path, stage1_sample_b_path]
    sample_payloads: List[Dict[str, Any]] = []
    for gate, sample_path in zip(stage1_gates, sample_paths):
        if gate.get("status") != "PASS" or gate.get("manual_decision") is not True or gate.get("test_used") is not False:
            raise RuntimeError("Stage 2 validation requires two frozen Stage 1 PASS gates.")
        if gate.get("phase_a_hashes") != phase_hashes:
            raise RuntimeError("Stage 1 validation gate Phase-A identity changed.")
        _require_hash(sample_path, str(gate.get("sample_payload_sha256")), "Stage 1 validation samples")
        samples = torch_load_compatible(sample_path, "cpu")
        if samples.get("stage") != STAGE1_NAME or samples.get("test_used") is not False:
            raise RuntimeError("Stage 1 validation sample identity changed.")
        generated = samples.get("generated_low")
        if not isinstance(generated, torch.Tensor) or tuple(generated.shape) != (10, 4, 2, 16, 16, 16):
            raise RuntimeError("Stage 1 validation samples must be [10,4,2,16,16,16].")
        if not torch.isfinite(generated).all():
            raise RuntimeError("Stage 1 validation samples contain NaN/Inf.")
        observed = [str(row.get("subject_id")) for row in samples.get("metadata", [])]
        if observed != expected_val_subjects:
            raise RuntimeError("Stage 1 validation samples do not cover the fixed ten subjects in order.")
        if not torch.equal(samples.get("conditions_16"), payload["conditions_16"][val_indices].float()):
            raise RuntimeError("Stage 1 validation sample conditions changed.")
        sample_payloads.append(samples)

    validation_generated_low = torch.stack(
        [sample_payloads[0]["generated_low"][:, 0], sample_payloads[1]["generated_low"][:, 0]], dim=1
    ).float()
    hashes = {
        "phase_a_hashes": phase_hashes,
        "promotion_sha256": promotion_sha,
        "oof_payload_sha256": sha256_file(oof_payload_path),
        "oof_audit_sha256": sha256_file(oof_audit_path),
        "oof_visual_gate_sha256": sha256_file(oof_gate_path),
        "oof_montage_sha256": {name: sha256_file(path) for name, path in oof_montage_paths.items()},
        "stage1_validation_gate_sha256": [sha256_file(stage1_gate_a_path), sha256_file(stage1_gate_b_path)],
        "stage1_validation_sample_sha256": [sha256_file(path) for path in sample_paths],
    }
    return {
        "payload": payload,
        "phase_hashes": phase_hashes,
        "oof": oof,
        "oof_low": oof_low.float().contiguous(),
        "stage1_validation_samples": sample_payloads,
        "validation_generated_low": validation_generated_low.contiguous(),
        "stage2_input_hashes": hashes,
        "promotion": promotion,
        "oof_gate": oof_gate,
    }


def _groups(channels: int) -> int:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups


class Stage2ResidualUNet(nn.Module):
    """Memory-conscious full-volume 3D U-Net for a projected 2x64^3 residual."""

    def __init__(
        self,
        base_channels: int = 24,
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
        self.stem = nn.Conv3d(2 + 2 + 3, b, 3, padding=1)
        self.enc0a = FiLMBlock3D(b, b, time_dim, dropout)
        self.enc0b = FiLMBlock3D(b, b, time_dim, dropout)
        self.down0 = nn.Conv3d(b, b * 2, 4, stride=2, padding=1)
        self.cond32 = nn.Conv3d(5, b * 2, 3, padding=1)
        self.enc1a = FiLMBlock3D(b * 2, b * 2, time_dim, dropout)
        self.enc1b = FiLMBlock3D(b * 2, b * 2, time_dim, dropout)
        self.down1 = nn.Conv3d(b * 2, b * 3, 4, stride=2, padding=1)
        self.cond16 = nn.Conv3d(5, b * 3, 3, padding=1)
        self.enc2a = FiLMBlock3D(b * 3, b * 3, time_dim, dropout)
        self.enc2b = FiLMBlock3D(b * 3, b * 3, time_dim, dropout)
        self.down2 = nn.Conv3d(b * 3, b * 4, 4, stride=2, padding=1)
        self.cond8 = nn.Conv3d(5, b * 4, 3, padding=1)
        self.mid1 = FiLMBlock3D(b * 4, b * 4, time_dim, dropout)
        self.attention = BottleneckAttention3D(b * 4, attention_heads)
        self.mid2 = FiLMBlock3D(b * 4, b * 4, time_dim, dropout)
        self.up2 = nn.Conv3d(b * 4, b * 3, 3, padding=1)
        self.dec2a = FiLMBlock3D(b * 6, b * 3, time_dim, dropout)
        self.dec2b = FiLMBlock3D(b * 3, b * 3, time_dim, dropout)
        self.up1 = nn.Conv3d(b * 3, b * 2, 3, padding=1)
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

    def forward(
        self,
        noisy: torch.Tensor,
        timesteps: torch.Tensor,
        low_normalized: torch.Tensor,
        condition64: torch.Tensor,
    ) -> torch.Tensor:
        if tuple(noisy.shape[1:]) != STAGE2_TARGET_SHAPE:
            raise RuntimeError("Stage 2 noisy residual must have sample shape 2x64x64x64.")
        if tuple(low_normalized.shape[1:]) != STAGE2_LOW_SHAPE:
            raise RuntimeError("Stage 2 low condition must have sample shape 2x16x16x16.")
        if tuple(condition64.shape[1:]) != STAGE2_CONDITION_SHAPE:
            raise RuntimeError("Stage 2 spatial condition must have sample shape 3x64x64x64.")
        low64 = upsample_blocks(low_normalized)
        conditioning = torch.cat([low64, condition64], dim=1)
        time_value = self.time_mlp(sinusoidal_embedding(timesteps, self.time_dim).to(noisy.dtype))
        h0 = self._block(self.enc0a, self.stem(torch.cat([noisy, conditioning], dim=1)), time_value)
        h0 = self._block(self.enc0b, h0, time_value)
        c32 = F.avg_pool3d(conditioning, 2, 2)
        h1 = self._block(self.enc1a, self.down0(h0) + self.cond32(c32), time_value)
        h1 = self._block(self.enc1b, h1, time_value)
        c16 = F.avg_pool3d(c32, 2, 2)
        h2 = self._block(self.enc2a, self.down1(h1) + self.cond16(c16), time_value)
        h2 = self._block(self.enc2b, h2, time_value)
        c8 = F.avg_pool3d(c16, 2, 2)
        hidden = self.down2(h2) + self.cond8(c8)
        hidden = self._block(self.mid1, hidden, time_value)
        hidden = self.attention(hidden)
        hidden = self._block(self.mid2, hidden, time_value)
        hidden = self.up2(F.interpolate(hidden, size=h2.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._block(self.dec2a, torch.cat([hidden, h2], dim=1), time_value)
        hidden = self._block(self.dec2b, hidden, time_value)
        hidden = self.up1(F.interpolate(hidden, size=h1.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._block(self.dec1a, torch.cat([hidden, h1], dim=1), time_value)
        hidden = self._block(self.dec1b, hidden, time_value)
        hidden = self.up0(F.interpolate(hidden, size=h0.shape[2:], mode="trilinear", align_corners=False))
        hidden = self._block(self.dec0a, torch.cat([hidden, h0], dim=1), time_value)
        hidden = self._block(self.dec0b, hidden, time_value)
        return self.out(F.silu(self.out_norm(hidden)))


def model_config(model: Stage2ResidualUNet) -> Dict[str, Any]:
    return {
        "architecture": "Stage2ResidualUNet",
        "target_channels": 2,
        "low_condition_channels": 2,
        "spatial_condition_channels": 3,
        "target_shape": list(STAGE2_TARGET_SHAPE),
        "low_shape": list(STAGE2_LOW_SHAPE),
        "base_channels": model.base_channels,
        "time_dim": model.time_dim,
        "dropout": model.dropout,
        "attention_heads": model.attention_heads,
        "use_checkpoint": model.use_checkpoint,
    }


def build_model(
    config: Dict[str, Any], use_checkpoint: Optional[bool] = None
) -> Stage2ResidualUNet:
    expected = {
        "architecture": "Stage2ResidualUNet",
        "target_channels": 2,
        "low_condition_channels": 2,
        "spatial_condition_channels": 3,
        "target_shape": list(STAGE2_TARGET_SHAPE),
        "low_shape": list(STAGE2_LOW_SHAPE),
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Checkpoint is not the frozen Step16C Stage 2 residual architecture.")
    return Stage2ResidualUNet(
        base_channels=int(config["base_channels"]),
        time_dim=int(config["time_dim"]),
        dropout=float(config["dropout"]),
        attention_heads=int(config["attention_heads"]),
        use_checkpoint=bool(config["use_checkpoint"] if use_checkpoint is None else use_checkpoint),
    )


@torch.no_grad()
def residual_ddim_v_sample(
    model: Stage2ResidualUNet,
    schedule: CosineVSchedule,
    low_normalized: torch.Tensor,
    condition64: torch.Tensor,
    raw_initial_noise: torch.Tensor,
    steps: int,
    guidance_scale: float,
    amp: bool,
) -> torch.Tensor:
    if not 2 <= steps <= schedule.timesteps:
        raise ValueError("DDIM steps must be within [2,timesteps].")
    if guidance_scale < 0:
        raise ValueError("guidance_scale must be non-negative.")
    latent = project_unit_noise(raw_initial_noise.float())
    device = latent.device
    low_normalized = low_normalized.to(device=device, dtype=torch.float32)
    condition64 = condition64.to(device=device, dtype=torch.float32)
    indices = torch.linspace(schedule.timesteps - 1, 0, steps, device=device).round().long().unique_consecutive()
    for position, timestep in enumerate(indices):
        batch_t = torch.full((latent.shape[0],), int(timestep), device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            conditional = model(latent, batch_t, low_normalized, condition64)
            if guidance_scale != 1.0:
                unconditional = model(latent, batch_t, torch.zeros_like(low_normalized), torch.zeros_like(condition64))
                prediction = unconditional + guidance_scale * (conditional - unconditional)
            else:
                prediction = conditional
        prediction = highpass_project(prediction.float())
        clean, noise = schedule.x0_eps_from_v(latent, batch_t, prediction)
        clean = highpass_project(clean)
        noise = highpass_project(noise)
        if position + 1 < len(indices):
            previous = int(indices[position + 1])
            latent = schedule.alpha[previous] * clean + schedule.sigma[previous] * noise
            latent = highpass_project(latent)
        else:
            latent = clean
    return highpass_project(latent.float())


def selection_validation_lows(verified: Dict[str, Any]) -> torch.Tensor:
    """Two independent fixed generated-low variants for validation selection."""
    value = verified["validation_generated_low"]
    if tuple(value.shape) != (10, 2, 2, 16, 16, 16):
        raise RuntimeError("Stage 2 validation generated-low selection tensor changed.")
    return value
