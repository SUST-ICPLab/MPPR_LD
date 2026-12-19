#!/usr/bin/env python3
"""Deterministic 16-to-32 refiner adapted from the validated Step19E prior."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]
ULTRA_ROOT = REPO_ROOT / "code/ultra"
STEP19D_SCRIPTS = ULTRA_ROOT / "19d_deterministic_paired_high_frequency_refiner/scripts"
STEP19C_SCRIPTS = ULTRA_ROOT / "19c_three_scale_anatomy_generation/scripts"
STEP19B_SCRIPTS = ULTRA_ROOT / "19b_external_anatomy_generation/scripts"
for path in (STEP19D_SCRIPTS, STEP19C_SCRIPTS, STEP19B_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from refiner_common import (  # noqa: E402
    DeterministicHigh64Refiner,
    paired_refiner_loss,
)
from mid32_common import project_q2  # noqa: E402
from common import upsample_blocks  # noqa: E402

STAGE = "step19g_deterministic_mid32_refiner_v1"
TARGET_SHAPE = (2, 32, 32, 32)
LOW_SHAPE = (2, 16, 16, 16)
CONDITION_SHAPE = (3, 32, 32, 32)


class DeterministicMid32Refiner(DeterministicHigh64Refiner):
    """Scale-adapted Step19E architecture with no sampling noise."""

    def forward(self, low16_normalized: torch.Tensor, condition32: torch.Tensor) -> torch.Tensor:
        if tuple(low16_normalized.shape[1:]) != LOW_SHAPE:
            raise RuntimeError("Step19G low16 shape mismatch.")
        if tuple(condition32.shape[1:]) != CONDITION_SHAPE:
            raise RuntimeError("Step19G condition32 shape mismatch.")
        low32 = upsample_blocks(low16_normalized, 2)
        conditioning = torch.cat([low32, condition32], dim=1)
        h0 = self._run(self.enc0a, self.stem(conditioning))
        h0 = self._run(self.enc0b, h0)
        c16 = F.avg_pool3d(conditioning, 2, 2)
        h1 = self._run(self.enc1a, self.down0(h0) + self.cond32(c16))
        h1 = self._run(self.enc1b, h1)
        c8 = F.avg_pool3d(c16, 2, 2)
        h2 = self._run(self.enc2a, self.down1(h1) + self.cond16(c8))
        h2 = self._run(self.enc2b, h2)
        c4 = F.avg_pool3d(c8, 2, 2)
        hidden = self._run(self.mid1, self.down2(h2) + self.cond8(c4))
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


def model_config(model: DeterministicMid32Refiner) -> Dict[str, Any]:
    return {
        "architecture": "DeterministicMid32Refiner",
        "target_shape": list(TARGET_SHAPE),
        "low_shape": list(LOW_SHAPE),
        "condition_shape": list(CONDITION_SHAPE),
        "base_channels": model.base_channels,
        "dropout": model.dropout,
        "use_checkpoint": model.use_checkpoint,
        "stochastic_sampling": False,
        "step19e_state_layout_compatible": True,
    }


def build_model(config: Dict[str, Any], use_checkpoint: Optional[bool] = None) -> DeterministicMid32Refiner:
    required = {
        "architecture": "DeterministicMid32Refiner",
        "target_shape": list(TARGET_SHAPE),
        "low_shape": list(LOW_SHAPE),
        "condition_shape": list(CONDITION_SHAPE),
        "stochastic_sampling": False,
        "step19e_state_layout_compatible": True,
    }
    if any(config.get(key) != value for key, value in required.items()):
        raise RuntimeError("Checkpoint is not the Step19G deterministic Mid32 architecture.")
    return DeterministicMid32Refiner(
        base_channels=int(config["base_channels"]),
        dropout=float(config["dropout"]),
        use_checkpoint=bool(config["use_checkpoint"] if use_checkpoint is None else use_checkpoint),
    )


def fold_normalization(payload: Dict[str, Any], fit_indices: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    low = payload["low16_targets"][fit_indices].float()
    residual = payload["mid_residual32_targets"][fit_indices].float()
    mean = low.mean(dim=(0, 2, 3, 4)).to(device).view(1, 2, 1, 1, 1)
    std = low.std(dim=(0, 2, 3, 4), unbiased=False).clamp_min(1e-6).to(device).view(1, 2, 1, 1, 1)
    scale = residual.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-6).to(device).view(1, 2, 1, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not torch.isfinite(scale).all():
        raise RuntimeError("Step19G fold-only normalization is invalid.")
    return mean, std, scale


def gradient_l1(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.stack([F.l1_loss(left.diff(dim=axis), right.diff(dim=axis)) for axis in (2, 3, 4)]).mean()


def gradient_energy(value: torch.Tensor) -> torch.Tensor:
    return torch.stack([value.diff(dim=axis).abs().mean() for axis in (2, 3, 4)]).mean()


def high_frequency_l1(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(left - F.avg_pool3d(left, 3, 1, 1), right - F.avg_pool3d(right, 3, 1, 1))


def decoded_paired_terms(
    autoencoder: torch.nn.Module,
    prediction_raw: torch.Tensor,
    target_raw: torch.Tensor,
    true_low16: torch.Tensor,
    true_high64: torch.Tensor,
    parent_mean: torch.Tensor,
    parent_std: torch.Tensor,
    training: bool,
) -> Dict[str, torch.Tensor]:
    from torch.utils.checkpoint import checkpoint

    predicted_low32 = upsample_blocks(true_low16, 2) + prediction_raw
    target_low32 = upsample_blocks(true_low16, 2) + target_raw
    predicted_parent = upsample_blocks(predicted_low32, 2) + true_high64
    target_parent = upsample_blocks(target_low32, 2) + true_high64

    def decode(value: torch.Tensor, with_gradient: bool) -> torch.Tensor:
        latent = value * parent_std + parent_mean
        if with_gradient and torch.is_grad_enabled():
            return checkpoint(autoencoder.decode, latent, use_reentrant=False)
        return autoencoder.decode(latent)

    predicted_mri = decode(predicted_parent, training)
    with torch.no_grad():
        target_mri = decode(target_parent, False)
    predicted_energy = gradient_energy(predicted_mri)
    target_energy = gradient_energy(target_mri).detach()
    return {
        "decoded_mae": F.l1_loss(predicted_mri, target_mri),
        "decoded_gradient_l1": gradient_l1(predicted_mri, target_mri),
        "decoded_high_frequency_l1": high_frequency_l1(predicted_mri, target_mri),
        "decoded_gradient_energy_error": (predicted_energy - target_energy).abs(),
        "decoded_gradient_energy": predicted_energy.detach(),
        "target_decoded_gradient_energy": target_energy,
    }


def combined_loss(
    prediction_true: torch.Tensor,
    prediction_oof: torch.Tensor,
    target_normalized: torch.Tensor,
    condition32: torch.Tensor,
    residual_scale: torch.Tensor,
    decoded: Dict[str, torch.Tensor],
    args: Any,
) -> Dict[str, torch.Tensor]:
    paired = paired_refiner_loss(
        prediction_true,
        target_normalized,
        condition32,
        residual_scale,
        args.gradient_weight,
        args.correlation_weight,
        args.outside_support_weight,
        args.charbonnier_epsilon,
    )
    oof_consistency = F.smooth_l1_loss(project_q2(prediction_oof), project_q2(prediction_true).detach())
    total = (
        paired["total"]
        + args.oof_consistency_weight * oof_consistency
        + args.decoded_mae_weight * decoded["decoded_mae"]
        + args.decoded_gradient_weight * decoded["decoded_gradient_l1"]
        + args.decoded_high_frequency_weight * decoded["decoded_high_frequency_l1"]
        + args.decoded_energy_weight * decoded["decoded_gradient_energy_error"]
    )
    return {**paired, **decoded, "oof_consistency": oof_consistency, "total": total}