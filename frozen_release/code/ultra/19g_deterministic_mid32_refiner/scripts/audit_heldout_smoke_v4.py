#!/usr/bin/env python3
"""Dimension- and scale-safe entry point for the Step19G smoke audit."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import audit_heldout_smoke_v2 as audit_v2
from audit_heldout_smoke_v3 import spatial_gradient_energy


_stage2_spatial_center = audit_v2.stage2_spatial_center
_stage2_condition_panel = audit_v2.stage2_condition_panel


def condition64(condition: torch.Tensor) -> torch.Tensor:
    """Upscale a Step19G 32-grid condition only for legacy 64-grid panels."""
    if tuple(condition.shape) == (3, 32, 32, 32):
        return F.interpolate(
            condition.unsqueeze(0).float(),
            size=(64, 64, 64),
            mode="nearest",
        ).squeeze(0)
    if tuple(condition.shape) == (3, 64, 64, 64):
        return condition
    raise RuntimeError("Step19G montage condition must be 3x32x32x32 or 3x64x64x64")


def spatial_center_compatible(condition: torch.Tensor):
    return _stage2_spatial_center(condition64(condition))


def condition_panel_compatible(condition: torch.Tensor, axis: int, center: int, label: str):
    return _stage2_condition_panel(condition64(condition), axis, center, label)


if __name__ == "__main__":
    audit_v2.energy = spatial_gradient_energy
    audit_v2.stage2_spatial_center = spatial_center_compatible
    audit_v2.stage2_condition_panel = condition_panel_compatible
    audit_v2.main(audit_v2.parser().parse_args())
