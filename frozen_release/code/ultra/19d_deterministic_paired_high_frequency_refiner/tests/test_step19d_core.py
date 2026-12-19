from __future__ import annotations

import sys
from pathlib import Path

import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from refiner_common import paired_refiner_loss, project_q2, support_boundary  # noqa: E402


def test_project_q2_has_zero_block_mean():
    value = torch.randn(2, 2, 8, 8, 8)
    projected = project_q2(value)
    assert float(torch.nn.functional.avg_pool3d(projected, 2, 2).abs().max()) < 1e-6


def test_exact_prediction_has_lower_loss_than_zero():
    target = project_q2(torch.randn(1, 2, 8, 8, 8))
    condition = torch.zeros(1, 3, 8, 8, 8)
    condition[:, 2] = 1.0
    scale = torch.ones(1, 2, 1, 1, 1)
    exact = paired_refiner_loss(target, target, condition, scale, 0.5, 0.1, 0.1, 1e-3)
    zero = paired_refiner_loss(torch.zeros_like(target), target, condition, scale, 0.5, 0.1, 0.1, 1e-3)
    assert float(exact["total"]) < float(zero["total"])
    assert float(exact["raw_mae"]) == 0.0


def test_support_boundary_detects_edge():
    condition = torch.zeros(1, 3, 8, 8, 8)
    condition[:, 2, 2:6, 2:6, 2:6] = 1.0
    boundary = support_boundary(condition)
    assert float(boundary.sum()) > 0
    assert float(boundary[:, :, 3:5, 3:5, 3:5].max()) == 0.0
