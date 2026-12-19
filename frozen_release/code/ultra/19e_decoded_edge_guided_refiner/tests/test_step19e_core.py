from __future__ import annotations

import sys
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import train_edge_refiner as m  # noqa: E402


def test_zero_edge_losses():
    value = torch.randn(1, 1, 8, 8, 8)
    assert float(m.gradient_l1(value, value)) == 0.0
    assert float(m.high_frequency_l1(value, value)) == 0.0


def test_gradient_energy_is_finite():
    value = torch.randn(2, 1, 8, 8, 8)
    result = m.gradient_energy(value)
    assert result.ndim == 0
    assert torch.isfinite(result)
