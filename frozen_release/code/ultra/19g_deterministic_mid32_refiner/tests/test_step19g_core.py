import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
ULTRA = ROOT.parent
for path in (
    ROOT / "scripts",
    ULTRA / "19d_deterministic_paired_high_frequency_refiner/scripts",
    ULTRA / "19c_three_scale_anatomy_generation/scripts",
    ULTRA / "19b_external_anatomy_generation/scripts",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from refiner_common import DeterministicHigh64Refiner
from mid32_refiner_common import (
    DeterministicMid32Refiner,
    combined_loss,
    fold_normalization,
)
from mid32_common import project_q2
from common import downsample_blocks, upsample_blocks


def test_step19e_state_layout_is_strictly_compatible():
    source = DeterministicHigh64Refiner(base_channels=8, dropout=0.0, use_checkpoint=False)
    target = DeterministicMid32Refiner(base_channels=8, dropout=0.0, use_checkpoint=False)
    target.load_state_dict(source.state_dict(), strict=True)
    assert list(source.state_dict()) == list(target.state_dict())


def test_mid32_forward_shape_q2_and_low16_preservation():
    model = DeterministicMid32Refiner(base_channels=8, dropout=0.0, use_checkpoint=False)
    low = torch.randn(1, 2, 16, 16, 16)
    condition = torch.randn(1, 3, 32, 32, 32)
    output = model(low, condition)
    assert output.shape == (1, 2, 32, 32, 32)
    assert torch.isfinite(output).all()
    assert float(downsample_blocks(output, 2).abs().max()) < 1e-5
    reconstructed = upsample_blocks(low, 2) + output
    assert torch.allclose(downsample_blocks(reconstructed, 2), low, atol=1e-5, rtol=0)


def test_combined_loss_is_finite_and_backpropagates():
    prediction_true = project_q2(torch.randn(1, 2, 32, 32, 32, requires_grad=True))
    prediction_true.retain_grad()
    prediction_oof = project_q2(torch.randn(1, 2, 32, 32, 32, requires_grad=True))
    prediction_oof.retain_grad()
    target = project_q2(torch.randn_like(prediction_true))
    condition = torch.rand(1, 3, 32, 32, 32)
    scale = torch.ones(1, 2, 1, 1, 1)
    decoded = {
        "decoded_mae": prediction_true.abs().mean(),
        "decoded_gradient_l1": prediction_true.diff(dim=2).abs().mean(),
        "decoded_high_frequency_l1": prediction_true.square().mean(),
        "decoded_gradient_energy_error": prediction_true.mean().abs(),
        "decoded_gradient_energy": prediction_true.detach().abs().mean(),
        "target_decoded_gradient_energy": target.detach().abs().mean(),
    }
    args = SimpleNamespace(
        gradient_weight=0.5,
        correlation_weight=0.1,
        outside_support_weight=0.1,
        charbonnier_epsilon=1e-3,
        oof_consistency_weight=0.25,
        decoded_mae_weight=0.5,
        decoded_gradient_weight=2.0,
        decoded_high_frequency_weight=1.0,
        decoded_energy_weight=4.0,
    )
    losses = combined_loss(
        prediction_true,
        prediction_oof,
        target,
        condition,
        scale,
        decoded,
        args,
    )
    assert all(torch.isfinite(value).all() for value in losses.values())
    losses["total"].backward()
    assert prediction_true.grad is not None and torch.isfinite(prediction_true.grad).all()
    assert prediction_oof.grad is not None and torch.isfinite(prediction_oof.grad).all()


def test_fold_normalization_uses_only_requested_fit_indices():
    payload = {
        "low16_targets": torch.stack([
            torch.zeros(2, 16, 16, 16),
            torch.ones(2, 16, 16, 16),
            torch.full((2, 16, 16, 16), 1000.0),
        ]),
        "mid_residual32_targets": torch.stack([
            torch.ones(2, 32, 32, 32),
            torch.full((2, 32, 32, 32), 3.0),
            torch.full((2, 32, 32, 32), 1000.0),
        ]),
    }
    mean, std, scale = fold_normalization(payload, [0, 1], torch.device("cpu"))
    assert torch.allclose(mean.flatten(), torch.tensor([0.5, 0.5]))
    assert torch.allclose(std.flatten(), torch.tensor([0.5, 0.5]))
    expected_scale = torch.tensor(5.0).sqrt()
    assert torch.allclose(scale.flatten(), expected_scale.repeat(2))