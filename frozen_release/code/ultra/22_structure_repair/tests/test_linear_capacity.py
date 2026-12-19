"""Sparse convolution design parity and bounded inverse response tests."""
import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from diagnose_linear_capacity import design_rows, inverse_target, solve_system


class LinearCapacityContracts(unittest.TestCase):
    def test_sparse_design_matches_conv3d_including_zero_padded_corners(self):
        rng = np.random.default_rng(29)
        feature = rng.normal(size=(2, 7, 8, 9)).astype(np.float32)
        gate = rng.normal(size=(7, 8, 9)).astype(np.float32)
        conv = torch.nn.Conv3d(3, 1, 3, padding=1)
        coords = np.array([[0, 0, 0], [6, 7, 8], [3, 4, 5]])
        design = design_rows(feature, gate, coords)
        beta = np.r_[conv.weight.detach().numpy().ravel(), conv.bias.detach().numpy()]
        actual = conv(torch.from_numpy(np.concatenate([feature, gate[None]])[None])).detach().numpy()[0, 0]
        np.testing.assert_allclose(design@beta, actual[tuple(coords.T)], atol=1e-6)

    def test_inverse_recovers_unsaturated_gated_residual_and_caps_extreme_target(self):
        base = np.zeros(3); target = np.array([.03, -.03, 1.]); gate = np.array([1., -.5, 1.])
        raw = inverse_target(target, base, gate)
        recovered = abs(gate)*.15*np.tanh(raw/.15)
        np.testing.assert_allclose(recovered[:2], target[:2], atol=1e-6)
        self.assertAlmostEqual(float(recovered[2]), .1425)

    def test_ridge_keeps_unpenalized_constant_intercept(self):
        rng = np.random.default_rng(31)
        x = np.column_stack([rng.normal(size=(200, 3)), np.ones(200)])
        y = np.full(200, .03)
        beta, residual = solve_system(x.T@x, x.T@y, 200)
        np.testing.assert_allclose(beta, [0., 0., 0., .03], atol=1e-9)
        self.assertLess(residual, 1e-8)


if __name__ == '__main__': unittest.main()
