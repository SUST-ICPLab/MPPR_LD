import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from diagnose_intensity_basis import intensity_basis, augmented_rows, predict_raw, decode_raw
from diagnose_linear_capacity import design_rows


class IntensityBasis(unittest.TestCase):
    def test_sparse_design_matches_full_prediction_including_corners(self):
        rng = np.random.default_rng(3)
        feature = rng.normal(size=(24, 5, 6, 7)).astype(np.float32)
        gate = rng.uniform(-1, 1, size=(5, 6, 7)).astype(np.float32)
        base = rng.uniform(-1, 1, size=(5, 6, 7)).astype(np.float32)
        coords = np.array([[0, 0, 0], [4, 5, 6], [2, 3, 4]])
        ft = torch.from_numpy(feature)[None]; gt = torch.from_numpy(gate)[None, None]; bt = torch.from_numpy(base)[None, None]
        ix = tuple(coords.T); basis = intensity_basis(bt, gt)[0].numpy()
        x = augmented_rows(design_rows(feature, gate, coords), basis[:, ix[0], ix[1], ix[2]].T)
        weights = rng.normal(size=(2, 692))*.01
        expected = x@weights.T
        actual = predict_raw(ft, gt, bt, weights)[0].numpy()[:, ix[0], ix[1], ix[2]].T
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)

    def test_extra_zero_recovers_linear_model_and_protected_cap(self):
        rng = np.random.default_rng(2); w = rng.normal(size=(2, 676))*.01
        aug = np.concatenate([w[:, :-1], np.zeros((2, 16)), w[:, -1:]], axis=1)
        feature = torch.randn(1, 24, 5, 5, 5); gate = torch.ones(1, 1, 5, 5, 5)
        gate[:, :, :2] = 0; gate[:, :, 3:] = -.5; base = torch.zeros_like(gate)
        linear = predict_raw(feature, gate, base, w); extra = predict_raw(feature, gate, base, aug)
        self.assertTrue(torch.equal(linear, extra))
        output = decode_raw(extra*1000, base, gate)
        self.assertTrue(torch.equal(output[gate == 0], base[gate == 0]))
        self.assertLessEqual(float((abs(output-base)-.15*gate.abs()).max()), 1e-7)

    def test_basis_is_continuous_at_fixed_knots_and_strength_interaction(self):
        base = torch.tensor([-.250001, -.25, -.249999]).reshape(1, 1, 1, 1, 3)
        gate = torch.full_like(base, -.4)
        basis = intensity_basis(base, gate)
        self.assertTrue(torch.allclose(basis[:, 8:], basis[:, :8]*.4))
        self.assertLess(float(basis.diff(dim=4).abs().max()), 2e-6)


if __name__ == '__main__': unittest.main()
