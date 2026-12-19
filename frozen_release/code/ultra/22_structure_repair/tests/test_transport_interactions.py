import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from diagnose_transport_interactions import response_features, augment, predict, EXTRA_DIM
from diagnose_linear_capacity import design_rows


class InteractionTests(unittest.TestCase):
    def test_features_and_sparse_dense_prediction_match(self):
        rng = np.random.default_rng(9); shape = (6, 7, 8)
        feature = rng.normal(size=(24,)+shape).astype(np.float32)
        base = np.tanh(feature[0]); gate = np.ones(shape, np.float32); gate[3:] = -.5
        derivative = rng.normal(0, .2, size=shape).astype(np.float32)
        extra = response_features(feature, base, gate, derivative)
        self.assertEqual(extra.shape, (EXTRA_DIM,)+shape)
        self.assertTrue(np.array_equal(response_features(feature, base, gate, derivative*0), extra*0))
        np.testing.assert_allclose(response_features(feature, base, gate, -derivative), -extra)
        coords = np.array([[0, 0, 0], [5, 6, 7], [2, 3, 4], [4, 2, 1]])
        design = augment(design_rows(feature, gate, coords), extra[:, coords[:, 0], coords[:, 1], coords[:, 2]].T)
        weights = rng.normal(0, .0001, size=(2, 676+EXTRA_DIM))
        full = predict(torch.from_numpy(feature[None]), torch.from_numpy(gate[None, None]), extra, weights)
        side = (gate[tuple(coords.T)] < 0).astype(int)
        expected = np.clip(np.sum(design*weights[side], axis=1), -1, 1)
        np.testing.assert_allclose(full[tuple(coords.T)], expected, atol=2e-7, rtol=0)


if __name__ == '__main__': unittest.main()
