import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_branch_conditioning import feature_transform, unit_functional_direction


class BranchConditioningTests(unittest.TestCase):
    def test_correlated_scaled_design_and_regularized_inverse(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(1000, 3)); x[:, 1] = x[:, 0]*100+.001*x[:, 1]
        x[:, 2] *= .001; x = np.column_stack([x, np.ones(len(x))])
        mass = float(len(x)); gram = x.T@x
        b, g, stats = feature_transform(gram, mass)
        scale = np.sqrt(np.maximum(np.diag(g), 1e-12)); scale[-1] = 1
        penalty = np.diag(scale**2*.001); penalty[-1, -1] = 0
        np.testing.assert_allclose(b.T@(g+penalty)@b, np.eye(4), atol=1e-8, rtol=1e-8)
        gradient = np.array([1., 3., .2, -.3])
        np.testing.assert_allclose(b@(b.T@gradient), np.linalg.solve(g+penalty, gradient), atol=1e-5, rtol=1e-8)
        self.assertLess(stats['normalized_rank_tolerance1e8'], 4)
        self.assertGreater(stats['feature_rms_max']/stats['feature_rms_min'], 10000)
        direction, _ = unit_functional_direction(-b@(b.T@gradient), g)
        self.assertAlmostEqual(float(direction@g@direction), 1., places=7)
        self.assertLess(float(gradient@direction), 0)

    def test_identity_and_invalid_moments(self):
        b, g, _ = feature_transform(np.eye(3), 1)
        np.testing.assert_allclose(b, np.diag([1/np.sqrt(1.001), 1/np.sqrt(1.001), 1]), atol=1e-12)
        np.testing.assert_array_equal(g, np.eye(3))
        with self.assertRaises(ValueError): feature_transform(np.eye(3), 0)
        with self.assertRaises(ValueError): feature_transform(np.zeros((3, 3)), 1)
        with self.assertRaises(ValueError): unit_functional_direction(np.zeros(3), np.eye(3))


if __name__ == '__main__': unittest.main()
