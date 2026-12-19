"""Synthetic spatial-contract checks before the fit-only displacement probe."""
import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_edge_position import normal_shift, normal_field, contour_at
from independent_boundary_metrics import otsu_contour
from diagnose_correction_transfer import apply_bounded_delta


class EdgePositionContracts(unittest.TestCase):
    def test_transferred_delta_is_capped_once_and_preserves_protected_values(self):
        base = np.array([-.5, .95, -.8, .1], np.float32)
        delta = np.array([.03, .2, -.3, .05], np.float32)
        strength = np.array([.5, 1., 1., 0.], np.float32)
        result = apply_bounded_delta(base, delta, strength)
        np.testing.assert_allclose(result, [-.47, 1., -.95, .1], atol=1e-6)
        np.testing.assert_array_equal(result[strength == 0], base[strength == 0])

    def test_ramp_shift_has_correct_axis_direction_and_subvoxel_interpolation(self):
        base = np.broadcast_to(np.linspace(-.6, .6, 13, dtype=np.float32)[:, None, None], (13, 9, 7)).copy()
        normal = np.zeros((3,)+base.shape, np.float32); normal[0] = 1
        strength = np.ones_like(base); strength[:2] = 0; strength[-2:] = 0
        shifted = normal_shift(base, normal, strength, .5)
        np.testing.assert_allclose(shifted[2:-2]-base[2:-2], .05, atol=1e-6)
        np.testing.assert_array_equal(shifted[strength == 0], base[strength == 0])
        np.testing.assert_array_equal(normal_shift(base, normal, strength, 0), base)

    def test_cap_and_gate_strength_bound_a_large_intensity_jump(self):
        base = np.full((9, 9, 9), -1., np.float32); base[4:] = 1
        normal = np.zeros((3,)+base.shape, np.float32); normal[0] = 1
        strength = np.full_like(base, .5); strength[:, :2] = 0
        shifted = normal_shift(base, normal, strength, 1)
        self.assertLessEqual(float(np.max(abs(shifted-base)-.15*strength)), 1e-6)
        self.assertAlmostEqual(float(shifted[3, 3, 3]-base[3, 3, 3]), .075, places=6)
        np.testing.assert_array_equal(shifted[strength == 0], base[strength == 0])

    def test_normal_points_inward_and_fixed_native_threshold_recovers_same_contour(self):
        grid = np.indices((25, 25, 25)); radius = np.sqrt(((grid-12)**2).sum(0))
        envelope = radius <= 8; normal = normal_field(envelope)
        self.assertLess(normal[0, 20, 12, 12], -.9)
        self.assertGreater(normal[0, 4, 12, 12], .9)
        image = np.where(envelope, .5, -.8).astype(np.float32)
        contour, threshold = otsu_contour(image)
        np.testing.assert_array_equal(contour_at(image, threshold), contour)


if __name__ == '__main__': unittest.main()
