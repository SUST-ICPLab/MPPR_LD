import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from scipy import ndimage
from diagnose_profile_alignment import (profile_displacement, select_shifts,
    raw_sum_output, warp_difference, OFFSETS, SHIFTS)


class ProfileAlignmentTests(unittest.TestCase):
    def test_known_shifts_all_axes_and_positive_affine_brightness(self):
        shape = (17, 19, 21); grid = np.indices(shape, dtype=np.float32)
        editable = np.zeros(shape, bool); editable[8, 9, 10] = True
        for axis in range(3):
            base = np.tanh((grid[axis]-(shape[axis]//2-.3))/1.8).astype(np.float32)
            normal = np.zeros((3,)+shape, np.float32); normal[axis] = 1
            for shift in (-1., -.5, .5, 1.):
                with self.subTest(axis=axis, shift=shift):
                    target = ndimage.map_coordinates(base, grid+normal*shift,
                        order=1, mode='nearest', prefilter=False)
                    plain, _ = profile_displacement(base, target, normal, editable)
                    changed, _ = profile_displacement(.7*base+.1, 1.3*target-.2, normal, editable)
                    self.assertEqual(float(plain[editable][0]), shift)
                    np.testing.assert_array_equal(plain, changed)
                    self.assertTrue(np.all(plain[~editable] == 0))
            zero, _ = profile_displacement(base, .4*base+.25, normal, editable)
            self.assertEqual(float(zero[editable][0]), 0.)

    def test_flat_low_information_and_linear_profile_ties_return_zero(self):
        offsets = np.array(OFFSETS, dtype=np.float32)[:, None]
        flat = np.ones_like(offsets)
        low = offsets*.0001
        ramp = offsets*.2
        for target, profiles in [
                (flat, np.stack([flat]*len(SHIFTS))),
                (flat, np.stack([ramp+s for s in SHIFTS])),
                (ramp, np.stack([flat]*len(SHIFTS))),
                (low, np.stack([low+s*.0001 for s in SHIFTS])),
                (ramp+.8, np.stack([ramp+s*.2 for s in SHIFTS]))]:
            displacement, _, _ = select_shifts(target, profiles)
            np.testing.assert_array_equal(displacement, 0.)

    def test_warp_identity_cumulative_cap_and_protection(self):
        rng = np.random.default_rng(17); shape = (9, 10, 11)
        base = rng.uniform(-1, 1, shape).astype(np.float32)
        normal = np.zeros((3,)+shape, np.float32); normal[2] = 1
        np.testing.assert_array_equal(warp_difference(base, normal, np.zeros(shape, np.float32)), 0.)
        strength = rng.uniform(0, 1, shape).astype(np.float32); strength[:3] = 0
        warp = warp_difference(base, normal, np.ones(shape, np.float32))
        result = raw_sum_output(base, rng.normal(0, 2, shape), warp, strength, 'tanh')
        np.testing.assert_array_equal(result[strength == 0], base[strength == 0])
        self.assertLessEqual(float(np.max(abs(result-base)-.15*strength)), 1e-7)
        self.assertTrue(np.isfinite(result).all())
        self.assertLessEqual(float(abs(result).max()), 1.)


if __name__ == '__main__': unittest.main()
