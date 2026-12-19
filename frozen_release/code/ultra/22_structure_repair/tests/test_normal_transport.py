import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_normal_transport import transport_oracle, residual_regions


class NormalTransport(unittest.TestCase):
    def setUp(self):
        self.grid = np.indices((13, 13, 13), dtype=np.float32)
        self.envelope = self.grid[0] >= 6
        self.strength = np.zeros((13, 13, 13), np.float32); self.strength[4:9] = .5

    def test_exact_target_and_constant_signal_are_fixed_points(self):
        base = self.grid[0]/12-1
        out, shift, _ = transport_oracle(base, base, self.envelope, self.strength)
        np.testing.assert_array_equal(out, base); self.assertEqual(float(abs(shift).max()), 0.)
        base = np.full_like(base, -.5)
        out, shift, _ = transport_oracle(base, base+.2, self.envelope, self.strength)
        np.testing.assert_array_equal(out, base); self.assertEqual(float(abs(shift).max()), 0.)

    def test_spatially_opposite_errors_produce_opposite_transport(self):
        base = self.grid[0]/12-1; target = base.copy()
        target[:, :6] += .04; target[:, 6:] -= .04
        out, shift, derivative = transport_oracle(base, target, self.envelope, self.strength)
        self.assertGreater(float(shift[6, 3, 6]), 0.)
        self.assertLess(float(shift[6, 9, 6]), 0.)
        self.assertLess(float(abs(out-target)[self.strength > 0].mean()), float(abs(base-target)[self.strength > 0].mean()))
        np.testing.assert_array_equal(out[self.strength == 0], base[self.strength == 0])
        self.assertLessEqual(float((abs(out-base)-.15*self.strength).max()), 1e-7)

    def test_regions_partition_editable_voxels(self):
        masks = residual_regions(self.envelope, self.strength > 0)
        for a,b in [('inner','outer'),('distance_le_1','distance_gt_1'),('curvature_le_025','curvature_gt_025')]:
            self.assertFalse((masks[a] & masks[b]).any())
            np.testing.assert_array_equal(masks[a] | masks[b], self.strength > 0)


if __name__ == '__main__': unittest.main()
