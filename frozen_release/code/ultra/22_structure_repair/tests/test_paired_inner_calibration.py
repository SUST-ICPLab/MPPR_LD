import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from diagnose_paired_inner_calibration import raw_transport_change
from diagnose_branch_fit import compose
from diagnose_linear_capacity import inverse_target


class PairedInnerCalibrationTests(unittest.TestCase):
    def test_raw_subvoxel_changes_on_each_axis(self):
        shape = (7, 8, 9)
        for axis in range(3):
            dims = [1, 1, 1, 1, 1]; dims[axis+2] = shape[axis]
            base = (-.4+torch.arange(shape[axis])*.08).reshape(dims).expand(1, 1, *shape).clone()
            normal = torch.zeros(1, 3, *shape); normal[:, axis] = 1
            zero = torch.zeros_like(base)
            self.assertTrue(torch.equal(raw_transport_change(base, zero, normal), zero))
            changed = raw_transport_change(base, torch.full_like(base, .25), normal)
            torch.testing.assert_close(changed[:, :, 1:-1, 1:-1, 1:-1], torch.full_like(changed[:, :, 1:-1, 1:-1, 1:-1], .02), atol=2e-7, rtol=0)

    def test_inverse_cap_residual_recovers_known_inner_correction(self):
        base = torch.linspace(-.4, .1, 7).reshape(1, 1, 7, 1, 1).expand(1, 1, 7, 8, 9).clone()
        gate = torch.ones_like(base)*.5; gate[:, :, :2] = 0; gate[:, :, 5:] = -.5
        normal = torch.zeros(1, 3, 7, 8, 9); normal[:, 0] = 1
        field = torch.full_like(base, .25); intensity = torch.full_like(base, -.01)
        delta = torch.where(gate > 0, torch.full_like(base, .017), torch.zeros_like(base))
        target = compose(base, intensity+delta, field, normal, gate)
        warp = raw_transport_change(base, field, normal)
        label = inverse_target(target[0, 0].numpy(), base[0, 0].numpy(), gate[0, 0].numpy())-intensity[0, 0].numpy()-warp[0, 0].numpy()
        inner = gate[0, 0].numpy() > 0
        np.testing.assert_allclose(label[inner], .017, atol=2e-7, rtol=0)
        original = compose(base, intensity, field, normal, gate)
        self.assertTrue(torch.equal(original[gate <= 0], target[gate <= 0]))


if __name__ == '__main__': unittest.main()
