import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_branch_transport_trial import BranchTransportAdapter
from diagnose_branch_fit import compose


class BranchFitCompositionTests(unittest.TestCase):
    def test_actual_forward_and_fixed_outer_reproduction(self):
        torch.manual_seed(19)
        model = BranchTransportAdapter(torch.nn.Conv3d(24, 1, 3, padding=1))
        with torch.no_grad():
            for parameter in model.delta.parameters(): parameter.normal_(0, .02)
        f = torch.randn(1, 24, 7, 8, 9); g = torch.ones(1, 1, 7, 8, 9); g[:, :, :2] = 0; g[:, :, 5:] = -.5
        normal = torch.zeros(1, 3, 7, 8, 9); normal[:, 0] = 1; g.transport_normal = normal
        base = torch.tanh(model.base(f)); x = torch.cat([f, g], 1); raw = model.delta.intensity(x)
        intensity = torch.where(g > 0, raw[:, :1], raw[:, 1:2])
        for purpose in ['paired', 'generated']:
            displacement = model.delta.displacement(x, g, purpose=purpose)
            output = compose(base, intensity, displacement, normal, g)
            self.assertTrue(torch.equal(output, model(f, g, purpose=purpose)))
            changed = compose(base, intensity, torch.where(g > 0, -displacement, displacement), normal, g)
            self.assertTrue(torch.equal(output[g <= 0], changed[g <= 0]))
            self.assertTrue(torch.equal(output[g == 0], base[g == 0]))
            self.assertLessEqual(float((abs(output-base)-.15*g.abs()).max()), 1e-6)

    def test_zero_and_known_subvoxel_shift_on_each_noncubic_axis(self):
        shape = (7, 8, 9)
        for axis in range(3):
            dims = [1, 1, 1, 1, 1]; dims[axis+2] = shape[axis]
            base = (-.4+torch.arange(shape[axis])*.08).reshape(dims).expand(1, 1, *shape).clone()
            g = torch.ones_like(base); normal = torch.zeros(1, 3, *shape); normal[:, axis] = 1
            zero = torch.zeros_like(base)
            self.assertTrue(torch.equal(compose(base, zero, zero, normal, g), base))
            out = compose(base, zero, torch.full_like(base, .25), normal, g)
            expected = base+.15*torch.tanh(torch.tensor(.02/.15))
            torch.testing.assert_close(out[:, :, 1:-1, 1:-1, 1:-1], expected[:, :, 1:-1, 1:-1, 1:-1], atol=2e-7, rtol=0)


if __name__ == '__main__': unittest.main()
