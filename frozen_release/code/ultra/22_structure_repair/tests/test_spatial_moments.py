"""Check conditional moments and oracle protection independently of real data."""
import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_spatial_moments import same_side_moments, offset_average, projected_probe
from repair_moment_trial import moment_losses
from repair_separated_trial import separated_losses
from repair_geometry_trial import GeometryAdapter


class SpatialMoments(unittest.TestCase):
    def test_constant_error_per_side_has_no_spurious_slope_at_interface(self):
        pred = torch.full((1, 1, 9, 9, 9), -.2); pred[:, :, :4] = .1
        gate = torch.ones_like(pred); gate[:, :, 4:] = -1; gate[:, :, 0] = 0
        value = same_side_moments(pred, torch.zeros_like(pred), torch.ones_like(pred), gate)
        self.assertLess(float(value), 1e-7)

    def test_linear_ramp_has_known_first_moment(self):
        ramp = torch.arange(9.).reshape(1, 1, 9, 1, 1).expand(1, 1, 9, 9, 9)
        for kernel, expected in [(3, 2/3), (5, 1.)]:
            measured = offset_average(ramp, kernel, 0)[0, 0, 4, 4, 4]
            self.assertAlmostEqual(float(measured), expected, places=5)

    def test_moments_do_not_touch_other_side_or_protection(self):
        torch.manual_seed(1); pred = torch.randn(1, 1, 9, 9, 9, requires_grad=True)
        gate = torch.ones_like(pred); gate[:, :, 4:] = -1; gate[:, :, 0] = 0
        loss = same_side_moments(pred, torch.zeros_like(pred), (gate > 0).float(), gate)
        loss.backward()
        self.assertGreater(float(pred.grad[gate > 0].abs().sum()), 0.)
        self.assertEqual(float(pred.grad[gate <= 0].abs().sum()), 0.)

    def test_projected_step_keeps_total_cap_and_protected_values(self):
        base = torch.zeros(1, 1, 3, 3, 3); gate = torch.ones_like(base)
        gate[:, :, 0] = 0; gate[:, :, 1] = -.3
        current = base+.149*gate.abs(); grad = -torch.ones_like(base)
        output = projected_probe(current, base, gate, grad)
        self.assertTrue(torch.equal(output[gate == 0], base[gate == 0]))
        self.assertLessEqual(float((abs(output-base)-.15*gate.abs()).max()), 1e-7)

    def test_added_term_reaches_adapter_and_keeps_background_loss(self):
        torch.manual_seed(2)
        model = GeometryAdapter(torch.nn.Conv3d(2, 1, 3, padding=1))
        f = torch.randn(1, 2, 9, 9, 9); gate = torch.ones(1, 1, 9, 9, 9)
        gate[:, :, 4:] = -1; gate[:, :, 0] = 0
        pred = model(f, gate); target = torch.randn_like(pred).tanh()
        boundary = torch.ones_like(pred); outer = (gate < 0).float()
        old_bg, old_structure = separated_losses(pred, target, outer, boundary, gate)
        new_bg, new_structure = moment_losses(pred, target, outer, boundary, gate)
        self.assertTrue(torch.equal(old_bg, new_bg))
        added = new_structure-old_structure
        self.assertGreater(float(added.detach()), 0.)
        gradients = torch.autograd.grad(added, tuple(model.delta.parameters()))
        self.assertGreater(float(sum(v.abs().sum() for v in gradients)), 0.)
        self.assertTrue(all(torch.isfinite(v).all() for v in gradients))


if __name__ == '__main__': unittest.main()
