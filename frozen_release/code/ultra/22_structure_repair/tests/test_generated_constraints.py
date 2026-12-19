"""Contracts for generated-branch coarse supervision and hard protection."""
import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_generated_trial import generated_losses, local_average
from repair_geometry_trial import GeometryAdapter


class GeneratedConstraints(unittest.TestCase):
    def test_identical_images_have_zero_loss_and_constant_edges_are_unbiased(self):
        target = torch.full((1, 1, 9, 9, 9), .3)
        mask = torch.ones_like(target)
        for kernel in (3, 5):
            torch.testing.assert_close(local_average(target, kernel), target)
        terms = generated_losses(target, target, mask, mask, mask)
        self.assertEqual(sum(float(v) for v in terms), 0.)

    def test_high_frequency_error_is_attenuated_and_outer_loss_is_local(self):
        x = torch.arange(13)
        checker = ((x[:, None, None]+x[None, :, None]+x[None, None, :]) % 2).float()*2-1
        pred = checker[None, None]*.1; target = torch.zeros_like(pred)
        mask = torch.zeros_like(pred); mask[:, :, 5:8, 5:8, 5:8] = 1
        background, structure = generated_losses(pred, target, torch.zeros_like(mask), mask, mask)
        self.assertEqual(float(background), 0.)
        self.assertGreater(float(structure), 0.)
        self.assertLess(float(structure), .01)

    def test_gradient_update_cannot_change_protected_outputs(self):
        torch.manual_seed(20260920)
        model = GeometryAdapter(torch.nn.Conv3d(2, 1, 3, padding=1))
        feature = torch.randn(1, 2, 11, 11, 11)
        gate = torch.zeros(1, 1, 11, 11, 11)
        gate[:, :, 2:9, 2:9, 2:9] = 1; gate[:, :, 4:7, 4:7, 4:7] = 0
        before = model(feature, gate).detach()
        target = (before+.1).clamp(-1, 1)
        optimizer = torch.optim.SGD(model.delta.parameters(), lr=.01)
        bg, coarse = generated_losses(model(feature, gate), target, (gate > 0).float(), (gate > 0).float(), gate)
        (bg+coarse).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.delta.parameters()))
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))
        optimizer.step(); after = model(feature, gate).detach()
        self.assertTrue(torch.equal(before[gate == 0], after[gate == 0]))
        self.assertGreater(float(abs(after-before).max()), 0.)
        self.assertLessEqual(float((abs(after-before)-.15*gate.abs()).max()), 1e-6)


if __name__ == '__main__': unittest.main()
