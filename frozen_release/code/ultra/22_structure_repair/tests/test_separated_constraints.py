"""Verify loss cannot compensate between opposite sides or protected regions."""
import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_separated_trial import same_side_structure


class SeparatedConstraints(unittest.TestCase):
    def test_constant_side_error_is_normalized_independently_at_the_interface(self):
        pred = torch.full((1, 1, 9, 9, 9), -.2); pred[:, :, :4] = .1
        gate = torch.ones_like(pred); gate[:, :, 4:] = -1
        loss = same_side_structure(pred, torch.zeros_like(pred), torch.ones_like(pred), gate)
        self.assertAlmostEqual(float(loss), (.1*4+.2*5)/9, places=6)

    def test_inner_center_loss_has_no_gradient_on_outer_or_protected_voxels(self):
        pred = torch.full((1, 1, 9, 9, 9), .2, requires_grad=True)
        gate = torch.ones_like(pred); gate[:, :, 4:] = -1; gate[:, :, 0] = 0
        boundary = (gate > 0).float()
        loss = same_side_structure(pred, torch.zeros_like(pred), boundary, gate)
        loss.backward()
        self.assertGreater(float(pred.grad[gate > 0].abs().sum()), 0.)
        self.assertEqual(float(pred.grad[gate <= 0].abs().sum()), 0.)

    def test_identical_target_is_zero_even_with_an_empty_side(self):
        pred = torch.randn(1, 1, 9, 9, 9)
        loss = same_side_structure(pred, pred, torch.ones_like(pred), torch.ones_like(pred))
        self.assertEqual(float(loss), 0.)


if __name__ == '__main__': unittest.main()
