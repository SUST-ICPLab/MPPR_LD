import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_transport_trial import TransportAdapter
from repair_supervised_transport_trial import normal_derivative, displacement_target, displacement_loss


class SupervisedTransportTests(unittest.TestCase):
    def test_noncubic_axis_derivative_and_opposite_labels(self):
        for axis, size in enumerate([6, 7, 8]):
            view = [1, 1, 1, 1, 1]; view[axis+2] = size
            base = (torch.arange(size)*.08-.3).view(view).expand(1, 1, 6, 7, 8).clone()
            normal = torch.zeros(1, 3, 6, 7, 8); normal[:, axis] = 1
            derivative = normal_derivative(base, normal)
            torch.testing.assert_close(derivative[:, :, 1:-1, 1:-1, 1:-1], torch.full((1, 1, 4, 5, 6), .08), rtol=0, atol=2e-7)
            positive = displacement_target(base, base+.04, derivative)
            negative = displacement_target(base, base-.04, derivative)
            self.assertTrue((positive > 0).all()); self.assertTrue((negative < 0).all())
            torch.testing.assert_close(positive, -negative, atol=3e-7, rtol=0)
        zero = torch.zeros_like(base)
        self.assertTrue(torch.equal(displacement_target(base, base+1, zero), zero))

    def test_only_transport_receives_gradient_and_protected_targets_irrelevant(self):
        head = torch.nn.Conv3d(1, 1, 1)
        with torch.no_grad(): head.weight.fill_(1); head.bias.zero_()
        model = TransportAdapter(head)
        base = torch.linspace(-.3, .3, 8)[None, None, None, None].expand(1, 1, 6, 7, 8).clone()
        feature = torch.atanh(base); gate = torch.ones_like(base); gate[:, :, :2] = 0; gate[:, :, 4:] = -.5
        gate.transport_normal = torch.zeros(1, 3, 6, 7, 8); gate.transport_normal[:, 2] = 1
        boundary = torch.ones_like(base); target = base+.03
        loss = displacement_loss(model, feature, gate, target, boundary)
        altered = target.clone(); altered[gate == 0] = -1
        self.assertTrue(torch.equal(loss, displacement_loss(model, feature, gate, altered, boundary)))
        loss.backward()
        self.assertGreater(float(model.delta.transport.weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in model.delta.intensity.parameters()))
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))
        self.assertEqual(float(displacement_loss(model, feature, gate, target, boundary*0)), 0)


if __name__ == '__main__': unittest.main()
