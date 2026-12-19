import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_transport_objective import vector_comparison, shifted_output
from repair_transport_trial import TransportAdapter


class ObjectiveTests(unittest.TestCase):
    def test_signed_alignment(self):
        v = torch.tensor([1., -2., 0.]); mask = torch.ones(3, dtype=torch.bool)
        self.assertAlmostEqual(vector_comparison(v, v, mask)['cosine'], 1.)
        self.assertAlmostEqual(vector_comparison(-v, v, mask)['cosine'], -1.)
        self.assertEqual(vector_comparison(-v, v, mask)['opposed_product_mass_fraction'], 1.)
        self.assertEqual(vector_comparison(v*0, v, mask)['cosine'], 0.)

    def test_finite_difference_matches_nonzero_autograd_and_removes_hook(self):
        head = torch.nn.Conv3d(1, 1, 1)
        with torch.no_grad(): head.weight.fill_(1); head.bias.zero_()
        model = TransportAdapter(head)
        with torch.no_grad(): model.delta.transport.bias.fill_(.2)
        base = torch.linspace(-.3, .3, 9)[None, None, None, None].expand(1, 1, 6, 7, 9).clone()
        feature = torch.atanh(base); gate = torch.ones_like(base); gate[:, :, :2] = 0
        gate.transport_normal = torch.zeros(1, 3, 6, 7, 9); gate.transport_normal[:, 2] = 1
        out = model(feature, gate)
        central = (shifted_output(model, feature, gate, .001)-shifted_output(model, feature, gate, -.001))/.002
        captured = []; handle = model.delta.transport.register_forward_hook(lambda m, a, output: captured.append(output))
        pred = model(feature, gate); handle.remove()
        grad = torch.autograd.grad(pred.sum(), captured[0])[0][:, :1]
        torch.testing.assert_close(central[:, :, 2:, :, 1:-1], grad[:, :, 2:, :, 1:-1], atol=4e-5, rtol=1e-3)
        self.assertTrue(torch.equal(model(feature, gate), out))
        self.assertTrue(torch.equal(central[gate == 0], torch.zeros_like(central[gate == 0])))


if __name__ == '__main__': unittest.main()
