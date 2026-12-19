import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
import torch.nn.functional as F
from repair_conditioned_transport_trial import ConditionedInner, conditioned_model, native_state
from repair_branch_transport_trial import BranchTransportAdapter


class ConditionedTransportTests(unittest.TestCase):
    def test_mixed_weight_bias_transform_gradient_chain(self):
        torch.manual_seed(9)
        matrix = torch.randn(4, 4, dtype=torch.float64)*.1+torch.eye(4, dtype=torch.float64)
        head = torch.nn.Conv3d(3, 1, 1).double(); layer = ConditionedInner(head, matrix)
        with torch.no_grad(): layer.theta.normal_(0, .1)
        x = torch.randn(1, 3, 3, 4, 5, dtype=torch.float64)
        weight, bias = layer.native_coefficients(); beta = (matrix@layer.theta).detach().requires_grad_(True)
        direct = F.conv3d(x, beta[:-1].reshape(1, 3, 1, 1, 1), beta[-1:])
        self.assertTrue(torch.equal(direct, layer(x)))
        actual, = torch.autograd.grad(layer(x).square().mean(), [layer.theta])
        native_gradient, = torch.autograd.grad(direct.square().mean(), [beta])
        torch.testing.assert_close(actual, matrix.T@native_gradient, atol=1e-12, rtol=1e-12)
        self.assertFalse(layer.transform.requires_grad)

    def test_native_export_zero_nonzero_and_purpose_isolation(self):
        torch.manual_seed(6)
        matrices = {p: torch.diag(torch.linspace(.3, 2., 676, dtype=torch.float64)) for p in ['paired', 'generated']}
        head = torch.nn.Conv3d(24, 1, 3, padding=1); model = conditioned_model(head, matrices)
        native = BranchTransportAdapter(head); feature = torch.randn(1, 24, 7, 8, 9)
        gate = torch.ones(1, 1, 7, 8, 9); gate[:, :, :2] = 0; gate[:, :, 5:] = -.5
        normal = torch.zeros(1, 3, 7, 8, 9); normal[:, 0] = 1; gate.transport_normal = normal
        base = torch.tanh(model.base(feature))
        for purpose in ['paired', 'generated']: self.assertTrue(torch.equal(model(feature, gate, purpose=purpose), base))
        with torch.no_grad():
            for parameter in model.delta.parameters(): parameter.normal_(0, .01)
        native.delta.load_state_dict(native_state(model))
        for purpose in ['paired', 'generated']:
            result = model(feature, gate, purpose=purpose)
            self.assertTrue(torch.equal(result, native(feature, gate, purpose=purpose)))
            self.assertTrue(torch.equal(result[gate == 0], base[gate == 0]))
            self.assertLessEqual(float((abs(result-base)-.15*gate.abs()).max()), 1e-6)
            other = 'generated' if purpose == 'paired' else 'paired'
            grads = torch.autograd.grad(result.sum(), [model.delta.inner_transport[purpose].theta, model.delta.inner_transport[other].theta], allow_unused=True)
            self.assertIsNotNone(grads[0]); self.assertGreater(float(grads[0].abs().sum()), 0); self.assertIsNone(grads[1])
        self.assertEqual(sum(p.numel() for p in model.delta.parameters()), 3380)
        self.assertEqual(sum(b.numel() for b in model.delta.buffers()), 2*676*676)


if __name__ == '__main__': unittest.main()
