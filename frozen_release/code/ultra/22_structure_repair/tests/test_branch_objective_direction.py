import copy
import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_branch_transport_trial import BranchTransportAdapter
from diagnose_branch_objective import direction_summary


class BranchObjectiveDirectionTests(unittest.TestCase):
    def test_direction_sign_zero_and_shape_guard(self):
        p = torch.tensor([1., 2.], dtype=torch.float64, requires_grad=True)
        gradient, = torch.autograd.grad((p*p).sum(), [p])
        toward_zero = direction_summary([gradient], [-p])
        self.assertEqual(toward_zero['derivative'], -10.)
        self.assertAlmostEqual(toward_zero['cosine'], -1.)
        self.assertEqual(direction_summary([gradient], [p])['derivative'], 10.)
        self.assertEqual(direction_summary([gradient*0], [p])['cosine_defined'], 0.)
        with self.assertRaises(ValueError): direction_summary([gradient], [torch.zeros(3)])

    def test_native_tanh_warp_direction_matches_finite_difference(self):
        # Native grid uses the torch default floating dtype; match it for this
        # double-precision finite-difference test, then restore the process state.
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        self.addCleanup(torch.set_default_dtype, old_dtype)
        torch.manual_seed(81)
        model = BranchTransportAdapter(torch.nn.Conv3d(24, 1, 3, padding=1)).double()
        with torch.no_grad():
            for p in model.delta.parameters(): p.normal_(0, .02)
        feature = torch.randn(1, 24, 7, 8, 9, dtype=torch.float64)
        gate = torch.ones(1, 1, 7, 8, 9, dtype=torch.float64)
        gate[:, :, :2] = 0; gate[:, :, 5:] = -.5
        normal = torch.zeros(1, 3, 7, 8, 9, dtype=torch.float64); normal[:, 0] = 1
        gate.transport_normal = normal
        for purpose in ['paired', 'generated']:
            parameters = tuple(model.delta.inner_transport[purpose].parameters())
            direction = tuple(torch.randn_like(p)*.03 for p in parameters)
            loss = model(feature, gate, purpose=purpose).square().mean()
            gradient = torch.autograd.grad(loss, parameters)
            analytic = direction_summary(gradient, direction)['derivative']
            values = []
            for sign in [-1, 1]:
                shifted = copy.deepcopy(model)
                with torch.no_grad():
                    for p, d in zip(shifted.delta.inner_transport[purpose].parameters(), direction):
                        p.add_(sign*1e-5*d)
                    values.append(float(shifted(feature, gate, purpose=purpose).square().mean()))
            finite = (values[1]-values[0])/2e-5
            self.assertGreater(abs(analytic), 1e-9)
            self.assertAlmostEqual(analytic, finite, delta=1e-5*abs(analytic)+1e-10)


if __name__ == '__main__': unittest.main()
