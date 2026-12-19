import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from diagnose_outer_diversity_conditioning import core_parameters, pack_gradients, diversity_loss, normalized_direction
from paired_intensity_isolation import IsolatedPairedAdapter


class DirectionTests(unittest.TestCase):
    def test_core_packing_matches_output_directional_derivative(self):
        prior_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        self.addCleanup(torch.set_default_dtype, prior_dtype)
        torch.manual_seed(102); torch.set_num_threads(2)
        model = IsolatedPairedAdapter(torch.nn.Conv3d(2, 1, 3, padding=1))
        with torch.no_grad():
            for p in model.delta.parameters(): p.normal_(0, .01)
        f = torch.randn(1, 2, 5, 6, 7)
        g = torch.ones(1, 1, 5, 6, 7); g[:, :, :1] = 0; g[:, :, 3:] = -.5
        g.transport_normal = torch.zeros(1, 3, 5, 6, 7); g.transport_normal[:, 0] = 1
        params = core_parameters(model)
        loss = model(f, g, purpose='paired').square().mean()+model(f, g, purpose='generated').square().mean()
        packed = pack_gradients(torch.autograd.grad(loss, params), params)
        rng = np.random.default_rng(11); direction = rng.normal(size=packed.shape)
        def unpack(v):
            n = params[0][0].numel()
            pairs = [(torch.as_tensor(v[:2, :n]).reshape_as(params[0]), torch.as_tensor(v[:2, n]))]
            pairs += [(torch.as_tensor(v[j, :n]).reshape_as(params[k]), torch.as_tensor(v[j, n:]).reshape_as(params[k+1])) for j,k in [(2,2),(3,4),(4,6)]]
            return [x for pair in pairs for x in pair]
        native = unpack(direction); snapshot = [p.detach().clone() for p in params]
        estimates = []
        for sign in [1, -1]:
            with torch.no_grad():
                for p, original, delta in zip(params, snapshot, native): p.copy_(original+sign*1e-6*delta)
                estimates.append(float(model(f,g,purpose='paired').square().mean()+model(f,g,purpose='generated').square().mean()))
        finite = (estimates[0]-estimates[1])/2e-6
        self.assertAlmostEqual(float(np.sum(packed*direction)), finite, delta=1e-7)

    def test_diversity_reference_and_moment_normalization(self):
        base0 = torch.tensor([[[[[.2, .4, .7]]]]]); base1 = torch.zeros_like(base0)
        gate = torch.tensor([[[[[1., -1., 0.]]]]])
        self.assertEqual(float(diversity_loss(base0, base1, base0, base1, gate)), 0.)
        scale = torch.tensor(.8, requires_grad=True)
        loss = diversity_loss(scale*base0, base1, base0, base1, gate)
        self.assertLess(float(torch.autograd.grad(loss, scale)[0]), 0.)
        altered = base0.clone(); altered[..., -1] = 99.
        self.assertEqual(float(diversity_loss(altered, base1, base0, base1, gate)), 0.)
        rng = np.random.default_rng(12); gradients = rng.normal(size=(5, 9))
        matrices = [np.diag(np.linspace(.1, 2, 9)) for _ in range(5)]
        moments = [np.diag(np.linspace(.5, 1.5, 9)) for _ in range(5)]
        direction, _ = normalized_direction(gradients, matrices, moments)
        self.assertAlmostEqual(sum(v@m@v for v,m in zip(direction,moments))/5, 1.)
        self.assertLess(float(np.sum(gradients*direction)), 0.)
        with self.assertRaises(ValueError): normalized_direction(np.zeros_like(gradients), matrices, moments)


if __name__ == '__main__': unittest.main()
