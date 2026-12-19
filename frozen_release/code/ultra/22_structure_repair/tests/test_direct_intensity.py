import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_direct_intensity_trial import DirectIntensityAdapter, conditioned_model, native_state, map_previous_state
from repair_paired_intensity_trial import PairedIntensityAdapter


class DirectIntensityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(61)
        self.head = torch.nn.Conv3d(24, 1, 3, padding=1)
        self.feature = torch.randn(1, 24, 7, 8, 9)
        self.gate = torch.ones(1, 1, 7, 8, 9); self.gate[:, :, :2] = 0; self.gate[:, :, 5:] = -.5
        normal = torch.zeros(1, 3, 7, 8, 9); normal[:, 0] = 1; self.gate.transport_normal = normal

    def test_exact_control_and_equivalent_nonzero_function_capacity(self):
        old = PairedIntensityAdapter(self.head); new = DirectIntensityAdapter(self.head)
        with torch.no_grad():
            for p in old.delta.parameters(): p.normal_(0, .01)
            for p in old.delta.paired_intensity.parameters(): p.zero_()
        source = {key: value.clone() for key, value in old.delta.state_dict().items()}
        new.delta.load_state_dict(map_previous_state(source))
        for purpose in ['paired', 'generated']:
            self.assertTrue(torch.equal(old(self.feature, self.gate, purpose=purpose), new(self.feature, self.gate, purpose=purpose)))
        with torch.no_grad():
            for p in old.delta.paired_intensity.parameters(): p.normal_(0, .01)
        new.delta.load_state_dict(map_previous_state(old.delta.state_dict()))
        for purpose in ['paired', 'generated']:
            torch.testing.assert_close(old(self.feature, self.gate, purpose=purpose), new(self.feature, self.gate, purpose=purpose), rtol=0, atol=2e-6)
        self.assertEqual(sum(p.numel() for p in old.delta.parameters()), sum(p.numel() for p in new.delta.parameters()))

    def test_direct_intensity_excludes_opposite_output_and_gradient(self):
        model = DirectIntensityAdapter(self.head)
        with torch.no_grad():
            for p in model.delta.parameters(): p.normal_(0, .005)
        for purpose in ['paired', 'generated']:
            other = 'generated' if purpose == 'paired' else 'paired'
            before = model(self.feature, self.gate, purpose=purpose)
            opposite = model(self.feature, self.gate, purpose=other)
            bias = model.delta.intensity.inner[purpose].bias
            with torch.no_grad(): bias.add_(.2)
            changed = model(self.feature, self.gate, purpose=purpose)
            self.assertTrue(torch.equal(opposite, model(self.feature, self.gate, purpose=other)))
            self.assertTrue(torch.equal(changed[self.gate <= 0], before[self.gate <= 0]))
            self.assertFalse(torch.equal(changed, before))
            named = list(model.delta.intensity.named_parameters())
            grads = torch.autograd.grad(changed.sum(), [p for _, p in named], allow_unused=True)
            for (name, _), grad in zip(named, grads):
                if name.startswith('inner.'+other+'.'): self.assertIsNone(grad)
                else:
                    self.assertIsNotNone(grad); self.assertGreater(float(grad.abs().sum()), 0)
        with self.assertRaises(TypeError): model(self.feature, self.gate)
        with self.assertRaises(ValueError): model(self.feature, self.gate, purpose='invalid')

    def test_conditioned_native_fold_zero_identity_and_cumulative_cap(self):
        transforms = {p: torch.diag(torch.linspace(.4, 2., 676, dtype=torch.float64)) for p in ['paired', 'generated']}
        model = conditioned_model(self.head, transforms); native = DirectIntensityAdapter(self.head)
        self.assertEqual(sum(p.numel() for p in model.delta.parameters()), 4056)
        self.assertEqual(sum(b.numel() for b in model.delta.buffers()), 2*676*676)
        self.assertTrue(all(torch.count_nonzero(p) == 0 for p in model.delta.parameters()))
        base = torch.tanh(model.base(self.feature))
        for purpose in ['paired', 'generated']:
            self.assertTrue(torch.equal(model(self.feature, self.gate, purpose=purpose), base))
        with torch.no_grad():
            for p in model.delta.parameters(): p.normal_(0, .01)
        native.delta.load_state_dict(native_state(model))
        for purpose in ['paired', 'generated']:
            output = model(self.feature, self.gate, purpose=purpose)
            self.assertTrue(torch.equal(output, native(self.feature, self.gate, purpose=purpose)))
            self.assertTrue(torch.equal(output[self.gate == 0], base[self.gate == 0]))
            self.assertLessEqual(float((abs(output-base)-.15*self.gate.abs()).max()), 1e-6)
            other = 'generated' if purpose == 'paired' else 'paired'
            gradients = torch.autograd.grad(output.sum(), [model.delta.inner_transport[purpose].theta, model.delta.inner_transport[other].theta], allow_unused=True)
            self.assertIsNotNone(gradients[0]); self.assertGreater(float(gradients[0].abs().sum()), 0); self.assertIsNone(gradients[1])


if __name__ == '__main__': unittest.main()
