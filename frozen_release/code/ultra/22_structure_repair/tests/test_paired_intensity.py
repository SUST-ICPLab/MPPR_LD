import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_paired_intensity_trial import PairedIntensityAdapter, map_previous_state, conditioned_model, native_state
from repair_branch_transport_trial import BranchTransportAdapter


class PairedIntensityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(41)
        self.head = torch.nn.Conv3d(24, 1, 3, padding=1)
        self.feature = torch.randn(1, 24, 7, 8, 9)
        self.gate = torch.ones(1, 1, 7, 8, 9)
        self.gate[:, :, :2] = 0; self.gate[:, :, 5:] = -.5
        normal = torch.zeros(1, 3, 7, 8, 9); normal[:, 0] = 1
        self.gate.transport_normal = normal

    def test_mapping_nonzero13_and_extra_head_isolation(self):
        old = BranchTransportAdapter(self.head); new = PairedIntensityAdapter(self.head)
        with torch.no_grad():
            for p in old.delta.parameters(): p.normal_(0, .01)
        new.delta.load_state_dict(map_previous_state(old.delta.state_dict()))
        for purpose in ['paired', 'generated']:
            self.assertTrue(torch.equal(old(self.feature, self.gate, purpose=purpose), new(self.feature, self.gate, purpose=purpose)))
        with torch.no_grad(): new.delta.paired_intensity.bias.fill_(.2)
        pair = new(self.feature, self.gate, purpose='paired')
        before = old(self.feature, self.gate, purpose='paired')
        self.assertTrue(torch.equal(pair[self.gate <= 0], before[self.gate <= 0]))
        self.assertFalse(torch.equal(pair[self.gate > 0], before[self.gate > 0]))
        gen = new(self.feature, self.gate, purpose='generated')
        self.assertTrue(torch.equal(gen, old(self.feature, self.gate, purpose='generated')))
        extra = tuple(new.delta.paired_intensity.parameters())
        self.assertTrue(all(g is None for g in torch.autograd.grad(gen.sum(), extra, allow_unused=True)))
        self.assertTrue(all(g is not None and g.abs().sum() > 0 for g in torch.autograd.grad(pair.sum(), extra)))
        with self.assertRaises(TypeError): new(self.feature, self.gate)
        with self.assertRaises(ValueError): new(self.feature, self.gate, purpose='unknown')

    def test_single_cumulative_cap_not_stacked(self):
        model = PairedIntensityAdapter(self.head)
        with torch.no_grad():
            model.delta.intensity.bias[0] = .11
            model.delta.paired_intensity.bias.fill_(.09)
        base = torch.tanh(model.base(self.feature))
        # Zero transport makes the independent closed form exactly applicable.
        raw = torch.where(self.gate > 0, torch.full_like(self.gate, .2), torch.zeros_like(self.gate))
        expected = (base+self.gate.abs()*.15*torch.tanh(raw/.15)).clamp(-1, 1)
        actual = model(self.feature, self.gate, purpose='paired')
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0)
        self.assertLessEqual(float((abs(actual-base)-.15*self.gate.abs()).max()), 1e-6)
        self.assertTrue(torch.equal(actual[self.gate == 0], base[self.gate == 0]))

    def test_conditioned_fold_zero_nonzero_and_gradients(self):
        matrices = {p: torch.diag(torch.linspace(.3, 2., 676, dtype=torch.float64)) for p in ['paired', 'generated']}
        model = conditioned_model(self.head, matrices); native = PairedIntensityAdapter(self.head)
        self.assertTrue(all(torch.count_nonzero(p) == 0 for p in model.delta.parameters()))
        self.assertEqual(sum(p.numel() for p in model.delta.parameters()), 4056)
        self.assertEqual(sum(b.numel() for b in model.delta.buffers()), 2*676*676)
        base = torch.tanh(model.base(self.feature))
        for purpose in ['paired', 'generated']:
            self.assertTrue(torch.equal(model(self.feature, self.gate, purpose=purpose), base))
        with torch.no_grad():
            for p in model.delta.parameters(): p.normal_(0, .01)
        native.delta.load_state_dict(native_state(model))
        for purpose in ['paired', 'generated']:
            result = model(self.feature, self.gate, purpose=purpose)
            self.assertTrue(torch.equal(result, native(self.feature, self.gate, purpose=purpose)))
            self.assertTrue(torch.equal(result[self.gate == 0], base[self.gate == 0]))
            self.assertLessEqual(float((abs(result-base)-.15*self.gate.abs()).max()), 1e-6)
            other = 'generated' if purpose == 'paired' else 'paired'
            grads = torch.autograd.grad(result.sum(), [model.delta.inner_transport[purpose].theta, model.delta.inner_transport[other].theta], allow_unused=True)
            self.assertIsNotNone(grads[0]); self.assertGreater(float(grads[0].abs().sum()), 0); self.assertIsNone(grads[1])


if __name__ == '__main__': unittest.main()
