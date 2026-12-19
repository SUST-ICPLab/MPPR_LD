import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import torch
from repair_transport_trial import TransportAdapter
from diagnose_transport_branch import remove_branch


class TransportBranchTests(unittest.TestCase):
    def test_ablation_isolated_and_full_model_unchanged(self):
        torch.manual_seed(17)
        model = TransportAdapter(torch.nn.Conv3d(2, 1, 3, padding=1))
        with torch.no_grad():
            for parameter in model.delta.parameters():
                parameter.normal_(0, .01)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        f = torch.randn(1, 2, 6, 7, 8)
        g = torch.ones(1, 1, 6, 7, 8)
        g[:, :, :2] = 0
        g[:, :, 4:] = -.5
        g.transport_normal = torch.zeros(1, 3, 6, 7, 8)
        g.transport_normal[:, 1] = 1
        full = model(f, g)
        intensity = remove_branch(model, 'transport')
        displacement = remove_branch(model, 'intensity')
        base = torch.tanh(model.base(f))
        raw = model.delta.intensity(torch.cat([f, g], 1))
        raw = torch.where(g > 0, raw[:, :1], raw[:, 1:2])
        expected = torch.where(g != 0, (base + g.abs() * .15 * torch.tanh(raw / .15)).clamp(-1, 1), base)
        self.assertTrue(torch.equal(intensity(f, g), expected))
        self.assertTrue(torch.equal(remove_branch(intensity, 'intensity')(f, g), base))
        for branch in [intensity, displacement]:
            out = branch(f, g)
            self.assertTrue(torch.equal(out[g == 0], base[g == 0]))
            self.assertLessEqual(float((abs(out - base) - .15 * g.abs()).max()), 1e-6)
        self.assertGreater(float((displacement(f, g) - base).abs().max()), 0)
        self.assertTrue(torch.equal(model(f, g), full))
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in state.items()))


if __name__ == '__main__':
    unittest.main()
