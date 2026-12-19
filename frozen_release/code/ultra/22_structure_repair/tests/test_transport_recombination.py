import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import torch
from repair_transport_trial import TransportAdapter
from diagnose_transport_recombination import mean_displacement_raw, decode_mean_displacement


class RecombinationTests(unittest.TestCase):
    def test_side_means_and_hook_cleanup(self):
        torch.manual_seed(23)
        raw = torch.randn(1, 2, 6, 7, 8)
        gate = torch.ones(1, 1, 6, 7, 8)
        gate[:, :, :2] = 0; gate[:, :, 4:] = -.5
        before = raw.clone(); mean = mean_displacement_raw(raw, gate)
        self.assertTrue(torch.equal(raw, before))
        for channel, mask in [(0, gate > 0), (1, gate < 0)]:
            expected = raw[:, channel:channel+1][mask].tanh().mean()
            torch.testing.assert_close(mean[:, channel:channel+1][mask].tanh(), expected.expand_as(mean[:, channel:channel+1][mask]))
        model = TransportAdapter(torch.nn.Conv3d(2, 1, 3, padding=1))
        with torch.no_grad(): model.delta.transport.weight.normal_(0, .03)
        feature = torch.randn(1, 2, 6, 7, 8)
        gate.transport_normal = torch.zeros(1, 3, 6, 7, 8); gate.transport_normal[:, 0] = 1
        full = model(feature, gate); changed = decode_mean_displacement(model, feature, gate)
        base = torch.tanh(model.base(feature))
        self.assertTrue(torch.equal(model(feature, gate), full))
        self.assertGreater(float((full-changed).abs().max()), 0)
        self.assertTrue(torch.equal(changed[gate == 0], base[gate == 0]))
        self.assertLessEqual(float((abs(changed-base)-.15*gate.abs()).max()), 1e-6)


if __name__ == '__main__':
    unittest.main()
