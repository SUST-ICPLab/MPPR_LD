import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_paired_intensity_coupling import recombine_states
from repair_paired_intensity_trial import PairedIntensityAdapter
from repair_branch_transport_trial import BranchTransportAdapter


class CouplingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(52)
        self.head = torch.nn.Conv3d(24, 1, 3, padding=1)
        self.old = BranchTransportAdapter(self.head); self.new = PairedIntensityAdapter(self.head)
        with torch.no_grad():
            for model in [self.old, self.new]:
                for p in model.delta.parameters(): p.normal_(0, .01)

    def test_only_named_tensors_replaced_without_source_mutation(self):
        a = self.old.delta.state_dict(); b = self.new.delta.state_dict()
        ac = {k: v.clone() for k, v in a.items()}; bc = {k: v.clone() for k, v in b.items()}
        states = recombine_states(a, b)
        for key in b:
            if key.startswith('paired_intensity.'):
                self.assertEqual(torch.count_nonzero(states['extra_zero14'][key]), 0)
                self.assertTrue(torch.equal(states['extra14_on13'][key], b[key]))
            else:
                self.assertTrue(torch.equal(states['extra_zero14'][key], b[key]))
                self.assertTrue(torch.equal(states['extra14_on13'][key], a[key]))
            intensity_donor = a if key.startswith('intensity.') else b
            transport_donor = a if key.startswith(('inner_transport.', 'outer_transport.')) else b
            self.assertTrue(torch.equal(states['shared_intensity13'][key], intensity_donor[key]))
            self.assertTrue(torch.equal(states['transport13'][key], transport_donor[key]))
        self.assertTrue(all(torch.equal(a[k], v) for k, v in ac.items()))
        self.assertTrue(all(torch.equal(b[k], v) for k, v in bc.items()))
        states['trial14']['intensity.bias'].zero_()
        self.assertTrue(torch.equal(b['intensity.bias'], bc['intensity.bias']))

    def test_extra_only_probes_preserve_generated_and_opposite_side(self):
        feature = torch.randn(1, 24, 7, 8, 9); gate = torch.ones(1, 1, 7, 8, 9)
        gate[:, :, :2] = 0; gate[:, :, 5:] = -.5
        normal = torch.zeros(1, 3, 7, 8, 9); normal[:, 0] = 1; gate.transport_normal = normal
        models = {}
        for name, state in recombine_states(self.old.delta.state_dict(), self.new.delta.state_dict()).items():
            models[name] = PairedIntensityAdapter(self.head); models[name].delta.load_state_dict(state)
        for purpose in ['paired', 'generated']:
            output = {name: model(feature, gate, purpose=purpose) for name, model in models.items()}
            for name, anchor in [('extra_zero14', 'trial14'), ('extra14_on13', 'trial13')]:
                self.assertTrue(torch.equal(output[name][gate <= 0], output[anchor][gate <= 0]))
                if purpose == 'generated': self.assertTrue(torch.equal(output[name], output[anchor]))
                else: self.assertFalse(torch.equal(output[name], output[anchor]))


if __name__ == '__main__': unittest.main()
