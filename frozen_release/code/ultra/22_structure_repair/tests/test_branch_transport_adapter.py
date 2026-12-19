import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_transport_trial import TransportAdapter
from repair_branch_transport_trial import BranchTransportAdapter, PARAMETERS, map_shared_state, displacement_loss


class BranchTransportTests(unittest.TestCase):
    def inputs(self):
        torch.manual_seed(17)
        head = torch.nn.Conv3d(24, 1, 3, padding=1)
        feature = torch.randn(1, 24, 7, 8, 9)
        gate = torch.ones(1, 1, 7, 8, 9); gate[:, :, :2] = 0; gate[:, :, 5:] = -.5
        gate.transport_normal = torch.zeros(1, 3, 7, 8, 9); gate.transport_normal[:, 0] = 1
        return head, feature, gate

    def test_zero_and_nonzero_shared_mapping_both_purposes(self):
        head, f, g = self.inputs(); old = TransportAdapter(head); model = BranchTransportAdapter(head)
        self.assertEqual(sum(p.numel() for p in model.delta.parameters()), PARAMETERS)
        baseline = torch.tanh(model.base(f))
        for purpose in ['paired', 'generated']:
            self.assertTrue(torch.equal(model(f, g, purpose=purpose), baseline))
        with torch.no_grad():
            for parameter in old.delta.parameters(): parameter.normal_(0, .01)
        model.delta.load_state_dict(map_shared_state(old.delta.state_dict()))
        for purpose in ['paired', 'generated']:
            torch.testing.assert_close(model(f, g, purpose=purpose), old(f, g), atol=2e-7, rtol=0)
        with self.assertRaises(TypeError): model(f, g)
        with self.assertRaises(ValueError): model(f, g, purpose='test')

    def test_selective_inner_edit_and_cumulative_protection(self):
        head, f, g = self.inputs(); model = BranchTransportAdapter(head)
        with torch.no_grad():
            model.delta.intensity.weight.normal_(0, .01)
            model.delta.outer_transport.bias.fill_(.3)
            model.delta.inner_transport['paired'].bias.fill_(.7)
            model.delta.inner_transport['generated'].bias.fill_(-.7)
        paired = model(f, g, purpose='paired'); gen = model(f, g, purpose='generated')
        self.assertTrue(torch.equal(paired[g <= 0], gen[g <= 0]))
        self.assertGreater(float(abs(paired-gen)[g > 0].max()), 0)
        baseline = torch.tanh(model.base(f))
        for output in [paired, gen]:
            self.assertTrue(torch.equal(output[g == 0], baseline[g == 0]))
            self.assertLessEqual(float((abs(output-baseline)-.15*g.abs()).max()), 1e-6)

    def test_supervision_and_forward_reach_only_selected_inner_head(self):
        head, f, g = self.inputs(); model = BranchTransportAdapter(head)
        target = torch.zeros_like(g); boundary = (g != 0).float()
        for purpose, other in [('paired', 'generated'), ('generated', 'paired')]:
            for objective in ['forward', 'supervision']:
                model.zero_grad(set_to_none=True)
                if objective == 'forward': loss = (model(f, g, purpose=purpose)-target).square().mean()
                else: loss = displacement_loss(model, f, g, target, boundary, purpose=purpose)
                loss.backward()
                self.assertGreater(float(model.delta.inner_transport[purpose].weight.grad.abs().sum()), 0)
                self.assertGreater(float(model.delta.outer_transport.weight.grad.abs().sum()), 0)
                self.assertIsNone(model.delta.inner_transport[other].weight.grad)
                self.assertTrue(all(p.grad is None for p in model.base.parameters()))


if __name__ == '__main__': unittest.main()
