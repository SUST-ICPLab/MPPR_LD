import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
import conditioned_outer_core as candidate


class OuterCoordinatesTests(unittest.TestCase):
    def test_native_fold_protection_and_private_gradient_exclusion(self):
        torch.manual_seed(19); torch.set_num_threads(2)
        head = torch.nn.Conv3d(24, 1, 3, padding=1)
        matrix = torch.diag(torch.linspace(.2, 1.5, 676, dtype=torch.float64))
        model = candidate.conditioned_model(head, {'paired': matrix, 'generated': matrix}, matrix, matrix)
        self.assertEqual(sum(p.numel() for p in model.delta.parameters()), 4056)
        self.assertFalse(any(torch.count_nonzero(p) for p in model.delta.parameters()))
        f = torch.randn(1, 24, 7, 8, 9); gate = torch.ones(1, 1, 7, 8, 9)
        gate[:, :, :1] = 0; gate[:, :, 4:] = -.5
        gate.transport_normal = torch.zeros(1, 3, 7, 8, 9); gate.transport_normal[:, 0] = 1
        baseline = torch.tanh(model.base(f)).detach()
        for purpose in ['paired','generated']: self.assertTrue(torch.equal(model(f,gate,purpose=purpose), baseline))
        with torch.no_grad():
            for p in model.delta.parameters(): p.normal_(0, .01)
        native = candidate.NativeAdapter(head); native.delta.load_state_dict(candidate.native_state(model))
        for purpose in ['paired','generated']:
            pred = model(f,gate,purpose=purpose)
            self.assertTrue(torch.equal(pred, native(f,gate,purpose=purpose)))
            self.assertTrue(torch.equal(pred[gate==0], baseline[gate==0]))
            self.assertLessEqual(float((abs(pred-baseline)-.15*abs(gate)).max()), 1e-6)
        core, residual = model.parameter_blocks()
        pred = model.paired_training_prediction(f,gate)
        self.assertTrue(torch.equal(pred,model(f,gate,purpose='paired')))
        gradients = torch.autograd.grad(pred.square().mean(),core+residual,allow_unused=True)
        self.assertTrue(all(x is None for x in gradients[:len(core)]))
        self.assertTrue(all(x is not None and torch.isfinite(x).all() and x.abs().sum()>0 for x in gradients[len(core):]))
        generated = model(f,gate,purpose='generated')
        gradients = torch.autograd.grad(generated.square().mean(),core+residual,allow_unused=True)
        self.assertTrue(all(x is None for x in gradients[len(core):]))


if __name__ == '__main__': unittest.main()
