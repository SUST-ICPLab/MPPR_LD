"""Nonlinear expressivity, initial parity, gradient reachability and protection."""
import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_nonlinear_trial import NonlinearAdapter, NonlinearDelta, PARAMETERS


class NonlinearContracts(unittest.TestCase):
    def test_initial_identity_and_parameter_count(self):
        model=NonlinearAdapter(torch.nn.Conv3d(24,1,3,padding=1))
        feature=torch.randn(1,24,7,7,7); gate=torch.ones(1,1,7,7,7)
        self.assertEqual(sum(p.numel() for p in model.delta.parameters()),PARAMETERS)
        self.assertTrue(torch.equal(model(feature,gate),torch.tanh(model.base(feature))))

    def test_control_mapping_and_update_preserve_protected_region(self):
        torch.manual_seed(29); model=NonlinearAdapter(torch.nn.Conv3d(2,1,3,padding=1))
        feature=torch.randn(1,2,9,9,9); gate=torch.ones(1,1,9,9,9)
        gate[:,:,5:]=-1; gate[:,:,:2]=0
        before=model(feature,gate).detach(); optim=torch.optim.SGD(model.delta.parameters(),lr=.05)
        hidden_before=model.delta.hidden.weight.detach().clone()
        for _ in range(2):
            optim.zero_grad(); pred=model(feature,gate)
            (pred[gate!=0]-.2).square().mean().backward(); optim.step()
        after=model(feature,gate).detach()
        self.assertTrue(torch.equal(before[gate==0],after[gate==0]))
        self.assertLessEqual(float((abs(after-before)-.15*gate.abs()).max()),1e-6)
        self.assertFalse(torch.equal(hidden_before,model.delta.hidden.weight))
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))

    def test_raw_predictor_can_represent_curvature_and_zero_output_embeds_linear_control(self):
        delta=NonlinearDelta(1,1,0)
        with torch.no_grad():
            delta.hidden.weight.zero_();delta.hidden.bias.zero_();delta.hidden.weight[0,0]=1
            delta.output.weight.zero_();delta.output.weight[0,0]=1
        x=torch.tensor([-1.,0.,1.]).reshape(3,1,1,1,1)
        y=delta(x)[:,0,0,0,0]
        self.assertGreater(float(abs(y[0]-2*y[1]+y[2])),.1)
        with torch.no_grad():delta.output.weight.zero_();delta.linear.weight.fill_(.1);delta.linear.bias.fill_(.03)
        torch.testing.assert_close(delta(x),delta.linear(x),rtol=0,atol=0)


if __name__=='__main__':unittest.main()
