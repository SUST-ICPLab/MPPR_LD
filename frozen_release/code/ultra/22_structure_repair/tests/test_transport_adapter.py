import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_transport_trial import TransportAdapter,PARAMETERS

class TransportAdapterTests(unittest.TestCase):
    def test_known_subvoxel_shift_on_noncubic_ramp(self):
        head=torch.nn.Conv3d(1,1,1)
        with torch.no_grad():head.weight.fill_(1);head.bias.zero_()
        model=TransportAdapter(head)
        for axis,shape in enumerate([(7,8,9)]*3):
            coords=torch.arange(shape[axis],dtype=torch.float32)
            view=[1,1,1,1,1];view[axis+2]=shape[axis]
            base=(-.4+coords*.08).reshape(view).expand(1,1,*shape).clone()
            feature=torch.atanh(base);gate=torch.ones_like(base)
            gate.transport_normal=torch.zeros(1,3,*shape);gate.transport_normal[:,axis]=1
            with torch.no_grad():model.delta.transport.bias.fill_(float(torch.atanh(torch.tensor(.25))))
            out=model(feature,gate)
            expected=base+.15*torch.tanh(torch.tensor(.02/.15))
            torch.testing.assert_close(out[:,:,1:-1,1:-1,1:-1],expected[:,:,1:-1,1:-1,1:-1],atol=2e-7,rtol=0)

    def test_identity_control_mapping_and_gradient_protection(self):
        torch.manual_seed(4)
        m=TransportAdapter(torch.nn.Conv3d(24,1,3,padding=1))
        f=torch.randn(1,24,7,8,9);g=torch.ones(1,1,7,8,9);g[:,:,:2]=0;g[:,:,5:]=-.5
        g.transport_normal=torch.zeros(1,3,7,8,9);g.transport_normal[:,0]=1
        base=torch.tanh(m.base(f));self.assertTrue(torch.equal(m(f,g),base))
        self.assertEqual(sum(p.numel() for p in m.delta.parameters()),PARAMETERS)
        with torch.no_grad():m.delta.intensity.weight.normal_(0,.001)
        raw=m.delta.intensity(torch.cat([f,g],1));raw=torch.where(g>0,raw[:,:1],raw[:,1:2])
        expected=torch.where(g!=0,(base+g.abs()*.15*torch.tanh(raw/.15)).clamp(-1,1),base)
        self.assertTrue(torch.equal(m(f,g),expected))
        optimizer=torch.optim.SGD(m.delta.parameters(),lr=.1)
        optimizer.zero_grad();pred=m(f,g);(pred-.2).square().mean().backward()
        self.assertGreater(float(m.delta.transport.weight.grad.abs().sum()),0.)
        optimizer.step();out=m(f,g)
        self.assertTrue(torch.equal(out[g==0],base[g==0]))
        self.assertLessEqual(float((abs(out-base)-.15*g.abs()).max()),1e-6)
        self.assertTrue(all(p.grad is None for p in m.base.parameters()))

if __name__=='__main__':unittest.main()
