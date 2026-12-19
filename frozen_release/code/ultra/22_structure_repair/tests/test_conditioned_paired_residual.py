import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from conditioned_paired_residual import conditioned_model,native_state,NativeAdapter,clip_isolated_gradients


class ConditionedResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(85);torch.set_num_threads(2)
        head=torch.nn.Conv3d(24,1,3,padding=1)
        core={p:torch.eye(676,dtype=torch.float64) for p in ['paired','generated']}
        residual=torch.diag(torch.linspace(.4,1.8,676,dtype=torch.float64))
        residual[0,-1]=.1;residual[-1,0]=.1
        self.model=conditioned_model(head,core,residual)
        self.f=torch.randn(1,24,7,8,9);self.g=torch.ones(1,1,7,8,9)
        self.g[:,:,:2]=0;self.g[:,:,5:]=-.5
        normal=torch.zeros(1,3,7,8,9);normal[:,0]=1;self.g.transport_normal=normal

    def test_zero_nonzero_export_and_exact_gradient_exclusion(self):
        m=self.model;f=self.f;g=self.g;base=torch.tanh(m.base(f))
        self.assertEqual(sum(p.numel() for p in m.delta.parameters()),4056)
        self.assertEqual(sum(b.numel() for b in m.delta.buffers()),3*676*676)
        for purpose in ['paired','generated']:self.assertTrue(torch.equal(m(f,g,purpose=purpose),base))
        with torch.no_grad():
            for parameter in m.delta.parameters():parameter.normal_(0,.01)
        native=NativeAdapter(m.base);native.delta.load_state_dict(native_state(m))
        for purpose in ['paired','generated']:
            pred=m(f,g,purpose=purpose)
            self.assertTrue(torch.equal(pred,native(f,g,purpose=purpose)))
            self.assertTrue(torch.equal(pred[g==0],base[g==0]))
            self.assertLessEqual(float((abs(pred-base)-.15*abs(g)).max()),1e-6)
        extra=m.paired_training_prediction(f,g)
        self.assertTrue(torch.equal(extra,m(f,g,purpose='paired')))
        core,residual=m.parameter_blocks();grads=torch.autograd.grad(extra.square().mean(),core+residual,allow_unused=True)
        self.assertTrue(all(v is None for v in grads[:len(core)]))
        self.assertTrue(all(v is not None and v.abs().sum()>0 for v in grads[len(core):]))
        generated=m(f,g,purpose='generated').detach()
        with torch.no_grad():m.delta.paired_intensity.theta.add_(.07)
        self.assertTrue(torch.equal(m(f,g,purpose='generated'),generated))

    def test_optimizer_blocks_and_fixed_matrices(self):
        m=self.model;f=self.f;g=self.g
        buffers={k:v.clone() for k,v in m.delta.named_buffers()}
        optimizer=torch.optim.AdamW(m.delta.parameters(),lr=1e-4,weight_decay=1e-4)
        core,residual=m.parameter_blocks()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            (m.core_forward(f,g,purpose='paired').sum()+m.core_forward(f,g,purpose='generated').sum()).backward()
            before=[p.grad.clone() for p in core]
            self.assertTrue(all(p.grad is None for p in residual))
            m.paired_training_prediction(f,g).sum().backward()
            self.assertTrue(all(torch.equal(p.grad,b) for p,b in zip(core,before)))
            norms=clip_isolated_gradients(m);self.assertTrue(all(n>0 for n in norms))
            for block in [core,residual]:self.assertLessEqual(float(sum(p.grad.square().sum() for p in block).sqrt()),1+1e-6)
            optimizer.step()
        self.assertTrue(all(torch.equal(v,buffers[k]) for k,v in m.delta.named_buffers()))
        native=NativeAdapter(m.base);native.delta.load_state_dict(native_state(m))
        for purpose in ['paired','generated']:self.assertTrue(torch.equal(m(f,g,purpose=purpose),native(f,g,purpose=purpose)))


if __name__=='__main__':unittest.main()
