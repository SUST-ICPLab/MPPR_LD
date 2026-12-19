import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from paired_intensity_isolation import IsolatedPairedAdapter,conditioned_model,clip_isolated_gradients,native_state
import repair_conditioned_transport_trial as core_arch
from repair_paired_intensity_trial import PairedIntensityAdapter

class IsolationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(63)
        self.head=torch.nn.Conv3d(24,1,3,padding=1)
        self.f=torch.randn(1,24,7,8,9);self.g=torch.randn_like(self.f)
        self.gate=torch.ones(1,1,7,8,9);self.gate[:,:,0]=0;self.gate[:,:,4:]=-.6
        normal=torch.zeros(1,3,7,8,9);normal[:,0]=1;self.gate.transport_normal=normal
        self.target=torch.randn(1,1,7,8,9).tanh()
        self.transforms={p:torch.diag(torch.linspace(.5,1.5,676,dtype=torch.float64)) for p in ['paired','generated']}

    def test_nonzero_training_forward_equals_inference_but_core_gradients_excluded(self):
        model=conditioned_model(self.head,self.transforms)
        with torch.no_grad():
            for p in model.delta.parameters():p.normal_(0,.01)
        actual=model.paired_training_prediction(self.f,self.gate)
        self.assertTrue(torch.equal(actual,model(self.f,self.gate,purpose='paired')))
        named=list(model.delta.named_parameters())
        grads=torch.autograd.grad(actual.sum(),[p for _,p in named],allow_unused=True)
        for (name,_),grad in zip(named,grads):
            if name.startswith('paired_intensity.'):
                self.assertIsNotNone(grad);self.assertGreater(float(grad.abs().sum()),0)
            else:self.assertIsNone(grad)
        native=PairedIntensityAdapter(self.head);native.delta.load_state_dict(native_state(model))
        for purpose in ['paired','generated']:
            output=model(self.f,self.gate,purpose=purpose)
            self.assertTrue(torch.equal(output,native(self.f,self.gate,purpose=purpose)))
            base=torch.tanh(model.base(self.f))
            self.assertTrue(torch.equal(output[self.gate==0],base[self.gate==0]))
            self.assertLessEqual(float((abs(output-base)-.15*abs(self.gate)).max()),1e-6)
        generated=model(self.g,self.gate,purpose='generated')
        self.assertTrue(torch.equal(generated,model.core_forward(self.g,self.gate,purpose='generated')))

    def objective(self,model,core=False):
        forward=model.core_forward if core else model
        a=forward(self.f,self.gate,purpose='paired')
        b=forward(self.g,self.gate,purpose='generated')
        loss=100*((a-self.target).abs().mean()+(b-self.target).square().mean())
        for purpose,feature in [('paired',self.f),('generated',self.g)]:
            x=torch.cat([feature,self.gate],1)
            loss=loss+100*(model.delta.displacement(x,self.gate,purpose=purpose)-.1).abs().mean()
        return loss

    def test_five_adamw_steps_preserve_core_trajectory_with_active_clipping(self):
        reference=core_arch.conditioned_model(self.head,self.transforms)
        candidate=conditioned_model(self.head,self.transforms)
        self.assertTrue(all(torch.count_nonzero(p)==0 for p in candidate.delta.parameters()))
        ropt=torch.optim.AdamW(reference.delta.parameters(),lr=1e-4,weight_decay=1e-4)
        copt=torch.optim.AdamW(candidate.delta.parameters(),lr=1e-4,weight_decay=1e-4)
        clipped=0
        for step in range(5):
            ropt.zero_grad(set_to_none=True);copt.zero_grad(set_to_none=True)
            a=self.objective(reference);b=self.objective(candidate,core=True)
            self.assertTrue(torch.equal(a,b))
            a.backward();b.backward()
            dedicated=100*(candidate.paired_training_prediction(self.f,self.gate)-self.target).abs().mean()
            dedicated.backward()
            core,extra=candidate.parameter_blocks()
            for p,q in zip(reference.delta.parameters(),core):
                self.assertTrue(torch.equal(p.grad,q.grad))
            rn=torch.nn.utils.clip_grad_norm_(reference.delta.parameters(),1.)
            cn,en=clip_isolated_gradients(candidate)
            self.assertTrue(torch.equal(rn,cn));clipped+=int(rn>1)
            self.assertLessEqual(float(torch.sqrt(sum(p.grad.square().sum() for p in extra))),1.000001)
            ropt.step();copt.step()
            for name,value in reference.delta.state_dict().items():
                self.assertTrue(torch.equal(value,candidate.delta.state_dict()[name]),(step,name))
            self.assertTrue(torch.equal(reference(self.g,self.gate,purpose='generated'),candidate(self.g,self.gate,purpose='generated')))
        self.assertEqual(clipped,5)
        self.assertTrue(any(torch.count_nonzero(p)>0 for p in candidate.delta.paired_intensity.parameters()))
        self.assertEqual(sum(p.numel() for p in candidate.delta.parameters()),4056)

if __name__=='__main__':unittest.main()

