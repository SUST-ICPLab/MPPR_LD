import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_direct_intensity_partitions import recombine_states, REPLACEMENTS
from repair_direct_intensity_trial import DirectIntensityAdapter, map_previous_state
from repair_paired_intensity_trial import PairedIntensityAdapter


class DirectPartitionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(62)
        self.head = torch.nn.Conv3d(24,1,3,padding=1)
        self.old = PairedIntensityAdapter(self.head)
        self.new = DirectIntensityAdapter(self.head)
        with torch.no_grad():
            for p in self.old.delta.parameters(): p.normal_(0,.007)
            for p in self.new.delta.parameters(): p.normal_(0,.011)
        self.a = {k:v.clone() for k,v in self.old.delta.state_dict().items()}
        self.b = {k:v.clone() for k,v in self.new.delta.state_dict().items()}
        self.states = recombine_states(self.a,self.b)

    def test_replacements_have_exact_scope_and_do_not_alias_sources(self):
        mapped = map_previous_state(self.a)
        for arm,prefixes in REPLACEMENTS.items():
            for key,value in self.states[arm].items():
                reference = mapped[key] if key.startswith(prefixes) else self.b[key]
                self.assertTrue(torch.equal(value,reference))
                self.assertNotEqual(value.data_ptr(),reference.data_ptr())
        self.states['paired_intensity14']['intensity.inner.paired.bias'].add_(1)
        for key,value in self.old.delta.state_dict().items(): self.assertTrue(torch.equal(value,self.a[key]))
        for key,value in self.new.delta.state_dict().items(): self.assertTrue(torch.equal(value,self.b[key]))
        self.assertTrue(torch.equal(self.states['trial15']['intensity.inner.paired.bias'],self.b['intensity.inner.paired.bias']))

    def test_real_forward_mapping_purpose_side_and_cumulative_protection(self):
        feature = torch.randn(1,24,7,8,9)
        gate = torch.ones(1,1,7,8,9);gate[:,:,0]=0;gate[:,:,4:]=-.6
        normal = torch.zeros(1,3,7,8,9);normal[:,0]=1;gate.transport_normal=normal
        models = {}
        for arm,state in self.states.items():
            model=DirectIntensityAdapter(self.head);model.delta.load_state_dict(state);models[arm]=model
        with torch.no_grad():
            base=torch.tanh(self.new.base(feature))
            for purpose in ['paired','generated']:
                outputs={arm:model(feature,gate,purpose=purpose) for arm,model in models.items()}
                self.assertTrue(torch.equal(outputs['trial15'],self.new(feature,gate,purpose=purpose)))
                torch.testing.assert_close(outputs['mapped14'],self.old(feature,gate,purpose=purpose),rtol=0,atol=2e-6)
                for arm,active in [('paired_intensity14','paired'),('generated_intensity14','generated')]:
                    self.assertTrue(torch.equal(outputs[arm][gate<=0],outputs['trial15'][gate<=0]))
                    if purpose!=active:self.assertTrue(torch.equal(outputs[arm],outputs['trial15']))
                    else:self.assertFalse(torch.equal(outputs[arm],outputs['trial15']))
                self.assertTrue(torch.equal(outputs['outer_intensity14'][gate>=0],outputs['trial15'][gate>=0]))
                self.assertFalse(torch.equal(outputs['outer_intensity14'],outputs['trial15']))
                for output in outputs.values():
                    self.assertTrue(torch.equal(output[gate==0],base[gate==0]))
                    self.assertLessEqual(float((abs(output-base)-.15*abs(gate)).max()),1e-6)
                    self.assertTrue(torch.isfinite(output).all())


if __name__ == '__main__':unittest.main()

