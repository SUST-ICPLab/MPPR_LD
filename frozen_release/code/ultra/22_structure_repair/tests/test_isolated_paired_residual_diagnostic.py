import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_isolated_paired_residual import endpoint_states
from repair_paired_intensity_trial import PairedIntensityAdapter
from repair_branch_transport_trial import BranchTransportAdapter


class EndpointTests(unittest.TestCase):
    def test_endpoints_change_only_residual_without_mutating_inputs(self):
        torch.manual_seed(66);torch.set_num_threads(2)
        head=torch.nn.Conv3d(24,1,3,padding=1)
        old=BranchTransportAdapter(head);new=PairedIntensityAdapter(head)
        with torch.no_grad():
            for model in [old,new]:
                for parameter in model.delta.parameters():parameter.normal_(0,.01)
        a=old.delta.state_dict();b=new.delta.state_dict();saved={k:v.clone() for k,v in b.items()}
        beta=torch.randn(676)*.01;states=endpoint_states(a,b,beta)
        for key in b:
            if key.startswith('paired_intensity.'):
                self.assertEqual(torch.count_nonzero(states['residual_zero16'][key]),0)
            else:
                for name in ['trial16','residual_zero16','calibration_on16']:
                    self.assertTrue(torch.equal(states[name][key],b[key]))
                self.assertTrue(torch.equal(states['calibration_on13'][key],a[key]))
        models={}
        for name,state in states.items():
            models[name]=PairedIntensityAdapter(head);models[name].delta.load_state_dict(state)
        feature=torch.randn(1,24,7,8,9);gate=torch.ones(1,1,7,8,9)
        gate[:,:,:2]=0;gate[:,:,5:]=-.5
        normal=torch.zeros(1,3,7,8,9);normal[:,0]=1;gate.transport_normal=normal
        for purpose in ['paired','generated']:
            outputs={k:m(feature,gate,purpose=purpose) for k,m in models.items()}
            for name,anchor in [('residual_zero16','trial16'),('calibration_on16','trial16'),('calibration_on13','trial13')]:
                self.assertTrue(torch.equal(outputs[name][gate<=0],outputs[anchor][gate<=0]))
                if purpose=='generated':self.assertTrue(torch.equal(outputs[name],outputs[anchor]))
                else:self.assertFalse(torch.equal(outputs[name],outputs[anchor]))
        states['trial16']['intensity.weight'].zero_()
        self.assertTrue(all(torch.equal(b[k],v) for k,v in saved.items()))

    def test_rejects_invalid_coefficient_vector(self):
        head=torch.nn.Conv3d(24,1,3,padding=1)
        a=BranchTransportAdapter(head).delta.state_dict();b=PairedIntensityAdapter(head).delta.state_dict()
        for beta in [torch.zeros(675),torch.full((676,),float('nan'))]:
            with self.assertRaises(ValueError):endpoint_states(a,b,beta)


if __name__=='__main__':unittest.main()
