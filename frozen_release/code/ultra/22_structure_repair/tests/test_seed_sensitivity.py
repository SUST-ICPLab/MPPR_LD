import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_seed_sensitivity import recombine
from repair_paired_intensity_trial import PairedIntensityAdapter


class SeedProbeTests(unittest.TestCase):
    def test_recombination_region_and_purpose_exclusion(self):
        torch.manual_seed(72);torch.set_num_threads(2)
        head=torch.nn.Conv3d(24,1,3,padding=1)
        source=[]
        for _ in range(3):
            model=PairedIntensityAdapter(head)
            with torch.no_grad():
                for p in model.delta.parameters():p.normal_(0,.01)
            source.append({k:v.clone() for k,v in model.delta.state_dict().items()})
        snapshot={k:v.clone() for k,v in source[1].items()}
        states=recombine(*source);models={}
        for n,s in states.items():
            m=PairedIntensityAdapter(head);m.delta.load_state_dict(s);models[n]=m
        f=torch.randn(1,24,7,8,9);g=torch.ones(1,1,7,8,9);g[:,:,:2]=0;g[:,:,5:]=-.5
        g.transport_normal=torch.zeros(1,3,7,8,9);g.transport_normal[:,0]=1
        with torch.no_grad():
            for purpose in ['paired','generated']:
                out={n:m(f,g,purpose=purpose) for n,m in models.items()}
                for n,b in [('seed21_residual20','seed21'),('seed20_residual21','seed20'),('seed21_zero_residual','seed21'),('seed20_zero_residual','seed20'),('seed21_inner_core20','seed21')]:
                    self.assertTrue(torch.equal(out[n][g<=0],out[b][g<=0]))
                    if purpose=='generated' and 'inner_core' not in n:self.assertTrue(torch.equal(out[n],out[b]))
                self.assertTrue(torch.equal(out['seed21_outer20'][g>=0],out['seed21'][g>=0]))
        self.assertTrue(all(torch.equal(v,source[1][k]) for k,v in snapshot.items()))


if __name__=='__main__':unittest.main()
