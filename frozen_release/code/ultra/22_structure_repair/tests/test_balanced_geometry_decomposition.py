import sys,unittest
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_balanced_geometry_tradeoff import recombine
from repair_paired_intensity_trial import PairedIntensityAdapter

class GeometryDecompositionTests(unittest.TestCase):
    def test_nonzero_side_and_purpose_exclusion(self):
        torch.manual_seed(33);torch.set_num_threads(2)
        head=torch.nn.Conv3d(24,1,3,padding=1);states=[]
        for _ in range(2):
            m=PairedIntensityAdapter(head)
            with torch.no_grad():
                for p in m.delta.parameters():p.normal_(0,.01)
            states.append({k:v.clone() for k,v in m.delta.state_dict().items()})
        snapshots=[{k:v.clone() for k,v in s.items()} for s in states]
        combined=recombine(*states);models={}
        for name,state in combined.items():
            model=PairedIntensityAdapter(head);model.delta.load_state_dict(state);models[name]=model
        f=torch.randn(1,24,7,8,9);g=torch.ones(1,1,7,8,9);g[:,:,:1]=0;g[:,:,4:]=-.5
        g.transport_normal=torch.zeros(1,3,7,8,9);g.transport_normal[:,0]=1
        with torch.no_grad():
            for purpose in ['paired','generated']:
                outputs={n:m(f,g,purpose=purpose) for n,m in models.items()}
                for n in ['inner_intensity17','generated_transport17','generated_inner17']:
                    self.assertTrue(torch.equal(outputs[n][g<=0],outputs['trial18'][g<=0]))
                for n in ['outer_intensity17','outer_transport17']:
                    self.assertTrue(torch.equal(outputs[n][g>=0],outputs['trial18'][g>=0]))
                if purpose=='paired':self.assertTrue(torch.equal(outputs['generated_transport17'],outputs['trial18']))
                else:self.assertFalse(torch.equal(outputs['generated_transport17'],outputs['trial18']))
        self.assertTrue(all(torch.equal(v,snapshots[i][k]) for i,s in enumerate(states) for k,v in s.items()))

if __name__=='__main__':unittest.main()
