import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from repair_balanced_core_trial import combine_gradients

class GradientBalanceTests(unittest.TestCase):
    def test_conflict_zero_and_disconnected_difference(self):
        core=[torch.tensor([3.,1.]),torch.tensor([2.,-1.])]
        other=[torch.tensor([-2.,.5]),None]
        combined,info=combine_gradients(core,other)
        self.assertGreater(info['combined_dot_core'],0)
        self.assertGreater(info['combined_dot_difference'],0)
        self.assertEqual(combined[1].dtype,torch.float32)
        self.assertTrue(torch.equal(combined[1],core[1]))
        changed,_=combine_gradients(core,[other[0]*10,None])
        self.assertTrue(all(torch.allclose(a,b,atol=1e-6,rtol=1e-6) for a,b in zip(combined,changed)))
        zero,info=combine_gradients(core,[torch.zeros_like(core[0]),None])
        self.assertEqual(info['difference_weight'],0)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(zero,core)))
        opposed,info=combine_gradients(core,[-g for g in core])
        self.assertTrue(all(torch.count_nonzero(g)==0 for g in opposed))

if __name__=='__main__':unittest.main()
