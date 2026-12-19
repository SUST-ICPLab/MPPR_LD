import sys,unittest
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from bounded_diversity import diversity_loss


class BoundedDiversityTests(unittest.TestCase):
    def test_interval_allows_shared_shift_and_redistribution(self):
        b=torch.tensor([1.,2.,3.,4.],dtype=torch.double)
        z=torch.zeros_like(b);g=torch.ones_like(b)
        # Difference energy is retained, but its spatial pattern changes.
        x=b.flip(0).clone().requires_grad_()
        loss=diversity_loss(x,z,b,z,g)
        self.assertEqual(float(loss),0.)
        self.assertTrue(torch.equal(torch.autograd.grad(loss,x)[0],z))
        self.assertEqual(float(diversity_loss(b+.2,z+.2,b,z,g)),0.)

    def test_active_bounds_have_correct_finite_difference_and_frozen_reference(self):
        for scale,expected_sign in [(.9,-1),(1.1,1)]:
            x=torch.tensor(scale,dtype=torch.double,requires_grad=True)
            b=torch.tensor([1.,2.],dtype=torch.double,requires_grad=True)
            z=torch.zeros_like(b);g=torch.ones_like(b)
            # Candidate is independent of the reference graph.
            loss=diversity_loss(x*b.detach(),z,b,z,g)
            dx,db=torch.autograd.grad(loss,(x,b),allow_unused=True)
            eps=1e-6
            fd=(diversity_loss((x.detach()+eps)*b.detach(),z,b,z,g)-diversity_loss((x.detach()-eps)*b.detach(),z,b,z,g))/(2*eps)
            self.assertAlmostEqual(float(dx),float(fd),places=8)
            self.assertEqual(int(torch.sign(dx)),expected_sign)
            self.assertIsNone(db)

    def test_degenerate_or_mismatched_reference_is_rejected(self):
        z=torch.zeros(4)
        with self.assertRaises(ValueError):diversity_loss(z,z,z,z,torch.ones_like(z))
        with self.assertRaises(ValueError):diversity_loss(z,z,z[:2],z,z)


if __name__=='__main__':unittest.main()
