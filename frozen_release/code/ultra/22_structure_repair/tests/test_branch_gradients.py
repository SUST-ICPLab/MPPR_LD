import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from diagnose_branch_gradients import gradient_relation, gradient_groups


class BranchGradientTests(unittest.TestCase):
    def test_aligned_opposed_orthogonal_and_zero_directions(self):
        p = torch.tensor([1., 0.])
        aligned = gradient_relation(p, torch.tensor([2., 0.]))
        self.assertEqual(aligned['cosine'], 1.)
        self.assertEqual(aligned['paired_joint_descent_ratio'], 3.)
        opposed = gradient_relation(p, torch.tensor([-2., 0.]))
        self.assertEqual(opposed['cosine'], -1.)
        self.assertEqual(opposed['paired_joint_descent_ratio'], -1.)
        self.assertEqual(opposed['generated_joint_descent_ratio'], .5)
        orthogonal = gradient_relation(p, torch.tensor([0., 1.]))
        self.assertEqual(orthogonal['cosine'], 0.)
        self.assertEqual(orthogonal['paired_joint_descent_ratio'], 1.)
        zero = gradient_relation(p*0, p*0)
        self.assertEqual(zero['cosine_defined'], 0.)
        self.assertEqual(zero['paired_joint_descent_ratio'], 0.)

    def test_head_side_partition_and_unused_parameters(self):
        named = [('intensity.weight', torch.zeros(2, 3, 1, 1, 1)), ('intensity.bias', torch.zeros(2)),
                 ('transport.weight', torch.zeros(2, 3, 1, 1, 1)), ('transport.bias', torch.zeros(2))]
        values = [None, None, torch.arange(6.).reshape(2, 3, 1, 1, 1), torch.tensor([7., 8.])]
        groups = gradient_groups(named, values)
        self.assertTrue(torch.equal(groups['intensity'], torch.zeros(8)))
        self.assertTrue(torch.equal(groups['transport_inner'], torch.tensor([0., 1., 2., 7.])))
        self.assertTrue(torch.equal(groups['transport_outer'], torch.tensor([3., 4., 5., 8.])))
        self.assertTrue(torch.equal(groups['transport'], torch.cat([groups['transport_inner'], groups['transport_outer']])))


if __name__ == '__main__': unittest.main()
