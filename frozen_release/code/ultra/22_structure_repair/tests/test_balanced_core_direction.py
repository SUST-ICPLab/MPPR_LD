import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_balanced_core_direction import balanced_direction

class CommonDescentTests(unittest.TestCase):
    def test_conflicting_gradients_and_degenerate_cases(self):
        rng=np.random.default_rng(58)
        core=rng.normal(size=(5,7));div=-core+rng.normal(size=(5,7))*.4
        matrices=[np.diag(np.linspace(.5,2,7)) for _ in range(5)]
        moments=[np.eye(7) for _ in range(5)]
        direction,info=balanced_direction(core,div,matrices,moments)
        self.assertLess(info['component_coordinate_cosine'],0)
        self.assertLess(float((core*direction).sum()),0)
        self.assertLess(float((div*direction).sum()),0)
        self.assertAlmostEqual(sum(d@m@d for d,m in zip(direction,moments))/5,1.)
        # Positive rescaling of either objective cannot alter this direction.
        scaled,_=balanced_direction(core*100,div*.01,matrices,moments)
        self.assertTrue(np.allclose(direction,scaled,atol=1e-12,rtol=1e-12))
        with self.assertRaises(ValueError):balanced_direction(core,-core,matrices,moments)
        with self.assertRaises(ValueError):balanced_direction(core,np.zeros_like(div),matrices,moments)

if __name__=='__main__':unittest.main()
