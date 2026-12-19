import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_hybrid_transport import combine


class HybridTransport(unittest.TestCase):
    def test_total_cap_applies_once_and_protection_is_exact(self):
        base = np.full((3,3,3),-.7,np.float32); strength = np.ones_like(base)*.5; strength[0] = 0
        out = combine(base,base+.14,base+.14,strength)
        np.testing.assert_array_equal(out[strength == 0],base[strength == 0])
        self.assertLessEqual(float((abs(out-base)-.15*strength).max()),1e-7)
        np.testing.assert_allclose(out[strength > 0],-.625,atol=1e-7)

    def test_opposite_corrections_cancel(self):
        base = np.zeros((3,3,3),np.float32)
        np.testing.assert_array_equal(combine(base,base+.1,base-.1,np.ones_like(base)),base)


if __name__ == '__main__':unittest.main()
