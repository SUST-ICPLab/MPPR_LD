import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_transport_cap import raw_sum_output


class CapTests(unittest.TestCase):
    def test_cap_protection_and_cancellation(self):
        base = np.array([-.9, -.2, .4, .95], np.float32)
        raw = np.array([10., .3, -.07, 1.], np.float32)
        gate = np.array([0., .5, 1., 1.], np.float32)
        for mode in ['tanh', 'hard']:
            self.assertTrue(np.array_equal(raw_sum_output(base, raw, -raw, gate, mode), base))
            result = raw_sum_output(base, raw, raw, gate, mode)
            self.assertEqual(result[0], base[0]); self.assertLessEqual(float(np.max(abs(result-base)-.15*gate)), 1e-7)
            self.assertTrue((abs(result) <= 1).all())
        smooth = raw_sum_output(base, raw, raw*0, gate, 'tanh')
        hard = raw_sum_output(base, raw, raw*0, gate, 'hard')
        self.assertTrue((abs(smooth-base) <= abs(hard-base)+1e-7).all())


if __name__ == '__main__': unittest.main()
