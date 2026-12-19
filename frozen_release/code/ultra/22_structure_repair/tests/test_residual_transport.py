import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_residual_transport import residual_displacement_target
from diagnose_transport_cap import raw_sum_output


class ResidualTransportTests(unittest.TestCase):
    def test_label_respects_existing_correction_and_protection(self):
        b = np.array([-.3, -.3, -.3], np.float64); i = np.array([.04, .04, .04])
        derivative = np.array([.1, .1, .1]); gate = np.array([1., .5, 0.])
        current = b+gate*.15*np.tanh(i/.15)
        label, jacobian = residual_displacement_target(b, current, i, derivative, gate)
        self.assertTrue(np.array_equal(label, np.zeros_like(label)))
        up, _ = residual_displacement_target(b, current+.02, i, derivative, gate)
        down, _ = residual_displacement_target(b, current-.02, i, derivative, gate)
        self.assertTrue((up[:2] > 0).all()); np.testing.assert_allclose(up, -down)
        self.assertEqual(up[2], 0)
        eps = .001
        numerical = (raw_sum_output(b, i, derivative*eps, gate, 'tanh')-raw_sum_output(b, i, -derivative*eps, gate, 'tanh'))/(2*eps)
        np.testing.assert_allclose(numerical, jacobian, atol=2e-5, rtol=0)

    def test_final_intensity_saturation_has_zero_local_response(self):
        b = np.array([.99, -.99]); raw = np.array([1., -1.]); ones = np.ones(2)
        label, jacobian = residual_displacement_target(b, b, raw, ones, ones)
        self.assertTrue(np.array_equal(jacobian, ones*0)); self.assertTrue(np.array_equal(label, ones*0))


if __name__ == '__main__': unittest.main()
