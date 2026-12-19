import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnose_branch_transfer import empty_system, accumulate, solve_models, moment_mse


class BranchTransferTests(unittest.TestCase):
    def make_systems(self, signs):
        x = np.column_stack([np.linspace(-1, 1, 101), np.ones(101)])
        target = x@np.array([.3, .1]); strength = np.linspace(.1, 1, 101)
        systems = {name: empty_system(2) for name in ['pooled', 'paired', 'generated']}
        for branch, sign in zip(['paired', 'generated'], signs):
            for side in (0, 1):
                accumulate([systems['pooled'], systems[branch]], side, x, sign*target, strength)
        return systems, x, target, strength

    def test_identical_branches_match_pooled_and_moment_loss_matches_direct(self):
        systems, x, y, strength = self.make_systems([1, 1]); weights, residuals = solve_models(systems)
        for name in ['paired', 'generated']:
            np.testing.assert_allclose(weights[name], weights['pooled'], atol=1e-12)
        for name, beta in weights.items():
            direct = np.sum(strength**2*(x@beta[0]-y)**2)/np.sum(strength**2)
            self.assertAlmostEqual(moment_mse(systems['paired'], beta)[0], direct, places=12)
            self.assertLess(max(residuals[name]), 1e-10)
        self.assertEqual(systems['pooled']['count'], [202, 202])
        self.assertEqual(systems['paired']['count'], [101, 101])

    def test_incompatible_mappings_show_tradeoff_and_cross_application_failure(self):
        systems, _, _, _ = self.make_systems([1, -1]); weights, _ = solve_models(systems)
        np.testing.assert_allclose(weights['pooled'], 0., atol=1e-12)
        np.testing.assert_allclose(weights['paired'], -weights['generated'], atol=1e-12)
        own = moment_mse(systems['paired'], weights['paired'])[0]
        pooled = moment_mse(systems['paired'], weights['pooled'])[0]
        wrong = moment_mse(systems['paired'], weights['generated'])[0]
        self.assertLess(own, pooled*.01)
        self.assertGreater(wrong, pooled*3)


if __name__ == '__main__': unittest.main()
