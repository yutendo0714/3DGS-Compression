import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probes"))
import sanity_probes as sp


class MathAndBitAuditTests(unittest.TestCase):
    def test_orthogonal_gauge_float_equivalence(self):
        result = sp.gauge_demo(seed=5)
        self.assertLess(result["float_prequant_max_abs_error"], 1e-10)
        self.assertLess(result["Q_orth_error"], 1e-12)
        self.assertGreater(result["postquant_rmse"], 1e-6)

    def test_global_permutation_with_pointwise_decoder(self):
        result = sp.permutation_demo(seed=8)
        self.assertLess(result["pointwise_equivariance_max_abs"], 1e-12)
        self.assertGreater(result["naive_old_slot_error_max_abs"], 1e-4)

    def test_prototype_cost_requires_amortization(self):
        self.assertFalse(sp.prototype_mdl_check(n_uses=10)["profitable"])
        self.assertTrue(sp.prototype_mdl_check(n_uses=11)["profitable"])
        self.assertEqual(sp.prototype_mdl_check()["strict_min_uses_for_gain"], 11)

    def test_proxy_tc_zero_for_independent_gaussian_approximately(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(4000, 4))
        proxy = sp.continuous_gaussian_tc(x)
        self.assertGreaterEqual(proxy["idealized_gaussian_TC_bits_per_vector"], -1e-8)
        self.assertLess(proxy["idealized_gaussian_TC_bits_per_vector"], 0.02)

    def test_correlation_has_positive_tc_proxy(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4000, 3))
        y = np.stack((x[:, 0], x[:, 0] + 0.1*x[:, 1], x[:, 2]), -1)
        proxy = sp.continuous_gaussian_tc(y)
        self.assertGreater(proxy["idealized_gaussian_TC_bits_per_vector"], 1.0)


if __name__ == "__main__":
    unittest.main()
