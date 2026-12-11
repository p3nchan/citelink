import math
import random
import unittest

from citelink.stats import (
    ALPHA_TABLE,
    accuse,
    alpha_rule,
    binom_cdf,
    conformal_threshold,
    cp_lower,
    cp_upper,
    evaluate_fpr,
    h2_decision,
    min_n_for,
    paired_bootstrap,
    recall_at_k,
)


class ClopperPearsonTests(unittest.TestCase):
    def test_upper_closed_form(self):
        self.assertAlmostEqual(cp_upper(0, 236), 1 - 0.05 ** (1 / 236), delta=1e-12)

    def test_stated_reference_values(self):
        self.assertAlmostEqual(cp_upper(1, 236), 0.019940, delta=5e-6)
        self.assertAlmostEqual(cp_upper(2, 323), 0.019360, delta=5e-6)
        self.assertAlmostEqual(cp_upper(2, 303), 0.020630, delta=5e-6)

    def test_bounds_are_self_consistent(self):
        for n in (1, 10, 93, 236, 323, 1000):
            for x in sorted({0, 1, 2, n // 2, n - 1}):
                if not 0 <= x <= n:
                    continue
                with self.subTest(bound="upper", n=n, x=x):
                    upper = cp_upper(x, n)
                    if x < n:
                        self.assertLess(abs(binom_cdf(x, n, upper) - 0.05), 1e-9)
                with self.subTest(bound="lower", n=n, x=x):
                    lower = cp_lower(x, n)
                    if x > 0:
                        upper_tail = binom_cdf(n - x, n, 1 - lower)
                        self.assertLess(abs(upper_tail - 0.05), 1e-9)

    def test_boundary_values(self):
        self.assertEqual(cp_upper(10, 10), 1.0)
        self.assertAlmostEqual(cp_upper(0, 1), 0.95, delta=1e-12)
        self.assertEqual(cp_lower(0, 10), 0.0)

    def test_invalid_bound_inputs(self):
        for args in ((-1, 3, 0.95), (4, 3, 0.95), (0, 0, 0.95), (0, 3, 0.0), (0, 3, 1.0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cp_upper(*args)

    def test_preregistered_minima(self):
        self.assertEqual(min_n_for(0.02), 236)
        for alpha, n in ALPHA_TABLE:
            with self.subTest(alpha=alpha):
                self.assertEqual(min_n_for(alpha), n)

    def test_alpha_rule_boundaries(self):
        expected = {92: None, 93: 0.05, 235: 0.05, 236: 0.02, 472: 0.02, 473: 0.01}
        for n, alpha in expected.items():
            with self.subTest(n=n):
                self.assertEqual(alpha_rule(n), alpha)


class ConformalTests(unittest.TestCase):
    def test_threshold_rank_and_infinity(self):
        scores = list(range(1, 100))
        self.assertEqual(conformal_threshold(scores, 0.02), 98)
        self.assertEqual(conformal_threshold(scores, 0.001), math.inf)

    def test_ties_and_strict_accusation(self):
        self.assertEqual(conformal_threshold([1, 1, 1, 1], 0.2), 1)
        self.assertIs(accuse(1, 1), False)

    def test_invalid_threshold_inputs(self):
        with self.assertRaises(ValueError):
            conformal_threshold([], 0.05)
        for alpha in (0.0, 1.0):
            with self.assertRaises(ValueError):
                conformal_threshold([1.0], alpha)

    def test_seeded_monte_carlo_validity(self):
        rng = random.Random(7)
        accusations = 0
        for _ in range(2000):
            calibration = [rng.random() for _ in range(200)]
            threshold = conformal_threshold(calibration, 0.05)
            accusations += accuse(rng.random(), threshold)
        self.assertLessEqual(accusations / 2000, 0.05 + 0.015)


class EvaluationTests(unittest.TestCase):
    def test_recall_at_k(self):
        ranked = ["a", "b", "c", "d", "e", "f"]
        self.assertEqual(recall_at_k(ranked, {"e"}), 1)
        self.assertEqual(recall_at_k(ranked, {"f"}), 0)
        self.assertEqual(recall_at_k(ranked, {"x", "c"}), 1)
        with self.assertRaises(ValueError):
            recall_at_k(ranked, set())
        with self.assertRaises(ValueError):
            recall_at_k(ranked, {"a"}, 0)

    def test_bootstrap_constant_differences(self):
        identical = [[(1, 1)], [(0, 0), (1, 1)]]
        result = paired_bootstrap(identical, B=100, seed=3)
        self.assertEqual((result["delta"], result["ci_low"], result["ci_high"]), (0, 0, 0))
        perfect = [[(1, 0)], [(1, 0), (1, 0)]]
        result = paired_bootstrap(perfect, B=100, seed=3)
        self.assertEqual((result["delta"], result["ci_low"], result["ci_high"]), (1, 1, 1))

    def test_bootstrap_determinism_and_observed_delta(self):
        components = [[(1, 0)], [(0, 1), (1, 0)], [(1, 0), (1, 1), (0, 1)]]
        first = paired_bootstrap(components, B=250, seed=11)
        second = paired_bootstrap(components, B=250, seed=11)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["delta"], 1 / 6)
        self.assertEqual(first["n_components"], 3)
        self.assertEqual(first["n_elements"], 6)

    def test_bootstrap_rejects_empty_inputs(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([])
        with self.assertRaises(ValueError):
            paired_bootstrap([[]])

    def test_evaluate_fpr_certification(self):
        one = evaluate_fpr([0.0] * 235 + [1.0], 0.5, 0.02)
        self.assertEqual(one["alpha"], 0.02)
        self.assertIs(one["certified"], True)

        one_strict = evaluate_fpr([0.0] * 235 + [1.0], 0.5, 0.01)
        self.assertIs(one_strict["certified"], False)

        zero = evaluate_fpr([0.0] * 236, 0.5, 0.02)
        self.assertIs(zero["certified"], True)

        three = evaluate_fpr([0.0] * 233 + [1.0] * 3, 0.5, 0.02)
        self.assertIs(three["certified"], False)

        with self.assertRaises(ValueError):
            evaluate_fpr([0.0] * 236, 0.5, 0.03)


class H2DecisionTests(unittest.TestCase):
    def test_two_accusations_at_298_fail_the_two_percent_bound(self):
        result = h2_decision(["accuse"] * 2 + ["passed"] * 296, 0.6, 0.02)
        self.assertAlmostEqual(result["U"], 0.020975, delta=5e-6)
        self.assertIs(result["bound_ok"], False)
        self.assertEqual(result["alpha"], 0.02)
        self.assertEqual(result["label"], "not supported")

    def test_zero_accusations_at_169_keep_five_percent(self):
        result = h2_decision(["passed"] * 169, 0.6, 0.05)
        self.assertAlmostEqual(result["U"], 0.017570, delta=5e-6)
        self.assertIs(result["bound_ok"], True)
        self.assertEqual(result["alpha"], 0.05)

    def test_supported_and_recall_guard_failure(self):
        verdicts = ["accuse"] + ["passed"] * 297
        supported = h2_decision(verdicts, 0.6, 0.02)
        self.assertEqual((supported["n"], supported["x"], supported["decisive"]), (298, 1, 298))
        self.assertIs(supported["h2_supported"], True)
        self.assertEqual(supported["label"], "supported")

        guard_failed = h2_decision(verdicts, 0.3, 0.02)
        self.assertIs(guard_failed["bound_ok"], True)
        self.assertIs(guard_failed["coverage_ok"], True)
        self.assertIs(guard_failed["recall_ok"], False)
        self.assertIs(guard_failed["h2_supported"], False)
        self.assertEqual(guard_failed["label"], "bound holds, utility guard failed")

    def test_low_coverage_is_not_supported(self):
        result = h2_decision(["warning"] * 280 + ["passed"] * 18, 0.6, 0.02)
        self.assertEqual((result["n"], result["x"], result["decisive"]), (298, 0, 18))
        self.assertIs(result["bound_ok"], True)
        self.assertIs(result["coverage_ok"], False)
        self.assertEqual(result["label"], "not supported")

    def test_alpha_rule_controls_eligibility_and_frozen_alpha(self):
        small = h2_decision(["passed"] * 92, 0.6)
        self.assertIs(small["alpha_rule_n_ok"], False)
        self.assertEqual((small["n"], small["x"], small["decisive"]), (92, 0, 92))
        self.assertAlmostEqual(small["U"], 1 - 0.05 ** (1 / 92), delta=1e-12)
        self.assertIs(small["coverage_ok"], True)
        self.assertIs(small["h2_supported"], False)
        self.assertEqual(small["label"], "no certificate (n < 93)")
        self.assertIs(h2_decision(["passed"] * 298, 0.6, 0.02)["alpha_rule_n_ok"], True)
        with self.assertRaises(ValueError):
            h2_decision(["passed"] * 298, 0.6, 0.05)

    def test_four_accusations_at_298_use_two_percent_alpha(self):
        result = h2_decision(["accuse"] * 4 + ["passed"] * 294, 0.6)
        self.assertEqual(result["alpha"], 0.02)
        self.assertIs(result["bound_ok"], False)
        self.assertIs(result["h2_supported"], False)

    def test_invalid_inputs(self):
        for args in (([], 0.6), (["passed"] * 298, 0.6, 0.03), (["passed", "unparsed"], 0.6), (["passed"], 1.1)):
            with self.subTest(args=args[1:]), self.assertRaises(ValueError):
                h2_decision(*args)


if __name__ == "__main__":
    unittest.main()
