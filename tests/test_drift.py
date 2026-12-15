import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from receiptgate import (  # noqa: E402
    drift_report,
    ks_statistic,
    population_stability_index,
)


class TestPSI(unittest.TestCase):
    def test_identical_distributions_near_zero(self):
        rng = random.Random(7)
        sample = [rng.gauss(0, 1) for _ in range(2000)]
        self.assertLess(population_stability_index(sample, list(sample)), 0.01)

    def test_shifted_distribution_large_psi(self):
        rng = random.Random(7)
        reference = [rng.gauss(0, 1) for _ in range(2000)]
        current = [rng.gauss(2.5, 1) for _ in range(2000)]
        self.assertGreater(population_stability_index(reference, current), 0.20)

    def test_empty_sample_rejected(self):
        with self.assertRaises(ValueError):
            population_stability_index([], [1.0])


class TestKS(unittest.TestCase):
    def test_identical_samples_zero(self):
        self.assertEqual(ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)

    def test_disjoint_samples_one(self):
        self.assertEqual(ks_statistic([1, 2, 3], [10, 20, 30]), 1.0)

    def test_known_value(self):
        # CDFs differ by 0.5 at x=2.
        self.assertAlmostEqual(ks_statistic([1, 2], [2, 3]), 0.5)


class TestDriftReport(unittest.TestCase):
    def setUp(self):
        rng = random.Random(42)
        self.reference = {
            "age": [rng.gauss(42, 11) for _ in range(2000)],
            "income_k": [rng.gauss(68, 18) for _ in range(2000)],
        }

    def test_stable_current_not_drifted(self):
        rng = random.Random(43)
        current = {
            "age": [rng.gauss(42, 11) for _ in range(2000)],
            "income_k": [rng.gauss(68, 18) for _ in range(2000)],
        }
        report = drift_report(self.reference, current)
        self.assertFalse(report["drifted"])
        self.assertEqual(report["drifted_features"], [])

    def test_shifted_feature_flagged(self):
        rng = random.Random(43)
        current = {
            "age": [rng.gauss(42, 11) for _ in range(2000)],
            "income_k": [rng.gauss(95, 22) for _ in range(2000)],
        }
        report = drift_report(self.reference, current)
        self.assertTrue(report["drifted"])
        self.assertEqual(report["drifted_features"], ["income_k"])
        self.assertGreater(report["features"]["income_k"]["psi"], 0.20)

    def test_missing_feature_counts_as_drift(self):
        report = drift_report(self.reference, {"age": self.reference["age"]})
        self.assertTrue(report["drifted"])
        self.assertIn("income_k", report["drifted_features"])


if __name__ == "__main__":
    unittest.main()
