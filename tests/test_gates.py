import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from receiptgate import Gate, evaluate_gates  # noqa: E402


class TestGateParse(unittest.TestCase):
    def test_parse_operators(self):
        for text, op, threshold in [
            ("accuracy>=0.90", ">=", 0.90),
            ("latency_ms <= 200", "<=", 200.0),
            ("f1>0.8", ">", 0.8),
            ("error_rate<0.05", "<", 0.05),
            ("exact==1", "==", 1.0),
        ]:
            gate = Gate.parse(text)
            self.assertEqual(gate.operator, op)
            self.assertEqual(gate.threshold, threshold)

    def test_parse_rejects_garbage(self):
        for text in ("accuracy", ">=0.9", "accuracy=>0.9", "accuracy>=high"):
            with self.assertRaises(ValueError):
                Gate.parse(text)


class TestEvaluateGates(unittest.TestCase):
    def test_all_pass(self):
        result = evaluate_gates(
            [Gate.parse("accuracy>=0.90"), Gate.parse("latency_ms<=200")],
            {"accuracy": 0.93, "latency_ms": 150},
        )
        self.assertTrue(result["passed"])
        self.assertTrue(all(c["passed"] for c in result["checks"]))

    def test_one_failure_fails_overall(self):
        result = evaluate_gates(
            [Gate.parse("accuracy>=0.90"), Gate.parse("latency_ms<=200")],
            {"accuracy": 0.93, "latency_ms": 260},
        )
        self.assertFalse(result["passed"])
        failed = [c for c in result["checks"] if not c["passed"]]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["metric"], "latency_ms")

    def test_missing_metric_fails_closed(self):
        result = evaluate_gates([Gate.parse("accuracy>=0.90")], {})
        self.assertFalse(result["passed"])
        self.assertIsNone(result["checks"][0]["value"])

    def test_boundary_is_inclusive_for_ge_le(self):
        result = evaluate_gates(
            [Gate.parse("accuracy>=0.90")], {"accuracy": 0.90}
        )
        self.assertTrue(result["passed"])

    def test_no_gates_is_an_error(self):
        with self.assertRaises(ValueError):
            evaluate_gates([], {"accuracy": 0.99})


if __name__ == "__main__":
    unittest.main()
