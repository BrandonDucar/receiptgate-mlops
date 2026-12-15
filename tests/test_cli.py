import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from receiptgate.cli import main  # noqa: E402


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = str(Path(self.tmp.name) / "store")
        self.artifact = Path(self.tmp.name) / "model.bin"
        self.artifact.write_bytes(b"weights")

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--store", self.store, *args])
        return code, out.getvalue(), err.getvalue()

    def test_full_lifecycle(self):
        code, out, _ = self.run_cli(
            "register", "churn", "v1", str(self.artifact),
            "--metric", "accuracy=0.93", "--meta", "owner=team-a",
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["version"], "v1")

        code, out, _ = self.run_cli(
            "evaluate", "churn", "v1", "--gate", "accuracy>=0.90"
        )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["passed"])

        code, _, _ = self.run_cli(
            "promote", "churn", "v1",
            "--approver", "alice", "--reason", "gates pass",
        )
        self.assertEqual(code, 0)

        code, out, _ = self.run_cli("list", "churn")
        self.assertEqual(json.loads(out)["production"], "v1")

        code, out, _ = self.run_cli("verify")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["ok"])

    def test_failing_gate_exit_code_2_and_promotion_blocked(self):
        self.run_cli("register", "churn", "v1", str(self.artifact),
                     "--metric", "accuracy=0.80")
        code, out, _ = self.run_cli(
            "evaluate", "churn", "v1", "--gate", "accuracy>=0.90"
        )
        self.assertEqual(code, 2)
        self.assertFalse(json.loads(out)["passed"])
        code, _, err = self.run_cli(
            "promote", "churn", "v1",
            "--approver", "alice", "--reason", "ship anyway",
        )
        self.assertEqual(code, 1)
        self.assertIn("promotion refused", err)

    def test_drift_exit_code_3_when_drifted(self):
        self.run_cli("register", "churn", "v1", str(self.artifact),
                     "--metric", "accuracy=0.93")
        ref = Path(self.tmp.name) / "ref.json"
        cur = Path(self.tmp.name) / "cur.json"
        ref.write_text(json.dumps({"x": [float(i) for i in range(500)]}))
        cur.write_text(json.dumps({"x": [float(i + 400) for i in range(500)]}))
        code, out, _ = self.run_cli(
            "drift", "churn", "v1",
            "--reference", str(ref), "--current", str(cur),
        )
        self.assertEqual(code, 3)
        self.assertTrue(json.loads(out)["drifted"])


if __name__ == "__main__":
    unittest.main()
