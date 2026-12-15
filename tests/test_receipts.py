import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from receiptgate import Gate, ReceiptLog, Registry  # noqa: E402


class TestReceiptLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "receipts.jsonl"

    def test_append_and_verify(self):
        log = ReceiptLog(self.path)
        log.append("a", {"x": 1})
        log.append("b", {"y": 2})
        result = log.verify()
        self.assertTrue(result.ok)
        self.assertEqual(result.entries, 2)
        entries = log.entries()
        self.assertEqual(entries[1]["prev_hash"], entries[0]["hash"])

    def test_empty_log_verifies(self):
        result = ReceiptLog(self.path).verify()
        self.assertTrue(result.ok)
        self.assertEqual(result.entries, 0)

    def test_tampered_payload_detected(self):
        log = ReceiptLog(self.path)
        log.append("model.promoted", {"approver": "alice"})
        log.append("model.promoted", {"approver": "bob"})
        lines = self.path.read_text().splitlines()
        entry = json.loads(lines[0])
        entry["payload"]["approver"] = "mallory"
        lines[0] = json.dumps(entry, sort_keys=True)
        self.path.write_text("\n".join(lines) + "\n")
        result = ReceiptLog(self.path).verify()
        self.assertFalse(result.ok)
        self.assertIn("hash mismatch", result.error)

    def test_deleted_entry_detected(self):
        log = ReceiptLog(self.path)
        for i in range(3):
            log.append("event", {"i": i})
        lines = self.path.read_text().splitlines()
        self.path.write_text("\n".join([lines[0], lines[2]]) + "\n")
        self.assertFalse(ReceiptLog(self.path).verify().ok)

    def test_registry_operations_all_leave_receipts(self):
        registry = Registry(Path(self.tmp.name) / "store")
        registry.register("churn", "v1", artifact_bytes=b"w",
                          metrics={"accuracy": 0.95})
        registry.evaluate("churn", "v1", [Gate.parse("accuracy>=0.90")])
        registry.promote("churn", "v1", approver="alice", reason="gates pass")
        events = [e["event"] for e in registry.history()]
        self.assertEqual(
            events,
            ["model.registered", "model.evaluated", "model.promoted"],
        )
        promoted = registry.history()[-1]["payload"]
        self.assertEqual(promoted["approver"], "alice")
        self.assertEqual(promoted["reason"], "gates pass")
        self.assertTrue(registry.verify_receipts().ok)


if __name__ == "__main__":
    unittest.main()
