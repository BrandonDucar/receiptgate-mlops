import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from receiptgate import Gate, Registry, RegistryError  # noqa: E402

GATES = [Gate.parse("accuracy>=0.90"), Gate.parse("latency_ms<=200")]


class RegistryTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = Registry(Path(self.tmp.name) / "store")

    def register(self, version="v1", accuracy=0.92, latency=120):
        return self.registry.register(
            "churn", version,
            artifact_bytes=f"weights-{version}".encode(),
            metadata={"owner": "team-a"},
            metrics={"accuracy": accuracy, "latency_ms": latency},
        )

    def promote_ready(self, version="v1", **kwargs):
        self.register(version, **kwargs)
        self.registry.evaluate("churn", version, GATES)
        return self.registry.promote(
            "churn", version, approver="alice", reason="gates pass"
        )


class TestRegistration(RegistryTestCase):
    def test_register_records_hash_metadata_and_metrics(self):
        record = self.register()
        self.assertEqual(
            record["artifact_sha256"],
            hashlib.sha256(b"weights-v1").hexdigest(),
        )
        self.assertEqual(record["status"], "candidate")
        self.assertEqual(record["metadata"], {"owner": "team-a"})
        artifact = Path(self.tmp.name) / "store" / record["artifact_path"]
        self.assertEqual(artifact.read_bytes(), b"weights-v1")

    def test_register_from_file(self):
        src = Path(self.tmp.name) / "model.pkl"
        src.write_bytes(b"pickled")
        record = self.registry.register("churn", "v1", artifact_path=src)
        self.assertTrue(record["artifact_path"].endswith("model.pkl"))

    def test_duplicate_version_is_immutable_error(self):
        self.register()
        with self.assertRaises(RegistryError):
            self.register()

    def test_missing_artifact_rejected(self):
        with self.assertRaises(RegistryError):
            self.registry.register(
                "churn", "v1", artifact_path=Path(self.tmp.name) / "nope.bin"
            )

    def test_list_versions_and_models(self):
        self.register("v1")
        self.register("v2")
        self.assertEqual(self.registry.list_models(), ["churn"])
        self.assertEqual(
            [r["version"] for r in self.registry.list_versions("churn")],
            ["v1", "v2"],
        )
        self.assertIsNone(self.registry.production_version("churn"))


class TestPromotion(RegistryTestCase):
    def test_promote_requires_evaluation(self):
        self.register()
        with self.assertRaises(RegistryError):
            self.registry.promote("churn", "v1", approver="alice", reason="ship")

    def test_promote_refused_after_gate_failure(self):
        self.register(accuracy=0.80)
        result = self.registry.evaluate("churn", "v1", GATES)
        self.assertFalse(result["passed"])
        with self.assertRaises(RegistryError):
            self.registry.promote("churn", "v1", approver="alice", reason="ship")

    def test_promote_requires_approver_and_reason(self):
        self.register()
        self.registry.evaluate("churn", "v1", GATES)
        with self.assertRaises(RegistryError):
            self.registry.promote("churn", "v1", approver="", reason="ship")
        with self.assertRaises(RegistryError):
            self.registry.promote("churn", "v1", approver="alice", reason="  ")

    def test_promotion_supersedes_previous_production(self):
        self.promote_ready("v1")
        self.promote_ready("v2", accuracy=0.94)
        self.assertEqual(self.registry.production_version("churn"), "v2")
        self.assertEqual(self.registry.get("churn", "v1")["status"], "superseded")
        decision = self.registry.get("churn", "v2")["decisions"][-1]
        self.assertEqual(decision["approver"], "alice")
        self.assertEqual(decision["replaced"], "v1")

    def test_reject_candidate_blocks_promotion(self):
        self.register()
        self.registry.evaluate("churn", "v1", GATES)
        self.registry.reject("churn", "v1", approver="bob", reason="data leak in training set")
        self.assertEqual(self.registry.get("churn", "v1")["status"], "rejected")
        with self.assertRaises(RegistryError):
            self.registry.promote("churn", "v1", approver="alice", reason="ship")

    def test_cannot_reject_production(self):
        self.promote_ready("v1")
        with self.assertRaises(RegistryError):
            self.registry.reject("churn", "v1", approver="bob", reason="bad")


class TestRollback(RegistryTestCase):
    def test_rollback_restores_prior_promoted_version(self):
        self.promote_ready("v1")
        self.promote_ready("v2", accuracy=0.94)
        restored = self.registry.rollback(
            "churn", approver="alice", reason="error rate spiked"
        )
        self.assertEqual(restored["version"], "v1")
        self.assertEqual(self.registry.production_version("churn"), "v1")
        self.assertEqual(self.registry.get("churn", "v2")["status"], "superseded")

    def test_rollback_without_prior_version_fails(self):
        self.promote_ready("v1")
        with self.assertRaises(RegistryError):
            self.registry.rollback("churn", approver="alice", reason="undo")

    def test_rollback_requires_approver_and_reason(self):
        self.promote_ready("v1")
        self.promote_ready("v2", accuracy=0.94)
        with self.assertRaises(RegistryError):
            self.registry.rollback("churn", approver="", reason="")


class TestPersistence(RegistryTestCase):
    def test_state_survives_reopen(self):
        self.promote_ready("v1")
        reopened = Registry(Path(self.tmp.name) / "store")
        self.assertEqual(reopened.production_version("churn"), "v1")
        self.assertTrue(reopened.verify_receipts().ok)


if __name__ == "__main__":
    unittest.main()
