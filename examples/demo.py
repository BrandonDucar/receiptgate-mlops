#!/usr/bin/env python3
"""End-to-end walkthrough: register -> evaluate -> promote -> drift -> rollback.

Run from the repo root (no install needed):

    python3 examples/demo.py

Uses a temporary store and deterministic synthetic data.  The "models" are
small placeholder artifacts -- ReceiptGate manages the lifecycle around a
model artifact, whatever framework produced it.
"""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from receiptgate import Gate, Registry  # noqa: E402


def main() -> int:
    rng = random.Random(42)
    store = Path(tempfile.mkdtemp(prefix="receiptgate-demo-"))
    registry = Registry(store)
    print(f"store: {store}\n")

    gates = [Gate.parse("accuracy>=0.90"), Gate.parse("latency_ms<=200")]

    # 1. Register two versions of a churn model.
    for version, accuracy, latency in (("v1", 0.912, 140), ("v2", 0.934, 165)):
        record = registry.register(
            "churn", version,
            artifact_bytes=f"placeholder-weights-{version}".encode(),
            artifact_filename="model.bin",
            metadata={"framework": "example", "trained_on": "2026-12-01 snapshot"},
            metrics={"accuracy": accuracy, "latency_ms": latency},
        )
        print(f"registered churn {version}  sha256={record['artifact_sha256'][:16]}...")

    # A weak candidate that will fail the gates.
    registry.register(
        "churn", "v3-experimental",
        artifact_bytes=b"placeholder-weights-v3",
        metrics={"accuracy": 0.871, "latency_ms": 110},
    )
    print("registered churn v3-experimental (accuracy 0.871)\n")

    # 2. Evaluate: v1 and v2 pass, v3 fails the accuracy gate.
    for version in ("v1", "v2", "v3-experimental"):
        result = registry.evaluate("churn", version, gates, evaluator="ci")
        verdict = "PASS" if result["passed"] else "FAIL"
        failed = [c["reason"] for c in result["checks"] if not c["passed"]]
        print(f"evaluate churn {version}: {verdict}" + (f"  ({'; '.join(failed)})" if failed else ""))

    # Promotion of a gate-failing version is refused, even by a human.
    try:
        registry.promote("churn", "v3-experimental",
                         approver="alice", reason="trying anyway")
        print("ERROR: promotion should have been refused")
        return 1
    except Exception as exc:  # RegistryError
        print(f"promote churn v3-experimental: refused ({exc})\n")

    # 3. Human-approved promotion: v1 first, then v2 replaces it.
    registry.promote("churn", "v1", approver="alice",
                     reason="gates pass; first production release")
    print("promoted churn v1 -> production (approver: alice)")
    registry.promote("churn", "v2", approver="bob",
                     reason="accuracy 0.912 -> 0.934, latency within budget")
    print(f"promoted churn v2 -> production (approver: bob); "
          f"production is now {registry.production_version('churn')}\n")

    # 4. Drift check: income distribution has shifted hard in production.
    reference = {
        "age": [rng.gauss(42, 11) for _ in range(2000)],
        "income_k": [rng.gauss(68, 18) for _ in range(2000)],
    }
    current = {
        "age": [rng.gauss(42.5, 11) for _ in range(2000)],
        "income_k": [rng.gauss(95, 22) for _ in range(2000)],  # shifted
    }
    report = registry.check_drift("churn", "v2", reference, current)
    for feature, stats in report["features"].items():
        print(f"drift {feature}: PSI={stats['psi']:.3f} KS={stats['ks']:.3f} "
              f"drifted={stats['drifted']}")
    print(f"overall drifted: {report['drifted']} "
          f"({', '.join(report['drifted_features'])})\n")

    # 5. Roll back to v1 while the drift is investigated.
    restored = registry.rollback(
        "churn", approver="alice",
        reason="income drift PSI above threshold; investigate before v2 serves more traffic",
    )
    print(f"rolled back: production is now {restored['version']} "
          f"(status={restored['status']})\n")

    # 6. Verify the audit chain: every step above left a receipt.
    result = registry.verify_receipts()
    print(f"audit receipts: {result.entries} entries, chain ok={result.ok}, "
          f"head={result.head_hash[:16]}...")
    for entry in registry.history():
        print(f"  #{entry['seq']} {entry['event']}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
