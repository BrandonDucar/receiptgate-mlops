"""Versioned model registry with gated, human-approved promotion.

Lifecycle of a model version::

    register -> evaluate (gates) -> promote (human approval) -> production
                     |                     |
                     +-- fail: stays       +-- reject (human, with reason)
                         candidate         |
                                           +-- a newer promotion supersedes it
                                           +-- rollback restores the prior one

Rules enforced here, not just documented:

- A version is immutable once registered; re-registering it is an error.
- The artifact bytes are copied into the store and hashed (SHA-256);
  the hash is recorded in the registry and in the audit receipt.
- Promotion requires the latest evaluation to have passed every gate.
- Promotion, rejection, and rollback each require a named human and a
  written reason, both recorded in the hash-chained audit log.
- Rollback restores the previously promoted version; it is itself a
  recorded decision, never a silent pointer flip.

Storage is a plain directory (``state.json`` + ``receipts.jsonl`` +
``artifacts/``) so it works anywhere, diffs cleanly, and needs no server.
It assumes a single writer at a time; see the README limitations.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .drift import drift_report
from .gates import Gate, evaluate_gates
from .receipts import ReceiptLog

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class RegistryError(Exception):
    """Raised when an operation violates a registry rule."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_name(kind: str, value: str) -> None:
    if not _NAME_RE.match(value or ""):
        raise RegistryError(
            f"invalid {kind} {value!r}: use letters, digits, '.', '_' or '-'"
        )


def _require_actor(action: str, actor: str, reason: str) -> None:
    if not (actor or "").strip():
        raise RegistryError(f"{action} requires a named approver")
    if not (reason or "").strip():
        raise RegistryError(f"{action} requires a written reason")


class Registry:
    def __init__(self, store_dir: str | Path) -> None:
        self.store = Path(store_dir)
        self.store.mkdir(parents=True, exist_ok=True)
        (self.store / "artifacts").mkdir(exist_ok=True)
        self._state_path = self.store / "state.json"
        self.receipts = ReceiptLog(self.store / "receipts.jsonl")
        self._state: dict[str, Any] = (
            json.loads(self._state_path.read_text(encoding="utf-8"))
            if self._state_path.exists()
            else {"models": {}}
        )

    # -- persistence -----------------------------------------------------
    def _save(self) -> None:
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self._state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self._state_path)

    def _model(self, name: str) -> dict[str, Any]:
        try:
            return self._state["models"][name]
        except KeyError:
            raise RegistryError(f"unknown model {name!r}") from None

    def _version(self, name: str, version: str) -> dict[str, Any]:
        model = self._model(name)
        try:
            return model["versions"][version]
        except KeyError:
            raise RegistryError(f"unknown version {name!r} {version!r}") from None

    # -- registration ----------------------------------------------------
    def register(
        self,
        name: str,
        version: str,
        artifact_path: str | Path | None = None,
        artifact_bytes: bytes | None = None,
        artifact_filename: str = "model.bin",
        metadata: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Register an immutable model version and copy in its artifact."""
        _check_name("model name", name)
        _check_name("version", version)
        if (artifact_path is None) == (artifact_bytes is None):
            raise RegistryError("provide exactly one of artifact_path / artifact_bytes")
        model = self._state["models"].setdefault(
            name, {"versions": {}, "production": None, "promotion_history": []}
        )
        if version in model["versions"]:
            raise RegistryError(f"{name} {version} is already registered (versions are immutable)")

        if artifact_path is not None:
            src = Path(artifact_path)
            if not src.is_file():
                raise RegistryError(f"artifact not found: {src}")
            data = src.read_bytes()
            filename = src.name
        else:
            data = bytes(artifact_bytes)  # type: ignore[arg-type]
            filename = Path(artifact_filename).name
        digest = hashlib.sha256(data).hexdigest()
        rel = Path("artifacts") / name / version / filename
        dest = self.store / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

        record = {
            "name": name,
            "version": version,
            "status": "candidate",
            "artifact_path": str(rel),
            "artifact_sha256": digest,
            "artifact_size_bytes": len(data),
            "metadata": metadata or {},
            "metrics": {k: float(v) for k, v in (metrics or {}).items()},
            "created_at": _now(),
            "evaluations": [],
            "decisions": [],
        }
        model["versions"][version] = record
        self._save()
        self.receipts.append(
            "model.registered",
            {
                "name": name,
                "version": version,
                "artifact_sha256": digest,
                "artifact_size_bytes": len(data),
                "metadata": record["metadata"],
                "metrics": record["metrics"],
            },
        )
        return record

    # -- reads -----------------------------------------------------------
    def list_models(self) -> list[str]:
        return sorted(self._state["models"])

    def list_versions(self, name: str) -> list[dict[str, Any]]:
        model = self._model(name)
        return [model["versions"][v] for v in model["versions"]]

    def get(self, name: str, version: str) -> dict[str, Any]:
        return self._version(name, version)

    def production_version(self, name: str) -> str | None:
        return self._model(name)["production"]

    # -- evaluation gates --------------------------------------------------
    def evaluate(
        self,
        name: str,
        version: str,
        gates: Sequence[Gate],
        metrics: dict[str, float] | None = None,
        evaluator: str = "ci",
    ) -> dict[str, Any]:
        """Evaluate a version against gates; the verdict becomes a receipt."""
        record = self._version(name, version)
        used_metrics = metrics if metrics is not None else record["metrics"]
        result = evaluate_gates(list(gates), used_metrics)
        evaluation = {"evaluated_at": _now(), "evaluator": evaluator, **result}
        record["evaluations"].append(evaluation)
        self._save()
        self.receipts.append(
            "model.evaluated",
            {
                "name": name,
                "version": version,
                "evaluator": evaluator,
                "passed": result["passed"],
                "checks": result["checks"],
                "metrics": result["metrics"],
            },
        )
        return evaluation

    # -- human decisions ---------------------------------------------------
    def promote(
        self, name: str, version: str, approver: str, reason: str
    ) -> dict[str, Any]:
        """Promote to production. Requires a passing latest evaluation."""
        _require_actor("promotion", approver, reason)
        model = self._model(name)
        record = self._version(name, version)
        if record["status"] == "rejected":
            raise RegistryError(f"{name} {version} was rejected and cannot be promoted")
        if model["production"] == version:
            raise RegistryError(f"{name} {version} is already the production version")
        if not record["evaluations"]:
            raise RegistryError(
                f"{name} {version} has no evaluation; run the gates before promotion"
            )
        if not record["evaluations"][-1]["passed"]:
            raise RegistryError(
                f"{name} {version} failed its latest evaluation gates; promotion refused"
            )
        previous = model["production"]
        if previous is not None:
            model["versions"][previous]["status"] = "superseded"
        record["status"] = "production"
        model["production"] = version
        model["promotion_history"].append(version)
        decision = {
            "action": "promote",
            "approver": approver,
            "reason": reason,
            "at": _now(),
            "replaced": previous,
        }
        record["decisions"].append(decision)
        self._save()
        self.receipts.append(
            "model.promoted",
            {"name": name, "version": version, **decision},
        )
        return record

    def reject(
        self, name: str, version: str, approver: str, reason: str
    ) -> dict[str, Any]:
        _require_actor("rejection", approver, reason)
        model = self._model(name)
        record = self._version(name, version)
        if model["production"] == version:
            raise RegistryError(
                "cannot reject the production version; promote or roll back first"
            )
        record["status"] = "rejected"
        decision = {
            "action": "reject",
            "approver": approver,
            "reason": reason,
            "at": _now(),
        }
        record["decisions"].append(decision)
        self._save()
        self.receipts.append(
            "model.rejected", {"name": name, "version": version, **decision}
        )
        return record

    def rollback(self, name: str, approver: str, reason: str) -> dict[str, Any]:
        """Restore the previously promoted version as production."""
        _require_actor("rollback", approver, reason)
        model = self._model(name)
        history: list[str] = model["promotion_history"]
        if len(history) < 2:
            raise RegistryError(
                f"{name} has no prior promoted version to roll back to"
            )
        current = history.pop()
        restored = history[-1]
        model["versions"][current]["status"] = "superseded"
        model["versions"][restored]["status"] = "production"
        model["production"] = restored
        decision = {
            "action": "rollback",
            "approver": approver,
            "reason": reason,
            "at": _now(),
            "from_version": current,
            "to_version": restored,
        }
        model["versions"][restored]["decisions"].append(decision)
        self._save()
        self.receipts.append("model.rolled_back", {"name": name, **decision})
        return model["versions"][restored]

    # -- drift -------------------------------------------------------------
    def check_drift(
        self,
        name: str,
        version: str,
        reference: dict[str, Sequence[float]],
        current: dict[str, Sequence[float]],
        psi_threshold: float = 0.20,
        ks_threshold: float = 0.20,
        checked_by: str = "monitor",
    ) -> dict[str, Any]:
        """Compare feature distributions; the report becomes a receipt."""
        self._version(name, version)  # version must exist
        report = drift_report(
            reference, current,
            psi_threshold=psi_threshold, ks_threshold=ks_threshold,
        )
        self.receipts.append(
            "drift.checked",
            {
                "name": name,
                "version": version,
                "checked_by": checked_by,
                "drifted": report["drifted"],
                "drifted_features": report["drifted_features"],
                "features": report["features"],
                "psi_threshold": psi_threshold,
                "ks_threshold": ks_threshold,
            },
        )
        return report

    # -- audit -------------------------------------------------------------
    def verify_receipts(self):
        return self.receipts.verify()

    def history(self) -> list[dict[str, Any]]:
        return self.receipts.entries()
