"""Append-only, hash-chained audit receipts.

Every state-changing operation in ReceiptGate appends one JSON object per
line to ``receipts.jsonl``.  Each entry carries the SHA-256 hash of the
previous entry, so editing, deleting, or reordering any historical entry
breaks the chain and is detected by :meth:`ReceiptLog.verify`.

This is tamper-*evident*, not tamper-proof: anyone with write access to the
file can rewrite the whole chain.  Anchor the head hash somewhere external
(a release note, a signed tag, another system) if you need stronger proof.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ZERO_HASH = "0" * 64


def _canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _entry_hash(seq: int, timestamp: str, event: str, payload: dict, prev_hash: str) -> str:
    body = {
        "seq": seq,
        "timestamp": timestamp,
        "event": event,
        "payload": payload,
        "prev_hash": prev_hash,
    }
    return hashlib.sha256(_canonical(body)).hexdigest()


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    entries: int
    head_hash: str
    error: str | None = None


class ReceiptLog:
    """An append-only JSONL log where each entry hashes the previous one."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq, self._head = self._scan()

    def _scan(self) -> tuple[int, str]:
        if not self.path.exists():
            return 0, ZERO_HASH
        seq, head = 0, ZERO_HASH
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            seq = int(entry["seq"])
            head = str(entry["hash"])
        return seq, head

    @property
    def head_hash(self) -> str:
        return self._head

    def append(self, event: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Append one receipt and return the stored entry."""
        seq = self._seq + 1
        timestamp = datetime.now(timezone.utc).isoformat()
        digest = _entry_hash(seq, timestamp, event, payload, self._head)
        entry = {
            "seq": seq,
            "timestamp": timestamp,
            "event": event,
            "payload": payload,
            "prev_hash": self._head,
            "hash": digest,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
        self._seq, self._head = seq, digest
        return entry

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def verify(self) -> VerifyResult:
        """Recompute the whole chain; fail on any edit, gap, or reorder."""
        prev_hash = ZERO_HASH
        expected_seq = 1
        count = 0
        if not self.path.exists():
            return VerifyResult(ok=True, entries=0, head_hash=ZERO_HASH)
        for lineno, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                seq = int(entry["seq"])
                digest = _entry_hash(
                    seq,
                    str(entry["timestamp"]),
                    str(entry["event"]),
                    entry["payload"],
                    str(entry["prev_hash"]),
                )
            except (ValueError, KeyError, TypeError) as exc:
                return VerifyResult(False, count, prev_hash, f"line {lineno}: unreadable entry ({exc})")
            if seq != expected_seq:
                return VerifyResult(
                    False, count, prev_hash,
                    f"line {lineno}: expected seq {expected_seq}, found {seq}",
                )
            if entry["prev_hash"] != prev_hash:
                return VerifyResult(
                    False, count, prev_hash,
                    f"line {lineno}: prev_hash does not match previous entry hash",
                )
            if digest != entry["hash"]:
                return VerifyResult(
                    False, count, prev_hash,
                    f"line {lineno}: hash mismatch (entry was modified)",
                )
            prev_hash = str(entry["hash"])
            expected_seq += 1
            count += 1
        return VerifyResult(ok=True, entries=count, head_hash=prev_hash)
