"""Evaluation gates: explicit metric thresholds a model must pass.

A gate is a single check such as ``accuracy >= 0.90`` or
``latency_ms <= 200``.  Evaluating a model version against a set of gates
produces a pass/fail result per gate plus an overall verdict, and that
verdict is written to the audit log as a receipt.  Promotion requires the
most recent evaluation to have passed every gate.
"""

from __future__ import annotations

import operator
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

_OPERATORS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}

_GATE_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_.\-]*)\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)


@dataclass(frozen=True)
class Gate:
    metric: str
    operator: str
    threshold: float

    def __post_init__(self) -> None:
        if self.operator not in _OPERATORS:
            raise ValueError(f"unsupported gate operator: {self.operator!r}")

    @classmethod
    def parse(cls, text: str) -> "Gate":
        """Parse ``"accuracy>=0.90"`` into a Gate."""
        match = _GATE_RE.match(text)
        if not match:
            raise ValueError(
                f"cannot parse gate {text!r}; expected e.g. 'accuracy>=0.90'"
            )
        metric, op, threshold = match.groups()
        return cls(metric=metric, operator=op, threshold=float(threshold))

    def check(self, metrics: dict[str, float]) -> dict[str, Any]:
        if self.metric not in metrics:
            return {
                **asdict(self),
                "value": None,
                "passed": False,
                "reason": f"metric {self.metric!r} not reported",
            }
        value = float(metrics[self.metric])
        passed = _OPERATORS[self.operator](value, self.threshold)
        return {
            **asdict(self),
            "value": value,
            "passed": passed,
            "reason": (
                f"{self.metric}={value} {self.operator} {self.threshold}"
                if passed
                else f"{self.metric}={value} does not satisfy {self.operator} {self.threshold}"
            ),
        }


def evaluate_gates(
    gates: list[Gate], metrics: dict[str, float]
) -> dict[str, Any]:
    """Run every gate; overall pass only if all gates pass."""
    if not gates:
        raise ValueError("at least one evaluation gate is required")
    checks = [gate.check(metrics) for gate in gates]
    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "metrics": {k: float(v) for k, v in metrics.items()},
    }
