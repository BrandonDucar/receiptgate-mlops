"""ReceiptGate: gated model promotion with audit receipts.

Versioned registry, evaluation gates, human-approved promotion, drift
detection (PSI/KS), rollback, and an append-only hash-chained audit log.
Standard library only.
"""

from .drift import drift_report, ks_statistic, population_stability_index
from .gates import Gate, evaluate_gates
from .receipts import ReceiptLog, VerifyResult
from .registry import Registry, RegistryError

__version__ = "0.1.0"

__all__ = [
    "Gate",
    "ReceiptLog",
    "Registry",
    "RegistryError",
    "VerifyResult",
    "drift_report",
    "evaluate_gates",
    "ks_statistic",
    "population_stability_index",
    "__version__",
]
