"""Distribution drift detection with PSI and the two-sample KS statistic.

Both statistics compare a *reference* sample (typically the data a model
was validated on) with a *current* sample (recent production inputs),
feature by feature:

- **PSI (Population Stability Index)** bins the reference sample by its
  quantiles and compares bin proportions.  The conventional heuristic is
  PSI < 0.10 stable, 0.10-0.20 moderate shift, > 0.20 significant shift.
  It is a heuristic, not a significance test.
- **KS statistic** is the largest gap between the two empirical CDFs,
  in [0, 1].  Larger means the distributions differ more.

Standard library only; no numpy/scipy required.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

_EPSILON = 1e-4  # proportion floor so empty bins stay finite


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("quantile of empty sample")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[int(pos)]
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def population_stability_index(
    reference: Sequence[float], current: Sequence[float], bins: int = 10
) -> float:
    """PSI of ``current`` relative to ``reference`` using quantile bins."""
    if not reference or not current:
        raise ValueError("PSI needs non-empty reference and current samples")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    ref_sorted = sorted(float(v) for v in reference)
    edges = sorted({_quantile(ref_sorted, i / bins) for i in range(1, bins)})
    if not edges:
        # Constant reference: identical current means no drift, else maximal.
        return 0.0 if all(float(v) == ref_sorted[0] for v in current) else 1.0

    def proportions(sample: Sequence[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for value in sample:
            v = float(value)
            idx = 0
            while idx < len(edges) and v > edges[idx]:
                idx += 1
            counts[idx] += 1
        total = len(sample)
        return [max(c / total, _EPSILON) for c in counts]

    expected = proportions(reference)
    actual = proportions(current)
    return sum(
        (a - e) * math.log(a / e) for e, a in zip(expected, actual)
    )


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov D statistic, in [0, 1]."""
    if not a or not b:
        raise ValueError("KS needs non-empty samples")
    xs = sorted(float(v) for v in a)
    ys = sorted(float(v) for v in b)
    i = j = 0
    d = 0.0
    for value in sorted(set(xs) | set(ys)):
        while i < len(xs) and xs[i] <= value:
            i += 1
        while j < len(ys) and ys[j] <= value:
            j += 1
        d = max(d, abs(i / len(xs) - j / len(ys)))
    return d


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def drift_report(
    reference: dict[str, Sequence[float]],
    current: dict[str, Sequence[float]],
    psi_threshold: float = 0.20,
    ks_threshold: float = 0.20,
    bins: int = 10,
) -> dict[str, Any]:
    """Per-feature PSI/KS report; ``drifted`` if any feature breaches."""
    if not reference:
        raise ValueError("reference must contain at least one feature")
    features: dict[str, Any] = {}
    drifted_features: list[str] = []
    for name in sorted(set(reference) | set(current)):
        if name not in reference or name not in current:
            features[name] = {
                "error": "feature missing from "
                + ("current" if name in reference else "reference"),
                "drifted": True,
            }
            drifted_features.append(name)
            continue
        ref = [float(v) for v in reference[name]]
        cur = [float(v) for v in current[name]]
        psi = population_stability_index(ref, cur, bins=bins)
        ks = ks_statistic(ref, cur)
        ref_mean, ref_std = _mean_std(ref)
        cur_mean, cur_std = _mean_std(cur)
        drifted = psi > psi_threshold or ks > ks_threshold
        features[name] = {
            "psi": round(psi, 6),
            "ks": round(ks, 6),
            "reference_mean": round(ref_mean, 6),
            "current_mean": round(cur_mean, 6),
            "reference_std": round(ref_std, 6),
            "current_std": round(cur_std, 6),
            "reference_n": len(ref),
            "current_n": len(cur),
            "drifted": drifted,
        }
        if drifted:
            drifted_features.append(name)
    return {
        "drifted": bool(drifted_features),
        "drifted_features": drifted_features,
        "psi_threshold": psi_threshold,
        "ks_threshold": ks_threshold,
        "features": features,
    }
