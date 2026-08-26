"""Summary statistics used throughout the evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DelaySummary:
    median_ms: float
    p95_ms: float
    violation_pct: float

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"median={self.median_ms:.2f}ms  p95={self.p95_ms:.2f}ms  "
            f"violation={self.violation_pct:.1f}%"
        )


def summarize(delays_ms: np.ndarray, dstar_ms: float) -> DelaySummary:
    """Compute median, 95th-percentile, and delay-violation ratio."""
    delays_ms = np.asarray(delays_ms)
    return DelaySummary(
        median_ms=float(np.median(delays_ms)),
        p95_ms=float(np.percentile(delays_ms, 95)),
        violation_pct=float(np.mean(delays_ms > dstar_ms) * 100.0),
    )
