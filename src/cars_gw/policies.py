"""
Baseline, gateway-wide delay-gradient RAT selection policies.

These reproduce Policy 1 (expected-delay minimization) and Policy 3
(delay-violation-ratio minimization) from Sawabe et al., "Wireless
Multi-connectivity Management with Packet-level Delay Gradient Analysis"
(IEEE CCNC 2025). Both are computed as ONE score per RAT, shared by every
flow that passes through the gateway -- this is the design point CARS-GW
(see `gateway.py`) generalizes away from.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Literal

import numpy as np

Objective = Literal["mean", "violation"]


class SharedPolicyGateway:
    """A single, gateway-wide delay-gradient policy applied to every flow.

    Args:
        rat_names: Names of the candidate RATs.
        objective: "mean" for Policy 1 (expected-delay minimization), or
            "violation" for Policy 3 (delay-violation-ratio minimization).
        dstar_ms: Delay-violation target used by the "violation" objective.
        window: Number of most recent samples kept per RAT.
        full_probe: If True, every RAT's window is updated every step
            (idle-link probing). If False (default), only the selected
            RAT's window is updated, matching a standard bandit / no-probe
            deployment where unused links are not actively measured.
    """

    def __init__(
        self,
        rat_names: list[str],
        objective: Objective,
        dstar_ms: float,
        window: int = 40,
        full_probe: bool = False,
        init_value: float = 3.0,
    ) -> None:
        self.rat_names = list(rat_names)
        self.objective = objective
        self.dstar_ms = dstar_ms
        self.window = window
        self.full_probe = full_probe
        self._hist: Dict[str, Deque[float]] = {
            r: deque([init_value], maxlen=window) for r in self.rat_names
        }

    def _score(self, rat: str) -> float:
        w = np.asarray(self._hist[rat])
        if self.objective == "mean":
            return float(np.mean(w))
        # "violation": approximate violation-ratio minimization (Policy 3),
        # with a small mean-delay tiebreaker as in the base design's
        # confidence-based approximation.
        violation_ratio = float(np.mean(w > self.dstar_ms))
        return violation_ratio * 100.0 + float(np.mean(w)) * 0.01

    def select(self) -> str:
        """Return the RAT this shared policy currently prefers."""
        return min(self.rat_names, key=self._score)

    def observe(self, rat_samples: Dict[str, float], selected: str) -> None:
        """Feed back the delay sample(s) observed this step.

        Args:
            rat_samples: Mapping RAT name -> delay sample (ms) available
                this step (only `selected` is required unless `full_probe`).
            selected: The RAT that was actually used to carry the packet.
        """
        if self.full_probe:
            for rat, sample in rat_samples.items():
                self._hist[rat].append(sample)
        else:
            self._hist[selected].append(rat_samples[selected])

    def step(self, rat_samples: Dict[str, float]) -> tuple[str, float]:
        """Select a RAT, observe the outcome, and return (rat, delay)."""
        selected = self.select()
        delay = rat_samples[selected]
        self.observe(rat_samples, selected)
        return selected, delay
