"""
CARS-GW core: per-flow, UCB-based fusion of the mean-delay and
delay-violation-ratio objectives (Algorithm 1 in the accompanying paper).

Score(i,f) = lambda(f)*mu(i,f) + (1-lambda(f))*kappa*p(i,f) - c*sqrt(ln n(f)/n(i,f))

The gateway selects i*(f) = argmin_i Score(i,f) for each flow f
independently, so two flows sharing the same set of RATs can be routed to
different RATs at the same instant.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict

import numpy as np


@dataclass
class FlowConfig:
    """Per-flow quality-of-service configuration.

    Attributes:
        name: Flow identifier, e.g. "video" or "control".
        lam: Fusion weight in [0, 1]. lam -> 1 behaves like Policy 1
            (expected-delay minimization); lam -> 0 behaves like a form of
            Policy 3 (delay-violation-ratio minimization).
        dstar_ms: Delay-violation target (ms) for this flow.
    """

    name: str
    lam: float
    dstar_ms: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.lam <= 1.0:
            raise ValueError(f"lam must be in [0, 1], got {self.lam}")


@dataclass
class _FlowState:
    hist: Dict[str, Deque[float]]
    counts: Dict[str, int]


class CarsGW:
    """Per-flow, N-RAT, UCB-fused delay-gradient RAT selection gateway.

    Args:
        rat_names: Names of the candidate RATs (N >= 1, generalizes to any N).
        window: Number of most recent per-RAT, per-flow samples kept.
        kappa: Scale constant putting the violation ratio on a range
            comparable to the mean delay (see Score(i,f) definition above).
        c: UCB1 exploration coefficient.
        init_value: Optimistic initial delay estimate (ms) before any RAT
            has been tried for a flow.
    """

    def __init__(
        self,
        rat_names: list[str],
        window: int = 40,
        kappa: float = 20.0,
        c: float = 1.2,
        init_value: float = 3.0,
    ) -> None:
        if not rat_names:
            raise ValueError("rat_names must be non-empty")
        self.rat_names = list(rat_names)
        self.window = window
        self.kappa = kappa
        self.c = c
        self.init_value = init_value
        self._flows: Dict[str, _FlowState] = {}
        self._t: Dict[str, int] = {}

    def register_flow(self, flow: FlowConfig) -> None:
        """Start tracking a new flow. Safe to call mid-simulation."""
        self._flows[flow.name] = _FlowState(
            hist={r: deque([self.init_value], maxlen=self.window) for r in self.rat_names},
            counts={r: 1 for r in self.rat_names},
        )
        self._t[flow.name] = 1

    def _score(self, flow: FlowConfig, rat: str) -> float:
        state = self._flows[flow.name]
        w = np.asarray(state.hist[rat])
        mean_term = float(np.mean(w))
        violation_term = float(np.mean(w > flow.dstar_ms)) * self.kappa
        n_i = state.counts[rat]
        n_f = self._t[flow.name]
        bonus = self.c * np.sqrt(np.log(max(n_f, 2)) / n_i)
        return flow.lam * mean_term + (1.0 - flow.lam) * violation_term - bonus

    def select(self, flow: FlowConfig) -> str:
        """Return Algorithm 1's RAT choice i*(f) for this flow."""
        if flow.name not in self._flows:
            self.register_flow(flow)
        return min(self.rat_names, key=lambda r: self._score(flow, r))

    def observe(
        self,
        flow: FlowConfig,
        rat_samples: Dict[str, float],
        selected: str,
        full_probe: bool = False,
    ) -> None:
        """Feed back delay sample(s) measured this step.

        Args:
            flow: The flow whose state to update.
            rat_samples: Mapping RAT name -> delay sample (ms) available
                this step (only `selected` is required unless `full_probe`).
            selected: The RAT actually used to carry the packet.
            full_probe: If True, every RAT's per-flow window is updated
                (idle-link probing), matching the assumption used in the
                single-flow rotating-regime experiment. Default False
                matches standard bandit feedback (only the played arm is
                observed), used in the multi-flow experiment.
        """
        state = self._flows[flow.name]
        if full_probe:
            for rat, sample in rat_samples.items():
                state.hist[rat].append(sample)
        else:
            state.hist[selected].append(rat_samples[selected])
        state.counts[selected] += 1
        self._t[flow.name] += 1

    def step(
        self, flow: FlowConfig, rat_samples: Dict[str, float], full_probe: bool = False
    ) -> tuple[str, float]:
        """Select a RAT for `flow`, observe the outcome, return (rat, delay)."""
        selected = self.select(flow)
        delay = rat_samples[selected]
        self.observe(flow, rat_samples, selected, full_probe=full_probe)
        return selected, delay
