"""
Synthetic one-way-delay trace generation for wireless RATs.

Each RAT's delay is modeled as a fixed propagation delay plus a Gamma-
distributed queueing component, with an independent Bernoulli-triggered
"burst" term representing congestion, retransmission, or handover events.
This is a calibration-free stand-in for the qualitative delay behavior
reported for cellular and Wi-Fi paths in the multi-connectivity literature;
it is NOT a hardware measurement. Replace `generate_trace` with real
delay-gradient logs (see README) to evaluate on measured data instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RATProfile:
    """Statistical delay profile for one radio access technology (RAT).

    Attributes:
        name: Human-readable RAT label, e.g. "5G-URLLC".
        prop_delay_ms: Fixed propagation delay added to every packet.
        gamma_shape: Shape parameter of the queueing-delay Gamma distribution.
        gamma_scale: Scale parameter of the queueing-delay Gamma distribution.
        burst_prob: Per-packet probability of a congestion/retransmission burst.
        burst_add_ms: Extra delay (ms) added to a packet caught in a burst.
    """

    name: str
    prop_delay_ms: float
    gamma_shape: float
    gamma_scale: float
    burst_prob: float
    burst_add_ms: float


def generate_trace(
    profile: RATProfile, n_packets: int, seed: int | None = None
) -> np.ndarray:
    """Generate `n_packets` synthetic one-way delay samples (ms) for one RAT.

    Args:
        profile: The RAT's statistical delay profile.
        n_packets: Number of packets to simulate.
        seed: Optional RNG seed for reproducibility.

    Returns:
        A 1-D numpy array of length `n_packets` with one-way delays in ms.
    """
    rng = np.random.default_rng(seed)
    delay = rng.gamma(profile.gamma_shape, profile.gamma_scale, n_packets)
    delay += profile.prop_delay_ms
    bursts = rng.random(n_packets) < profile.burst_prob
    delay[bursts] += profile.burst_add_ms
    return delay


def generate_multi_rat_traces(
    profiles: dict[str, RATProfile], n_packets: int, seed: int | None = None
) -> dict[str, np.ndarray]:
    """Generate independent traces for several RATs sharing one seed stream.

    Each RAT gets an independent sub-stream derived from `seed`, so traces
    are reproducible but not identical across RATs.
    """
    ss = np.random.SeedSequence(seed)
    child_seeds = ss.spawn(len(profiles))
    return {
        name: generate_trace(profile, n_packets, seed=int(child_seeds[i].generate_state(1)[0]))
        for i, (name, profile) in enumerate(profiles.items())
    }
