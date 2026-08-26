import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cars_gw import CarsGW, FlowConfig, RATProfile, generate_trace, summarize
from cars_gw.policies import SharedPolicyGateway


def test_generate_trace_shape_and_positivity():
    profile = RATProfile("test", prop_delay_ms=2.0, gamma_shape=2.0, gamma_scale=1.0,
                          burst_prob=0.05, burst_add_ms=10)
    trace = generate_trace(profile, n_packets=500, seed=0)
    assert trace.shape == (500,)
    assert np.all(trace > 0)
    # every sample includes at least the propagation delay
    assert np.all(trace >= profile.prop_delay_ms)


def test_generate_trace_reproducible_with_seed():
    profile = RATProfile("test", 1.0, 2.0, 1.0, 0.1, 5)
    a = generate_trace(profile, 200, seed=42)
    b = generate_trace(profile, 200, seed=42)
    np.testing.assert_array_equal(a, b)


def test_flow_config_validates_lambda():
    with pytest.raises(ValueError):
        FlowConfig(name="bad", lam=1.5, dstar_ms=10.0)
    with pytest.raises(ValueError):
        FlowConfig(name="bad", lam=-0.1, dstar_ms=10.0)


def test_cars_gw_prefers_low_delay_rat_when_lambda_is_1():
    """With lambda=1 (pure mean minimization) CARS-GW should converge to
    always selecting the RAT with the lowest mean delay."""
    rng = np.random.default_rng(0)
    n = 2000
    keys = ["fast", "slow"]
    delays = {
        "fast": rng.normal(2.0, 0.2, n).clip(min=0.1),
        "slow": rng.normal(10.0, 0.2, n).clip(min=0.1),
    }
    gw = CarsGW(keys, window=30, c=1.0)
    flow = FlowConfig("f", lam=1.0, dstar_ms=1e9)  # dstar huge -> violation term irrelevant
    chosen = []
    for i in range(n):
        sample = {k: delays[k][i] for k in keys}
        rat, _ = gw.step(flow, sample, full_probe=True)
        chosen.append(rat)
    # after an initial exploration phase, it should settle on "fast"
    tail = chosen[-500:]
    assert tail.count("fast") / len(tail) > 0.95


def test_cars_gw_prefers_low_violation_rat_when_lambda_is_0():
    """With lambda=0 (pure violation-ratio minimization) CARS-GW should
    prefer the RAT with fewer delay-target violations even if its mean is
    higher."""
    rng = np.random.default_rng(1)
    n = 3000
    keys = ["bursty", "steady"]
    dstar = 8.0
    bursty = rng.gamma(1.5, 1.0, n) + 1.0
    bursty[rng.random(n) < 0.15] += 20
    steady = rng.gamma(1.0, 0.8, n) + 6.0
    delays = {"bursty": bursty, "steady": steady}

    gw = CarsGW(keys, window=40, c=1.2)
    flow = FlowConfig("f", lam=0.0, dstar_ms=dstar)
    chosen = []
    for i in range(n):
        sample = {k: delays[k][i] for k in keys}
        rat, _ = gw.step(flow, sample, full_probe=True)
        chosen.append(rat)
    tail = chosen[-800:]
    assert tail.count("steady") / len(tail) > 0.7


def test_cars_gw_per_flow_independence():
    """Two flows with opposite lambda values, sharing the same RATs at the
    same steps, should be able to diverge in RAT choice: a mean-sensitive
    flow should settle on the low-mean/high-violation RAT, while a
    tail-sensitive flow should settle on the high-mean/low-violation RAT."""
    rng = np.random.default_rng(2)
    n = 3000
    keys = ["A", "B"]
    dstar = 12.0
    a = rng.normal(2.0, 0.3, n).clip(min=0.1)
    a[rng.random(n) < 0.20] += 20  # low mean, frequent large violations
    b = rng.normal(10.0, 0.3, n).clip(min=0.1)  # high mean, essentially no violations
    delays = {"A": a, "B": b}

    gw = CarsGW(keys, window=40, c=1.2)
    mean_flow = FlowConfig("mean_flow", lam=1.0, dstar_ms=dstar)
    tail_flow = FlowConfig("tail_flow", lam=0.0, dstar_ms=dstar)

    mean_choices, tail_choices = [], []
    for i in range(n):
        sample = {k: delays[k][i] for k in keys}
        r1, _ = gw.step(mean_flow, sample, full_probe=True)
        r2, _ = gw.step(tail_flow, sample, full_probe=True)
        mean_choices.append(r1)
        tail_choices.append(r2)

    mean_tail_window = mean_choices[-500:]
    tail_tail_window = tail_choices[-500:]
    assert mean_tail_window.count("A") / len(mean_tail_window) > 0.9
    assert tail_tail_window.count("B") / len(tail_tail_window) > 0.9


def test_shared_policy_gateway_mean_objective():
    keys = ["fast", "slow"]
    rng = np.random.default_rng(3)
    n = 1000
    delays = {
        "fast": rng.normal(2.0, 0.1, n).clip(min=0.1),
        "slow": rng.normal(9.0, 0.1, n).clip(min=0.1),
    }
    gw = SharedPolicyGateway(keys, objective="mean", dstar_ms=100.0, window=30, full_probe=True)
    chosen = []
    for i in range(n):
        sample = {k: delays[k][i] for k in keys}
        rat, _ = gw.step(sample)
        chosen.append(rat)
    assert chosen[-200:].count("fast") == 200


def test_summarize_basic():
    arr = np.array([1.0, 2.0, 3.0, 100.0])
    s = summarize(arr, dstar_ms=10.0)
    assert s.median_ms == pytest.approx(2.5)
    assert s.violation_pct == pytest.approx(25.0)
