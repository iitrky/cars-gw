"""
Experiment 1: single flow, three rotating radio-quality regimes.

Reproduces the paper's supplementary single-flow result (Section IV-B,
second paragraph): with no flow heterogeneity, a shared and a per-flow
decision coincide, so this experiment checks CARS-GW is never worse than
the better of the two fixed policies even in that degenerate case.

Run:
    python experiments/exp1_single_flow_regimes.py
Outputs:
    results/exp1_table.txt
    figures/exp1_delay_comparison.png
"""

from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cars_gw import CarsGW, FlowConfig, RATProfile, generate_trace, summarize
from cars_gw.policies import SharedPolicyGateway

OUT_DIR = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(OUT_DIR, "results")
FIGURES_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

N = 6000
DSTAR = 12.0
SEGMENT = N // 3
KEYS = ["5G-URLLC", "5G-eMBB", "WiFi"]

# One profile set per regime: the "best" RAT rotates across regimes so no
# scheme can succeed by committing to one RAT for the whole trace.
PROFILES_BY_REGIME = {
    0: {
        "5G-URLLC": RATProfile("5G-URLLC", 2.0, 2.0, 1.0, 0.02, 15),
        "5G-eMBB": RATProfile("5G-eMBB", 4.0, 3.0, 2.0, 0.06, 18),
        "WiFi": RATProfile("WiFi", 1.0, 4.0, 3.0, 0.15, 25),
    },
    1: {
        "5G-URLLC": RATProfile("5G-URLLC", 2.0, 5.0, 3.0, 0.20, 25),
        "5G-eMBB": RATProfile("5G-eMBB", 4.0, 3.0, 2.0, 0.08, 18),
        "WiFi": RATProfile("WiFi", 1.0, 2.0, 1.0, 0.02, 10),
    },
    2: {
        "5G-URLLC": RATProfile("5G-URLLC", 2.0, 3.0, 1.5, 0.08, 15),
        "5G-eMBB": RATProfile("5G-eMBB", 3.0, 1.5, 1.0, 0.02, 10),
        "WiFi": RATProfile("WiFi", 1.0, 5.0, 3.5, 0.18, 25),
    },
}


def build_traces(seed: int) -> dict[str, np.ndarray]:
    rng_master = np.random.default_rng(seed)
    traces = {k: [] for k in KEYS}
    for regime in range(3):
        n = SEGMENT if regime < 2 else (N - 2 * SEGMENT)
        sub_seed = int(rng_master.integers(0, 2**31 - 1))
        rng = np.random.default_rng(sub_seed)
        for k in KEYS:
            p = PROFILES_BY_REGIME[regime][k]
            base = rng.gamma(p.gamma_shape, p.gamma_scale, n) + p.prop_delay_ms
            bursts = rng.random(n) < p.burst_prob
            base[bursts] += p.burst_add_ms
            traces[k].append(base)
    return {k: np.concatenate(v) for k, v in traces.items()}


def run() -> None:
    delays = build_traces(seed=7)

    # Single-RAT baselines
    results = {}
    for k in KEYS:
        results[f"Single-{k}"] = summarize(delays[k], DSTAR)

    # Shared Policy 1 (mean-min) and Policy 3 (violation-min), full probing
    for label, objective in [("Policy 1 - Expected-Delay Min.", "mean"),
                              ("Policy 3 - Violation-Ratio Min.", "violation")]:
        gw = SharedPolicyGateway(KEYS, objective=objective, dstar_ms=DSTAR,
                                  window=40, full_probe=True)
        observed = []
        for i in range(N):
            sample = {k: delays[k][i] for k in KEYS}
            _, d = gw.step(sample)
            observed.append(d)
        results[label] = summarize(np.array(observed), DSTAR)

    # Proposed CARS-GW, single flow, lambda=0.5, full probing
    gw = CarsGW(KEYS, window=40, kappa=20.0, c=1.2)
    flow = FlowConfig(name="single", lam=0.5, dstar_ms=DSTAR)
    observed = []
    for i in range(N):
        sample = {k: delays[k][i] for k in KEYS}
        _, d = gw.step(flow, sample, full_probe=True)
        observed.append(d)
    results["Proposed CARS-GW (UCB Fusion)"] = summarize(np.array(observed), DSTAR)

    lines = [f"{'Scheme':32s} {'Median':>8s} {'P95':>8s} {'Viol%':>7s}"]
    for name, s in results.items():
        lines.append(f"{name:32s} {s.median_ms:8.2f} {s.p95_ms:8.2f} {s.violation_pct:7.1f}")
    table_text = "\n".join(lines)
    print(table_text)
    with open(os.path.join(RESULTS_DIR, "exp1_table.txt"), "w") as f:
        f.write(table_text + "\n")

    labels = list(results.keys())
    medians = [results[k].median_ms for k in labels]
    p95s = [results[k].p95_ms for k in labels]
    viol = [results[k].violation_pct for k in labels]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(len(labels))
    width = 0.35
    axes[0].bar(x - width / 2, medians, width, label="Median delay (ms)")
    axes[0].bar(x + width / 2, p95s, width, label="95th pct delay (ms)")
    axes[0].axhline(DSTAR, color="red", ls="--", lw=1, label=f"d*={DSTAR}ms")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    axes[0].set_ylabel("One-way delay (ms)")
    axes[0].set_title("(a) Median / 95th-percentile delay")
    axes[0].legend(fontsize=7.5)

    axes[1].bar(x, viol, color="darkorange")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Delay-violation ratio (%)")
    axes[1].set_title(f"(b) Fraction of packets with delay > {DSTAR} ms")

    fig.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "exp1_delay_comparison.png")
    fig.savefig(out_path, dpi=200)
    print(f"\nSaved figure to {out_path}")


if __name__ == "__main__":
    run()
