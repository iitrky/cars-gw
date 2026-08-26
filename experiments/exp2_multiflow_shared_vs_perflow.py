"""
Experiment 2 (headline result): two concurrent flows with conflicting
delay requirements, sharing a gateway and three RATs whose best-mean RAT
and best-tail RAT are different by design.

This isolates and quantifies the failure mode CARS-GW is built to fix:
a single, gateway-wide objective cannot serve both flows well at once,
while CARS-GW's per-flow fusion (Algorithm 1) serves both simultaneously.

Run:
    python experiments/exp2_multiflow_shared_vs_perflow.py
Outputs:
    results/exp2_table.txt
    figures/exp2_multiflow_comparison.png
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
KEYS = ["RAT-A", "RAT-B", "RAT-C"]

# Deliberately conflicting profiles: RAT-A has the lowest mean but a poor
# tail; RAT-B has the highest mean but an excellent tail; RAT-C is between.
PROFILES = {
    "RAT-A": RATProfile("RAT-A", prop_delay_ms=1.0, gamma_shape=1.5, gamma_scale=1.0,
                         burst_prob=0.10, burst_add_ms=22),
    "RAT-B": RATProfile("RAT-B", prop_delay_ms=7.0, gamma_shape=1.0, gamma_scale=0.8,
                         burst_prob=0.005, burst_add_ms=5),
    "RAT-C": RATProfile("RAT-C", prop_delay_ms=3.5, gamma_shape=1.5, gamma_scale=1.0,
                         burst_prob=0.05, burst_add_ms=10),
}

DSTAR_VIDEO, DSTAR_CONTROL = 15.0, 10.0
LAM_VIDEO, LAM_CONTROL = 0.9, 0.1
WINDOW = 40


def build_traces(seed: int) -> dict[str, np.ndarray]:
    return {name: generate_trace(profile, N, seed=seed + i)
            for i, (name, profile) in enumerate(PROFILES.items())}


def run() -> None:
    # Independent delay draws per flow (same physical RATs, interleaved
    # packets), matching how two flows sharing a link experience correlated
    # but not identical queueing.
    delays_video = build_traces(seed=101)
    delays_control = build_traces(seed=202)

    def shared_policy_run(objective: str) -> tuple[np.ndarray, np.ndarray]:
        gw = SharedPolicyGateway(KEYS, objective=objective, dstar_ms=DSTAR_CONTROL,
                                  window=WINDOW, full_probe=False, init_value=3.0)
        obs_v, obs_c = [], []
        for i in range(N):
            selected = gw.select()
            dv, dc = delays_video[selected][i], delays_control[selected][i]
            obs_v.append(dv)
            obs_c.append(dc)
            # Gateway's single shared statistic stream updates from the
            # average of whichever flow's packets just passed.
            gw.observe({selected: (dv + dc) / 2.0}, selected)
        return np.array(obs_v), np.array(obs_c)

    def cars_gw_run() -> tuple[np.ndarray, np.ndarray]:
        gw = CarsGW(KEYS, window=WINDOW, kappa=20.0, c=1.2)
        video = FlowConfig("video", lam=LAM_VIDEO, dstar_ms=DSTAR_VIDEO)
        control = FlowConfig("control", lam=LAM_CONTROL, dstar_ms=DSTAR_CONTROL)
        obs_v, obs_c = [], []
        for i in range(N):
            sample_v = {k: delays_video[k][i] for k in KEYS}
            sample_c = {k: delays_control[k][i] for k in KEYS}
            _, dv = gw.step(video, sample_v, full_probe=False)
            _, dc = gw.step(control, sample_c, full_probe=False)
            obs_v.append(dv)
            obs_c.append(dc)
        return np.array(obs_v), np.array(obs_c)

    v1, c1 = shared_policy_run("mean")
    v3, c3 = shared_policy_run("violation")
    vb, cb = cars_gw_run()

    rows = [
        ("Shared Policy 1 (mean-min, global)", summarize(v1, DSTAR_VIDEO), summarize(c1, DSTAR_CONTROL)),
        ("Shared Policy 3 (violation-min, global)", summarize(v3, DSTAR_VIDEO), summarize(c3, DSTAR_CONTROL)),
        ("Proposed CARS-GW (per-flow, Alg. 1)", summarize(vb, DSTAR_VIDEO), summarize(cb, DSTAR_CONTROL)),
    ]

    header = f"{'Scheme':40s} | {'V-med':>7s} {'V-p95':>7s} {'V-viol%':>8s} | {'C-med':>7s} {'C-p95':>7s} {'C-viol%':>8s}"
    lines = [header]
    for name, sv, sc in rows:
        lines.append(
            f"{name:40s} | {sv.median_ms:7.2f} {sv.p95_ms:7.2f} {sv.violation_pct:8.1f} "
            f"| {sc.median_ms:7.2f} {sc.p95_ms:7.2f} {sc.violation_pct:8.1f}"
        )
    table_text = "\n".join(lines)
    print(table_text)
    with open(os.path.join(RESULTS_DIR, "exp2_table.txt"), "w") as f:
        f.write(table_text + "\n")

    labels = ["Shared\nPolicy 1", "Shared\nPolicy 3", "Proposed\nCARS-GW"]
    video_median = [r[1].median_ms for r in rows]
    ctrl_viol = [r[2].violation_pct for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(3)
    axes[0].bar(x, video_median, 0.5, color="#2f7bbf")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Video median delay (ms)")
    axes[0].set_title("(a) Video flow: median delay\n(lower is better; mean-sensitive, \u03bb=0.9)")

    axes[1].bar(x, ctrl_viol, 0.5, color="#d94f3d")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Control delay-violation ratio (%)")
    axes[1].set_title("(b) Control flow: violation ratio\n(lower is better; tail-sensitive, \u03bb=0.1)")

    fig.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "exp2_multiflow_comparison.png")
    fig.savefig(out_path, dpi=200)
    print(f"\nSaved figure to {out_path}")


if __name__ == "__main__":
    run()
