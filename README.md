# CARS-GW: Context-Aware Adaptive RAT Selection Gateway

Reference implementation and trace-driven evaluation code for the paper:

> **Context-Aware Adaptive RAT Selection for Wireless Multi-Connectivity Gateways: A Bandit-Based Fusion of Delay-Gradient Policies**

which builds on the delay-gradient RAT selection design of:

> A. Sawabe, Y. Shinohara, Y. Katsuki, and T. Iwai, "Wireless Multi-connectivity Management with Packet-level Delay Gradient Analysis," in *2025 IEEE 22nd Consumer Communications & Networking Conference (CCNC)*, 2025.

## Problem this solves

The base design (WMC-GW) selects a radio access technology (RAT) per packet using a delay-gradient score, but the objective (mean-delay minimization *or* violation-ratio minimization) is fixed for the whole gateway and applied identically to every flow. When a gateway multiplexes flows with different requirements — e.g. a throughput-oriented video flow and a latency-oriented control flow — a single shared objective cannot serve both well at once.

**CARS-GW** fixes this by scoring each RAT independently per flow, fusing the mean-delay and violation-ratio objectives with an online upper-confidence-bound (UCB) rule (Algorithm 1 in the paper), and generalizing selection from 2 RATs to any number *N*.

```
Score(i,f) = λ(f)·μ(i,f) + (1−λ(f))·κ·p(i,f) − c·√(ln n(f) / n(i,f))
i*(f) = argmin_i Score(i,f)
```

## Repository layout

```
cars-gw/
├── src/cars_gw/            Core library
│   ├── traffic.py          Synthetic per-RAT delay trace generation
│   ├── policies.py         Baseline shared, gateway-wide policies (Policy 1 / 3 of [1])
│   ├── gateway.py          CARS-GW: Algorithm 1 (per-flow UCB fusion, N RATs)
│   └── metrics.py          Median / p95 / violation-ratio summary helper
├── experiments/
│   ├── exp1_single_flow_regimes.py           Single-flow, rotating radio-quality regimes
│   ├── exp2_multiflow_shared_vs_perflow.py   Headline result: shared vs. per-flow objective
│   └── make_architecture_figure.py           Regenerates Fig. 1 (architecture diagram)
├── tests/
│   └── test_gateway.py     Unit tests (pytest)
├── figures/                 Generated plots land here
├── results/                 Generated tables (plain text) land here
├── requirements.txt
├── pyproject.toml
├── LICENSE (MIT)
└── CITATION.cff
```

## Install

```bash
git clone <this-repo-url>.git
cd cars-gw
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
pip install -e .        # installs the `cars_gw` package in editable mode
```

Requires Python ≥ 3.9.

## Quickstart: using the library directly

```python
from cars_gw import CarsGW, FlowConfig

gw = CarsGW(rat_names=["5G-URLLC", "5G-eMBB", "WiFi"], window=40, kappa=20.0, c=1.2)

video   = FlowConfig(name="video",   lam=0.9, dstar_ms=15.0)  # mean-sensitive
control = FlowConfig(name="control", lam=0.1, dstar_ms=10.0)  # tail-sensitive

# one step per flow, given this instant's measured delay-gradient samples
rat_samples = {"5G-URLLC": 4.2, "5G-eMBB": 6.1, "WiFi": 3.8}
selected_rat, delay = gw.step(video, rat_samples)
```

`gw.step` implements Algorithm 1 end to end: score every candidate RAT for
that flow, pick the minimum-score RAT, and update that flow's running
statistics from the measured outcome. Each flow's state (`μ(i,f)`, `p(i,f)`,
`n(i,f)`) is kept independently, so `video` and `control` can — and, when
their requirements conflict, will — end up on different RATs at the same
instant.

## Reproducing the paper's results

```bash
# Fig. 1 (architecture diagram)
python experiments/make_architecture_figure.py

# Supplementary result: single flow, 3 rotating radio-quality regimes
python experiments/exp1_single_flow_regimes.py

# Headline result (Table I / Fig. 2): shared vs. per-flow objective
# under two concurrent flows with conflicting delay requirements
python experiments/exp2_multiflow_shared_vs_perflow.py
```

Each experiment prints its summary table to stdout and writes:
- a table to `results/<experiment>_table.txt`
- a figure to `figures/<experiment>_*.png`

**Note on exact numbers:** the manuscript's reported figures were generated
with a specific RNG seeding path; this repository's scripts use an
equivalent but not byte-identical seeding scheme, so re-running will
reproduce the same *qualitative* result (the shared policy trade-off and its
resolution by CARS-GW) with numbers within typical Monte Carlo noise of the
paper's table, not necessarily to the last decimal. Fix the seeds in
`experiments/*.py` if you need exact repeatability across runs.

### Expected headline result (Experiment 2)

With a video flow (λ=0.9, mean-sensitive) and a control flow (λ=0.1,
tail-sensitive) sharing three RATs whose best-mean RAT and best-tail RAT
differ:

| Scheme | Video median delay | Control violation ratio |
|---|---|---|
| Shared Policy 1 (mean-min, global) | optimal for video (~4.7 ms) | worst for control (~5.4%, vs. ~3.5% achievable) |
| Shared Policy 3 (violation-min, global) | worst for video (~7.3 ms, +~54%) | best for control (~3.9%) |
| **Proposed CARS-GW (per-flow)** | matches Policy 1 (~4.7 ms) | matches or beats Policy 3 (~3.5%) |

CARS-GW does not trade one flow off against the other — it matches (or beats) whichever fixed policy was already best for *each* flow, simultaneously, on the same trace.

## Running tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Using real measurements instead of the synthetic traces

`generate_trace` (in `src/cars_gw/traffic.py`) is a calibration-free
stand-in for real delay-gradient measurements, used because concurrent,
repeatable multi-RAT field trials are impractical to run for a paper
artifact. To evaluate on real logs:

1. Compute the delay gradient γ(i,k) = d_recv(i,k) − d_send(i,k) per packet
   per RAT, exactly as in the base design [1].
2. Replace the `rat_samples: Dict[str, float]` passed into
   `CarsGW.step` / `SharedPolicyGateway.step` with your measured values
   for that decision instant.
3. Everything downstream (scoring, selection, per-flow bookkeeping,
   summary statistics) is unchanged.

## Citation

See [`CITATION.cff`](./CITATION.cff).

## License

MIT — see [`LICENSE`](./LICENSE).
