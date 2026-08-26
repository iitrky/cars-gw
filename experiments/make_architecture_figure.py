"""
Generates Fig. 1 of the paper: the CARS-GW architecture diagram.

Run:
    python experiments/make_architecture_figure.py
Outputs:
    figures/architecture.png
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def box(ax, x, y, w, h, text, fc="white", fs=8.2, lw=1.0):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                        fc=fc, ec="black", lw=lw, zorder=3)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=4)


def arrow(ax, p1, p2, color="black", lw=1.2, connectionstyle="arc3,rad=0.0", ls="solid"):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, color=color,
                         lw=lw, connectionstyle=connectionstyle, zorder=2, linestyle=ls)
    ax.add_patch(a)


def shaded_region(ax, x, y, w, h, label):
    ax.add_patch(Rectangle((x, y), w, h, fc="#e9e9e9", ec="black", lw=1.1, zorder=1))
    ax.text(x + 0.6, y + h - 1.4, label, ha="left", va="top", fontsize=9.2,
            fontweight="bold", zorder=4)


def build() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 54)
    ax.axis("off")

    shaded_region(ax, 20.5, 3, 27.5, 47.5, "Ingress-side gateway")
    shaded_region(ax, 63, 3, 27.5, 47.5, "Egress-side gateway")

    robot = box(ax, 1, 24, 15.5, 6, "Remote robot\n(video + control flows)", fc="#f2f2f2", fs=8)
    box(ax, 94.5, 24, 14, 6, "Application\nserver", fc="#f2f2f2", fs=8)

    box(ax, 22, 39, 24.5, 6, "Per-flow delay-gradient\ncalculation", fs=8)
    box(ax, 22, 30.5, 24.5, 6.5,
        "UCB score fusion\nScore(i,f)=\u03bb(f)\u00b7\u03bc(i,f)+(1\u2212\u03bb(f))\u00b7\u03ba\u00b7p(i,f)\u2212bonus",
        fc="#eef2fb", fs=7)
    box(ax, 22, 21.5, 24.5, 6, "Per-flow RAT selection\n(N-RAT generalized)", fs=8)
    box(ax, 22, 12, 24.5, 6, "Receive / send packet\n(egress-bound)", fs=8)

    arrow(ax, (1 + 15.5, 24 + 3), (22, 42))
    arrow(ax, (34.25, 39), (34.25, 37))
    arrow(ax, (34.25, 30.5), (34.25, 27.5))
    arrow(ax, (34.25, 21.5), (34.25, 18))

    rat_y = [37, 27, 15]
    rat_labels = ["RAT 1\n(5G-URLLC)", "RAT 2\n(5G-eMBB)", "RAT 3\n(Wi-Fi)"]
    rat_colors = ["#d94f3d", "#2f7bbf", "#3a9e6b"]
    for y, lab, c in zip(rat_y, rat_labels, rat_colors):
        ax.text(51, y + 2.3, lab, ha="center", va="bottom", fontsize=7.6, color=c, fontweight="bold")
        arrow(ax, (46.5, y + 1.2), (63, y + 1.2), color=c, lw=1.6)

    arrow(ax, (46.5, 37 + 1.2), (63, 37 + 1.2), color="#d94f3d", lw=3.2, ls=(0, (1, 1)))
    arrow(ax, (46.5, 27 + 1.2), (63, 27 + 1.2), color="#2f7bbf", lw=3.2, ls=(0, (1, 1)))

    ax.text(
        55.5, 1.4,
        "Dashed overlay = flow currently assigned to that RAT  \u2014  control flow (low \u03bb) \u2192 RAT 1;  "
        "video flow (high \u03bb) \u2192 RAT 2;  RAT 3 idle for this flow set",
        ha="center", fontsize=7.4, color="#333333", style="italic",
    )

    box(ax, 64.5, 39, 24.5, 6, "Receive packet /\ncalculate delay quality", fs=8)
    box(ax, 64.5, 30.5, 24.5, 6.5, "Update per-RAT, per-flow\nstats \u03bc(i,f), p(i,f)", fc="#eef2fb", fs=8)
    box(ax, 64.5, 21.5, 24.5, 6, "Notify delay quality\nto ingress gateway", fs=8)
    box(ax, 64.5, 12, 24.5, 6, "Reassemble / forward\nto application", fs=8)

    arrow(ax, (76.75, 39), (76.75, 37))
    arrow(ax, (76.75, 30.5), (76.75, 27.5))
    arrow(ax, (76.75, 21.5), (76.75, 18))
    arrow(ax, (89, 15), (94.5, 27 - 2), connectionstyle="arc3,rad=-0.15")

    arrow(ax, (64.5, 45), (46.5, 45), color="#555555", lw=1.1, ls=(0, (4, 2)),
          connectionstyle="arc3,rad=-0.25")
    ax.text(55.5, 47.3, "delay-quality feedback (both directions)", ha="center",
            fontsize=6.8, color="#555555", style="italic")

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "architecture.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build()
