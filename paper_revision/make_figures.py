# -*- coding: utf-8 -*-
"""Generate publication-quality figures for the revised manuscript."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Ellipse
from matplotlib.lines import Line2D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

INK = "#1F2A37"
MUTED = "#5B6775"
GRID = "#DDE2E7"
BLUE = "#2F5D8A"
TEAL = "#3E7C74"
AMBER = "#C08A2E"
RED = "#B04A3F"
PURPLE = "#6B5B95"
SAND = "#EFE7D8"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "figure.facecolor": "white",
})


def clean(ax, left=True, bottom=True, grid_axis=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)


# ----------------------------------------------------------------------------
# Figure 3: six-method comparison
# ----------------------------------------------------------------------------
def fig3():
    methods = ["No\nretrieval", "Vector\nretrieval", "LightRAG", "Binary-only\nKG", "Full\nhypergraph", "Web\nsearch"]
    short = ["No retrieval", "Vector retrieval", "LightRAG", "Binary-only KG", "Full hypergraph", "Web search"]
    support = [0.000, 0.235, 0.508, 0.925, 0.921, 0.265]
    s_lo = [0.000, 0.166, 0.425, 0.883, 0.875, 0.193]
    s_hi = [0.000, 0.308, 0.586, 0.961, 0.961, 0.344]
    s_sd = [0.000, 0.422, 0.453, 0.230, 0.252, 0.436]
    passed = [0.000, 0.024, 0.240, 0.504, 0.560, 0.232]
    p_lo = [0.000, 0.008, 0.174, 0.418, 0.472, 0.167]
    p_hi = [0.030, 0.068, 0.322, 0.590, 0.644, 0.313]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.35), gridspec_kw={"width_ratios": [1.55, 1]})
    y = np.arange(len(methods))[::-1]
    off = 0.16
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.errorbar(support, y + off, xerr=[np.array(support) - s_lo, np.array(s_hi) - support],
                fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1.1, capsize=2.5, zorder=3,
                label="Assertion support rate")
    ax.errorbar(passed, y - off, xerr=[np.array(passed) - p_lo, np.array(p_hi) - passed],
                fmt="D", ms=5.4, color=AMBER, ecolor=AMBER, elinewidth=1.1, capsize=2.5, zorder=3,
                label="Qualified rate")
    for yy, a, b, hi, phi in zip(y, support, passed, s_hi, p_hi):
        ax.text(max(hi, a) + 0.03, yy + off, f"{a:.3f}", va="center", fontsize=7, color=BLUE)
        ax.text(max(phi, b) + 0.03, yy - off, f"{b:.3f}", va="center", fontsize=7, color=AMBER)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_ylim(-1.7, 5.45)
    ax.set_xlim(-0.02, 1.12)
    ax.set_xlabel("Rate (mean and 95% CI per question, n = 125)")
    ax.legend(loc="lower left", handletextpad=0.5, borderpad=0.2)
    ax.set_title("a   Support and qualification", loc="left", fontweight="bold", pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    src = {
        "No retrieval": (0, 0, 470),
        "Vector retrieval": (95, 0, 22),
        "LightRAG": (1521, 79, 0),
        "Binary-only KG": (544, 19, 20),
        "Full hypergraph": (678, 12, 12),
        "Web search": (0, 162, 50),
    }
    labels = short
    comp = np.array([[src[k][0], src[k][1], src[k][2]] for k in labels], dtype=float)
    comp = comp / comp.sum(axis=1, keepdims=True) * 100
    left = np.zeros(len(labels))
    colors = [TEAL, AMBER, "#C9CDD2"]
    names = ["Internal (this study's KG)", "External", "Unsupported"]
    for j in range(3):
        ax2.barh(y, comp[:, j], left=left, height=0.62, color=colors[j], edgecolor="white", lw=0.6, label=names[j])
        for yy, l, w in zip(y, left, comp[:, j]):
            if w > 7:
                ax2.text(l + w / 2, yy, f"{w:.0f}%", ha="center", va="center", fontsize=6.6,
                         color="white" if j < 2 else INK)
        left += comp[:, j]
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-1.7, 5.45)
    ax2.set_xlabel("Evidence source share (%)")
    ax2.set_title("b   Where the evidence comes from", loc="left", fontweight="bold", pad=8)
    clean(ax2, left=False, grid_axis="x")
    ax2.tick_params(axis="y", length=0)
    ax2.legend(loc="lower left", ncol=1, handlelength=1.2, borderpad=0.2)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(os.path.join(OUT, "fig3_explanation.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure 4: cross-system evidence quality
# ----------------------------------------------------------------------------
def fig4():
    systems = ["Ours", "kg-gen", "KARMA", "Single agent"]
    binary = [47.0, 34.0, 41.5, 36.0]
    hyper = [67.5, np.nan, np.nan, 30.0]
    cov = [57.3, 0.0, 20.1, 0.0]
    corr = [92.5, np.nan, 3.2, np.nan]
    dup = [0.95, 1.00, 1.36, 1.38]
    con = [0.25, 0.61, 1.16, 0.60]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.12, 1.0, 1.0]})
    y = np.arange(len(systems))[::-1]
    w = 0.32

    ax = axes[0]
    ax.barh(y + w / 2, binary, w, color="#93A9BF", edgecolor="white", lw=0.6, label="Binary relations")
    ax.barh(y - w / 2, [0 if np.isnan(v) else v for v in hyper], w, color=TEAL, edgecolor="white", lw=0.6,
            label="Hyperedges")
    for yy, v in zip(y, binary):
        ax.text(v + 1.2, yy + w / 2, f"{v:.1f}", va="center", fontsize=6.8, color=INK)
    for yy, v in zip(y, hyper):
        if np.isnan(v):
            ax.text(1.2, yy - w / 2, "n/a", va="center", fontsize=6.3, color=MUTED)
        else:
            ax.text(v + 1.2, yy - w / 2, f"{v:.1f}", va="center", fontsize=6.8, color=TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels(systems, fontsize=7.2)
    ax.set_ylim(-1.55, 3.6)
    ax.set_xlim(0, 84)
    ax.set_xlabel("Weighted faithfulness (%)")
    ax.set_title("a   Source faithfulness", loc="left", fontweight="bold", pad=8)
    clean(ax, grid_axis="x")
    ax.legend(loc="lower right", handlelength=1.0, borderpad=0.2, labelspacing=0.3)

    ax = axes[1]
    ax.hlines(y, 0, cov, color=GRID, lw=2.2, zorder=1)
    ax.scatter(cov, y, s=42, color=BLUE, zorder=3, label="Identifier coverage")
    for yy, c in zip(y, cov):
        ax.text(c + 3.6, yy + 0.14, f"{c:.1f}%", va="center", fontsize=6.8, color=BLUE)
    for yy, c, r in zip(y, cov, corr):
        if not np.isnan(r):
            ax.scatter(r, yy - 0.16, s=40, marker="D", color=RED, zorder=3)
            ax.text(r + 3.6, yy - 0.20, f"{r:.1f}%", va="center", fontsize=6.8, color=RED)
    ax.scatter([], [], s=40, marker="D", color=RED, label="Identifier correctness")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(-1.55, 3.6)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Ontology identifier (%)")
    ax.set_title("b   Ontology grounding", loc="left", fontweight="bold", pad=8)
    clean(ax, left=False, grid_axis="x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", handlelength=1.0, borderpad=0.2, labelspacing=0.3)

    ax = axes[2]
    for yy, a, b in zip(y, dup, con):
        ax.plot([b, a], [yy, yy], color=GRID, lw=2.6, solid_capstyle="round", zorder=1)
    ax.scatter(dup, y, s=44, color=AMBER, zorder=3, label="Residual duplicates")
    ax.scatter(con, y, s=44, color=RED, zorder=3, label="Residual conflicts")
    for yy, a, b in zip(y, dup, con):
        ax.text(a + 0.05, yy + 0.17, f"{a:.2f}", fontsize=6.6, color=AMBER)
        ax.text(b + 0.05, yy - 0.24, f"{b:.2f}", fontsize=6.6, color=RED)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(-1.55, 3.6)
    ax.set_xlim(0, 1.78)
    ax.set_xlabel("Residual rate (%)")
    ax.set_title("c   Post-hoc redundancy", loc="left", fontweight="bold", pad=8)
    clean(ax, left=False, grid_axis="x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", handlelength=1.0, borderpad=0.2, labelspacing=0.3)
    fig.subplots_adjust(wspace=0.10)
    fig.savefig(os.path.join(OUT, "fig4_cross_system.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig3()
    fig4()
    print("ok")
