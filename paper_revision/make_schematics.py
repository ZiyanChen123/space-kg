# -*- coding: utf-8 -*-
"""Schematics: framework (Fig. 1) and hypergraph representation (Fig. 2)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon

from make_figures import OUT, INK, MUTED, GRID, BLUE, TEAL, AMBER, RED, PURPLE, clean

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "savefig.dpi": 400, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04, "figure.facecolor": "white", "text.color": INK,
})


def rbox(ax, x, y, w, h, text, fc="white", ec=MUTED, fs=6.6, bold=False, lw=0.8, r=1.4,
         tc=INK, va="center", ha="center", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
    ax.text(x + w / 2 if ha == "center" else x + 1.2, y + h / 2 if va == "center" else y + h - 1.4,
            text, ha=ha, va=va, fontsize=fs, color=tc, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arr(ax, p, q, color=MUTED, lw=0.9, style="-|>", rad=0.0, ms=6, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color,
                                 linewidth=lw, linestyle=ls, shrinkA=1.5, shrinkB=1.5,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def fig1():
    fig = plt.figure(figsize=(7.2, 6.9))
    ax = fig.add_axes([0, 0.405, 1, 0.595])
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax.text(1, 96, "a", fontsize=12, fontweight="bold", color=INK, va="top")
    ax.text(5.5, 95.6, "Literature-to-hypergraph construction: twelve steps in four stages",
            fontsize=9, fontweight="bold", va="top")
    ax.text(5.5, 90.4, "Nine steps are carried out by LLM agents; stage 03 is the cross-agent verification loop.",
            fontsize=6.7, color=MUTED, va="top")

    rbox(ax, 1.5, 49, 8.4, 22, "Literature\ncorpus\n\n2,290\npapers", fc="#F4F6F8", ec=MUTED, fs=6.3)
    arr(ax, (10.1, 60.5), (14.2, 60.5), color=MUTED)

    stages = [
        ("01  PREPROCESS", BLUE, "#EAF0F6", [
            "Format cleaning &\nmetadata extraction",
            "Semantic-aware\nchunking (τ = 0.3)",
            "Entity pre-annotation\n(PubTator, BioPortal)",
            "Task-preserving\nsummarisation"]),
        ("02  EXTRACT", BLUE, "#EAF0F6", [
            "Entities\n(12 types)",
            "Binary relations\n(dynamic labels)",
            "Hyperedges\n(n ≥ 3 entities)"]),
        ("03  VERIFY", TEAL, "#E8F0EE", [
            "Quality assessment\n& grading",
            "Block-level\nre-extraction",
            "Object-level\nrewrite / delete"]),
        ("04  INTEGRATE", BLUE, "#EAF0F6", [
            "Conflict\nresolution",
            "Semantic\ndeduplication",
            "Bipartite\nhypergraph store"]),
    ]
    xs = [14.5, 38.0, 61.5, 85.0]
    w = 13.2
    for si, ((title, col, fill, items), x) in enumerate(zip(stages, xs)):
        ax.text(x + w / 2, 83.6, title, ha="center", fontsize=6.4, color=col, fontweight="bold")
        ax.plot([x, x + w], [81.4, 81.4], color=col, lw=1.2, solid_capstyle="butt")
        n = len(items)
        top, bottom, gap = 77.5, 45.0, 2.4
        h = (top - bottom - gap * (n - 1)) / n
        for i, it in enumerate(items):
            y = top - (i + 1) * h - i * gap
            rbox(ax, x, y, w, h, it, fc=fill, ec=col, fs=6.0,
                 bold=(si == 1 and i == 2))
            if i < n - 1:
                arr(ax, (x + w / 2, y), (x + w / 2, y - gap), color=col, lw=0.8)
        if si < 3:
            arr(ax, (x + w + 0.3, 60.5), (xs[si + 1] - 0.3, 60.5), color=col, lw=1.0, ms=7)

    ax.plot([61.4, 75.0], [42.6, 42.6], color=TEAL, lw=1.0)
    ax.plot([61.4, 61.4], [42.6, 44.6], color=TEAL, lw=1.0)
    ax.plot([75.0, 75.0], [42.6, 44.6], color=TEAL, lw=1.0)
    ax.text(68.2, 39.6, "cross-agent verification", ha="center", fontsize=6.3, color=TEAL, style="italic")

    rbox(ax, 14.5, 11, 70.5, 22.5, "", fc="#F7F3E9", ec=AMBER, lw=1.0)
    ax.text(16.4, 29.6, "Knowledge hypergraph", fontsize=7.0, fontweight="bold", color=INK)
    ax.text(16.4, 26.0, "5,501 entities · 4,017 binary relations · 2,823 hyperedges (mean size 3.27)",
            fontsize=6.0, color=MUTED)
    cx, cy = 72.5, 22.0
    ent = [(64.8, 28.6), (64.8, 15.4), (80.2, 28.6), (80.2, 15.4), (72.5, 12.6)]
    for ex, ey in ent:
        ax.add_patch(Circle((ex, ey), 1.0, facecolor=BLUE, edgecolor="white", lw=0.8, zorder=4))
    for ex, ey in ent:
        ax.plot([ex, 72.5], [ey, 21.6], color=TEAL, lw=0.9, ls=(0, (2, 2)), zorder=3)
    ax.add_patch(FancyBboxPatch((69.9, 19.6), 5.2, 4.0, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor=TEAL, edgecolor="none", zorder=5))
    ax.text(72.5, 21.6, "h", ha="center", va="center", fontsize=6.5, color="white",
            fontweight="bold", zorder=6)

    ax.text(1.5, 3.0, "Shared backbone: Qwen3.5-9B (4-bit) · structured JSON output · BGE-M3 embeddings",
            fontsize=5.9, color=MUTED)

    # ---------------- panel b ----------------
    ax2 = fig.add_axes([0, 0.0, 1, 0.395])
    ax2.set_xlim(0, 100); ax2.set_ylim(0, 100); ax2.axis("off")
    ax2.text(1, 96, "b", fontsize=12, fontweight="bold", color=INK, va="top")
    ax2.text(5.5, 95.6, "Hyperedge-aware mechanism explanation with trajectory audit",
             fontsize=9, fontweight="bold", va="top")

    y0, h0 = 62, 16
    rbox(ax2, 1.5, y0, 9.0, h0, "Research\nquestion", fc="#F4F6F8", ec=MUTED, fs=6.3)
    rbox(ax2, 15.0, y0, 11.5, h0, "Intent\nrecognition", fc="#EAF0F6", ec=BLUE, fs=6.2)
    rbox(ax2, 30.5, y0, 19.0, h0, "", fc="#E8F0EE", ec=TEAL, fs=6.2)
    ax2.text(40.0, y0 + 13.7, "Hybrid neighbourhood retrieval", ha="center", fontsize=6.0,
             color=INK, fontweight="bold")
    rbox(ax2, 31.6, y0 + 5.6, 8.2, 4.9, "graph\ntraversal", fc="white", ec=TEAL, fs=5.4)
    rbox(ax2, 40.3, y0 + 5.6, 8.2, 4.9, "semantic\nsearch", fc="white", ec=TEAL, fs=5.4)
    ax2.text(40.0, y0 + 2.7, "RRF fusion → top-k", ha="center", fontsize=5.8, color=TEAL)
    rbox(ax2, 53.5, y0, 13.5, h0, "Mechanism\nexplanation\nbinary + hyperedge", fc="#EAF0F6", ec=BLUE, fs=5.9)
    rbox(ax2, 71.0, y0, 14.0, h0, "Trajectory audit\nsupport + provenance", fc="#E8F0EE", ec=TEAL, fs=5.9)
    rbox(ax2, 88.5, y0, 10.0, h0, "Explanation\nwith evidence", fc="#F7F3E9", ec=AMBER, fs=6.0)

    arr(ax2, (10.7, y0 + h0 / 2), (14.8, y0 + h0 / 2))
    arr(ax2, (26.7, y0 + h0 / 2), (30.3, y0 + h0 / 2))
    arr(ax2, (49.7, y0 + h0 / 2), (53.3, y0 + h0 / 2))
    arr(ax2, (67.2, y0 + h0 / 2), (70.8, y0 + h0 / 2))

    dx, dy = 78.5, 42.0
    ax2.add_patch(Polygon([(dx, dy + 7.4), (dx + 8.0, dy), (dx, dy - 7.4), (dx - 8.0, dy)],
                          closed=True, facecolor="white", edgecolor=TEAL, lw=1.0, zorder=2))
    ax2.text(dx, dy + 1.6, "support ≥ 0.6", ha="center", va="center", fontsize=5.8, color=INK)
    ax2.text(dx, dy - 2.4, "and entailed?", ha="center", va="center", fontsize=5.8, color=INK)
    arr(ax2, (77.5, y0), (78.4, dy + 7.7), color=TEAL)
    arr(ax2, (86.7, dy + 1.0), (88.7, y0 - 0.2), color=TEAL)
    ax2.text(88.2, 55.0, "yes", fontsize=5.9, color=TEAL, ha="left")

    rbox(ax2, 51.5, 12.0, 20.5, 14.0, "", fc="#F2EFF6", ec=PURPLE, fs=6.0)
    ax2.text(52.8, 23.6, "Root-cause analysis", fontsize=5.9, color=INK, fontweight="bold")
    ax2.text(52.8, 17.4, "fragment diagnosis ·\nneighbourhood probing", fontsize=5.6, color=MUTED, linespacing=1.4)
    rbox(ax2, 78.5, 12.0, 14.5, 14.0, "Refinement of\nexplanation", fc="#F2EFF6", ec=PURPLE, fs=5.9)
    arr(ax2, (dx, dy - 7.7), (dx, 26.4), color=PURPLE, ls=(0, (3, 2)))
    ax2.text(dx + 0.8, 28.2, "no", fontsize=5.9, color=PURPLE)
    arr(ax2, (72.2, 19.0), (78.3, 19.0), color=PURPLE)
    arr(ax2, (78.5, 24.8), (60.0, y0 - 0.5), color=PURPLE, rad=0.20, ls=(0, (3, 2)))
    ax2.text(66.0, 51.0, "≤ 3 iterations", fontsize=5.8, color=PURPLE, ha="center", style="italic")

    ax2.text(1.5, 3.0, "Every assertion is labelled supported or unsupported, and internal or external; unsupported assertions seed the next round.",
             fontsize=5.9, color=MUTED)

    fig.savefig(os.path.join(OUT, "fig1_framework.png"))
    plt.close(fig)


TYPE_COLORS = {"DISEASE": RED, "PHENOTYPE": AMBER, "ANATOMY": BLUE, "CELL": TEAL, "PROCESS": PURPLE}


def fig2():
    fig = plt.figure(figsize=(7.2, 3.05))
    axa = fig.add_axes([0.005, 0.02, 0.36, 0.92]); axa.set_xlim(0, 100); axa.set_ylim(0, 100); axa.axis("off")
    axb = fig.add_axes([0.40, 0.02, 0.235, 0.92]); axb.set_xlim(0, 100); axb.set_ylim(0, 100); axb.axis("off")
    axc = fig.add_axes([0.665, 0.16, 0.325, 0.68])

    # (a) one hyperedge
    axa.text(0, 98, "a", fontsize=12, fontweight="bold", va="top")
    axa.text(10, 97, "One hyperedge, four entities", fontsize=9, fontweight="bold", va="top")
    ents = [("SANS", "DISEASE", 50, 76), ("optic disc\nedema", "PHENOTYPE", 18, 50),
            ("choroidal\nfolds", "PHENOTYPE", 82, 50), ("globe\nflattening", "PHENOTYPE", 50, 22)]
    for name, typ, x, y in ents:
        axa.add_patch(FancyBboxPatch((x - 11, y - 5.5), 22, 11, boxstyle="round,pad=0,rounding_size=2.2",
                                     facecolor="white", edgecolor=TYPE_COLORS[typ], lw=1.1, zorder=3))
        axa.text(x, y + 1.1, name, ha="center", va="center", fontsize=6.2, color=INK, zorder=4, linespacing=1.15)
        axa.text(x, y - 3.3, typ.lower(), ha="center", va="center", fontsize=5.2, color=TYPE_COLORS[typ], zorder=4)
        arr(axa, (x, y), (50 + (x - 50) * 0.28, 47 + (y - 47) * 0.28), color=TEAL, lw=1.0, style="-", ls=(0, (2, 2)))
    axa.add_patch(Polygon([(50, 55), (59, 47), (50, 39), (41, 47)], closed=True,
                          facecolor=TEAL, edgecolor="none", zorder=5))
    axa.text(50, 47, "h1", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold", zorder=6)
    axa.text(50, 8.5, "“SANS is characterised by optic disc\nedema, choroidal folds and globe flattening.”",
             ha="center", va="center", fontsize=5.6, color=MUTED, style="italic", linespacing=1.35)

    # (b) bipartite storage
    axb.text(0, 98, "b", fontsize=12, fontweight="bold", va="top")
    axb.text(10, 97, "Bipartite storage", fontsize=9, fontweight="bold", va="top")
    ys = [86, 66, 46, 26]
    names = ["SANS", "optic disc edema", "choroidal folds", "globe flattening"]
    types = ["DISEASE", "PHENOTYPE", "PHENOTYPE", "PHENOTYPE"]
    for y, n, t in zip(ys, names, types):
        axb.add_patch(Circle((20, y), 3.0, facecolor=TYPE_COLORS[t], edgecolor="white", lw=0.7, zorder=3))
        axb.text(26, y, n, va="center", fontsize=5.5, color=INK)
        arr(axb, (23.2, y), (72, 55), color=GRID, lw=0.9, style="-")
    axb.add_patch(Polygon([(80, 63), (89, 55), (80, 47), (71, 55)], closed=True,
                          facecolor=TEAL, edgecolor="none", zorder=4))
    axb.text(80, 55, "h1", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold", zorder=5)
    axb.text(50, 4.5, "grey edges: BELONGS_TO\nentities keep their type labels;\nhyperedges are first-class nodes",
             ha="center", va="center", fontsize=5.3, color=MUTED, linespacing=1.3)

    # (c) size distribution
    sizes = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 18]
    counts = [2437, 211, 77, 51, 23, 11, 6, 3, 1, 1, 1, 1]
    x = np.arange(len(sizes))
    cols = [BLUE if s == 3 else (TEAL if s == 4 else "#9FB3C4") for s in sizes]
    axc.bar(x, counts, color=cols, edgecolor="white", lw=0.6, width=0.72)
    axc.set_yscale("log")
    axc.set_xticks(x)
    axc.set_xticklabels(sizes, fontsize=6.3)
    axc.set_xlabel("Entities per hyperedge", fontsize=7)
    axc.set_ylabel("Hyperedges (log scale)", fontsize=7)
    axc.set_title("c   Hyperedge size", loc="left", fontweight="bold", fontsize=9)
    for xi, c in zip(x[:4], counts[:4]):
        axc.text(xi, c * 1.18, f"{c}", ha="center", fontsize=5.6, color=INK)
    clean(axc, grid_axis="y")
    axc.text(0.98, 0.96,
             "2,823 hyperedges\n76.2% of entities take part\n13.7% have ≥ 4 entities",
             transform=axc.transAxes, ha="right", va="top", fontsize=5.6, color=MUTED,
             linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRID, lw=0.6))
    axc.set_ylim(0.7, 8000)

    fig.savefig(os.path.join(OUT, "fig2_hypergraph.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    print("ok")
