"""用 table6 的逐题数据生成小提琴图（图 5）：(a) 断言支持率 (b) 贝叶斯惊奇度。

输入默认取 ``%TEMP%/t6.json``（评测脚本导出的逐题结果），可用环境变量
``TABLE6_JSON`` 覆盖；输出固定到 ``output/stats/``。
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("TABLE6_JSON") or Path(os.environ["TEMP"]) / "t6.json")
OUT = ROOT / "output" / "stats" / "fig5_per_question_distribution.png"

METHODS = ["none", "rag", "lightrag", "binary", "hyper", "web"]
LABELS = [
    "None\n(closed-book)",
    "Vector\nretrieval",
    "LightRAG",
    "Binary\nrelations",
    "Full\nhypergraph",
    "Web\nsearch",
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(SRC.read_text(encoding="utf-8"))
    sup, sur = {}, {}
    for m in METHODS:
        s = d["summary"][m]
        vals = [v for v in (s["structural"].get("values") or []) if isinstance(v, (int, float))]
        sup[m] = vals
        sv = [v for v in (s["surprise"].get("per_query") or []) if isinstance(v, (int, float))]
        sur[m] = sv
        print(
            f"{m:<9} 支持率 n={len(vals)} 均值={np.mean(vals) if vals else float('nan'):.3f} | "
            f"惊奇度 n={len(sv)} 均值={np.mean(sv) if sv else float('nan'):.3f}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=300)

    for ax, data, title, ylab in (
        (axes[0], sup, "(a) Assertion support rate", "Support rate"),
        (axes[1], sur, "(b) Bayesian surprise", "Normalized surprise"),
    ):
        series = [data[m] for m in METHODS]
        pos = np.arange(1, len(METHODS) + 1)
        keep = [i for i, s in enumerate(series) if len(s) >= 2]
        series2 = [series[i] for i in keep]
        pos2 = pos[keep]
        parts = ax.violinplot(
            series2, positions=pos2, widths=0.75, showextrema=False, showmedians=False
        )
        for pc in parts["bodies"]:
            pc.set_facecolor("#4C78A8")
            pc.set_alpha(0.30)
            pc.set_edgecolor("#2F4A6B")
            pc.set_linewidth(0.6)
        ax.boxplot(
            series2,
            positions=pos2,
            widths=0.16,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", lw=1.0),
            boxprops=dict(facecolor="white", edgecolor="#2F4A6B", lw=0.7),
            whiskerprops=dict(color="#2F4A6B", lw=0.7),
            capprops=dict(color="#2F4A6B", lw=0.7),
        )
        rng = np.random.default_rng(0)
        for p, s in zip(pos2, series2):
            jitter = rng.uniform(-0.11, 0.11, size=len(s))
            ax.scatter(p + jitter, s, s=4, color="#C44E52", alpha=0.45, linewidths=0, zorder=3)
            ax.plot([p - 0.22, p + 0.22], [np.mean(s)] * 2, color="#E45756", lw=1.2, zorder=4)
        ax.set_xticks(pos)
        ax.set_xticklabels(LABELS, fontsize=6.5)
        ax.set_title(title, fontsize=8, pad=4)
        ax.set_ylabel(ylab, fontsize=7)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlim(0.4, len(METHODS) + 0.6)

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n已输出 {OUT}（{OUT.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
