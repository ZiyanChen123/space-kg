#!/usr/bin/env python
"""figure_ablation_overview.py — 论文 Figure 4：消融实验汇总图（a 分布 + b 增量）。

- **(a) 质量分数分布**：Q1~Q8 八个配置下，实体 / 二元关系 / 超边的**综合质量分**
  （``compute_quality_score``：三维等权平均）分布，小提琴 + 内嵌箱线。
- **(b) 模块增量贡献**：对每个后处理模块做"留一"对比 —— 把该模块从完整配置 Q8 里拿掉
  （迭代修正 → Q4、冲突解决 → Q7、语义去重 → Q6），用 **Q8 减去去掉后的均值** 作为该模块
  对综合质量分的增量贡献。留一法比"逐个累加"更不容易受顺序影响。
  统计显著性见图 5（这里只画效应大小，不重复标星号）。

数据取自全局知识超图（论文表格同一口径）。**不做耗时 / Token 分解**（那些统计不了）。

用法::

    python scripts/figures/figure_ablation_overview.py -o output/stats
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # E402: 入口脚本先补 sys.path 再导入 agent

from agent.analysis import figures as figmod  # noqa: E402
from agent.analysis.kg_stats import (  # noqa: E402
    QUALITY_METRICS,
    iter_items,
    load_kg,
    quality_value,
)
from agent.config import compute_quality_score  # noqa: E402
from src.kgstore import existing_kg_path  # noqa: E402

CFGS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
ITEM_ORDER = ("entity", "binary", "hyperedge")

#: 图内文字。论文用英文标签（表格题注本来就是英文），`--lang zh` 可切回中文。
LABELS = {
    "en": {
        "item": {"entity": "Entity", "binary": "Binary relation", "hyperedge": "Hyperedge"},
        "xlabel": "Configuration",
        "ylabel": "Composite quality score",
        "panel_a": "(a) Quality score distribution",
        "panel_b": "(b) Per-module contribution (leave-one-out)",
        "bylabel": "Δ composite quality  (Q8 - without the module)",
        "legend": ["Iterative correction", "Conflict resolution", "Semantic dedup"],
    },
    "zh": {
        "item": {"entity": "实体", "binary": "二元关系", "hyperedge": "超边"},
        "xlabel": "配置",
        "ylabel": "综合质量分",
        "panel_a": "(a) 各配置的质量分数分布",
        "panel_b": "(b) 模块增量贡献（留一）",
        "bylabel": "Δ 综合质量分（Q8 − 去掉该模块）",
        "legend": ["迭代修正", "冲突解决", "语义去重"],
    },
}

#: 留一：把该模块从完整配置 Q8 里拿掉后的配置（下标与 LABELS[...]["legend"] 对应）
LEAVE_ONE = ["Q4", "Q7", "Q6"]


def scores(kg: Dict[str, Any], item_type: str) -> List[float]:
    """该类条目的综合质量分（三维齐全才计入）。"""
    out = []
    for it in iter_items(kg, item_type):
        vals = [quality_value(it, m) for m in QUALITY_METRICS]
        if any(v is None for v in vals):
            continue
        out.append(compute_quality_score(vals[0], vals[1], vals[2]))
    return out


def _violin(ax, datasets, labels, title, ylabel):
    positions = np.arange(1, len(datasets) + 1)
    parts = ax.violinplot(
        datasets,
        positions=positions,
        widths=0.75,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor("#7a9cc6")
        body.set_alpha(0.35)
        body.set_edgecolor("#4a6f9c")
        body.set_linewidth(0.9)
    bp = ax.boxplot(
        datasets,
        positions=positions,
        widths=0.16,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222", "linewidth": 1.1},
        whiskerprops={"color": "#555", "linewidth": 0.8},
        capprops={"color": "#555", "linewidth": 0.8},
    )
    for box in bp["boxes"]:
        box.set_facecolor("#4a6f9c")
        box.set_alpha(0.85)
        box.set_edgecolor("#333")
        box.set_linewidth(0.6)
    ax.scatter(
        positions,
        [float(np.mean(d)) for d in datasets],
        marker="D",
        s=12,
        color="white",
        edgecolors="#111",
        linewidths=0.7,
        zorder=4,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=45, ha="right")
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_ylim(0.30, 1.02)


def main() -> int:
    ap = argparse.ArgumentParser(description="论文 Figure 4：消融实验汇总图（a 分布 + b 增量）")
    ap.add_argument("--dir", default="data/cluster_backup_kgglobal", help="全局 KG 所在目录")
    ap.add_argument("-o", "--out", default="output/stats")
    ap.add_argument("--lang", choices=("en", "zh"), default="en", help="图内文字语言")
    ap.add_argument(
        "--font", default=None, help="字体名；不传则 en 用 matplotlib 默认、zh 用微软雅黑"
    )
    ap.add_argument("--prefix", default="Q", help="配置名前缀")
    args = ap.parse_args()

    root = ROOT / args.dir
    kgs: Dict[str, Dict[str, Any]] = {}
    for c in CFGS:
        p = existing_kg_path(root / f"kg_global_{c}.db")
        if p is None:
            print(f"[WARN] 缺 {root / f'kg_global_{c}.json'}，跳过")
            continue
        kgs[c] = load_kg(p)
    if not kgs:
        print("[ERR] 没有可用的全局 KG")
        return 1
    cfgs = [c for c in CFGS if c in kgs]

    per_cfg = {c: {t: scores(kgs[c], t) for t in ITEM_ORDER} for c in cfgs}

    L = LABELS[args.lang]
    figmod.FONT_FAMILY = args.font or (None if args.lang == "en" else "Microsoft YaHei")
    plt = figmod._mpl()

    fig = plt.figure(figsize=(9.8, 3.2))
    outer = fig.add_gridspec(
        1, 2, width_ratios=[3.0, 1.3], wspace=0.34, top=0.80, bottom=0.16, left=0.07, right=0.985
    )
    left = outer[0].subgridspec(1, 3, wspace=0.16)
    axes = [fig.add_subplot(left[0, i]) for i in range(3)]
    for i, t in enumerate(ITEM_ORDER):
        _violin(
            axes[i],
            [per_cfg[c][t] for c in cfgs],
            cfgs,
            f"{L['item'][t]} (n={len(per_cfg[cfgs[-1]][t])})",
            L["ylabel"] if i == 0 else "",
        )
    fig.text(0.07, 0.945, L["panel_a"], fontsize=10, va="top")

    # ---- (b) 模块增量贡献 ----
    axb = fig.add_subplot(outer[1])
    x = np.arange(len(LEAVE_ONE))
    width = 0.26
    colors = {"entity": "#5b8ff9", "binary": "#e8913a", "hyperedge": "#5fbf8f"}
    for k, t in enumerate(ITEM_ORDER):
        deltas = []
        for cfg_wo in LEAVE_ONE:
            m_full = float(np.mean(per_cfg["Q8"][t]))
            m_wo = float(np.mean(per_cfg[cfg_wo][t])) if cfg_wo in per_cfg else np.nan
            deltas.append(m_full - m_wo)
        axb.bar(
            x + (k - 1) * width,
            deltas,
            width,
            label=L["item"][t],
            color=colors[t],
            edgecolor="#333",
            linewidth=0.5,
        )
        for xi, d in zip(x + (k - 1) * width, deltas):
            axb.annotate(
                f"{d:+.3f}",
                (xi, d),
                textcoords="offset points",
                xytext=(0, 2 if d >= 0 else -8),
                ha="center",
                fontsize=6,
                color="#333",
            )
    axb.axhline(0, color="#444", linewidth=0.8)
    axb.set_xticks(x)
    axb.set_xticklabels(L["legend"], fontsize=7.5, rotation=22, ha="right")
    axb.set_ylabel(L["bylabel"], fontsize=8.5)
    axb.set_title(L["panel_b"], fontsize=10, pad=8)
    axb.legend(fontsize=7, loc="upper right")
    lo = min(0.0, axb.get_ylim()[0])
    axb.set_ylim(lo - 0.002, axb.get_ylim()[1] * 1.12)

    paths = figmod.save_figure(
        fig, ROOT / args.out, "fig4_ablation_overview", formats=("png", "svg", "pdf")
    )
    for fmt, p in paths.items():
        print(f"  {fmt:4} -> {p}")
    print("\n(b) per-module contribution (Q8 - without the module):")
    for i, cfg_wo in enumerate(LEAVE_ONE):
        row = "  %-22s " % L["legend"][i]
        for t in ITEM_ORDER:
            d = float(np.mean(per_cfg["Q8"][t])) - float(np.mean(per_cfg[cfg_wo][t]))
            row += f"{L['item'][t]} {d:+.4f}  "
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
