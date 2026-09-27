"""
figures.py — 论文级图表生成（matplotlib）

设计目标
--------
- **可直接进论文**：同时输出 **SVG**（矢量，Word/LaTeX 首选）、**PDF**（矢量）与
  **PNG**（300 dpi 位图，便于预览与投稿系统）。
- **能看方差与分布**：默认画**小提琴图 + 内嵌箱线 + 每个观测的散点**，
  而不是只画一根柱子 —— 平均值相同时分布可能完全不同。
- 无新依赖：只用 matplotlib（已验证 3.10.9 可用）。

字体说明
--------
图内文字默认用**英文**（论文正文为英文），以免中文字体缺失导致豆腐块。
如需中文标签，把 ``FONT_FAMILY`` 设为系统里可用的中文字体（如
``Microsoft YaHei`` / ``SimHei`` / ``Noto Sans CJK SC``）。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

#: 中文字体（若需中文标签，改成系统可用字体名）
FONT_FAMILY: Optional[str] = None

METHOD_LABELS_EN = {
    "web": "Web search",
    "rag": "Vector RAG",
    "binary": "Binary only",
    "hyper": "Full hypergraph",
}

#: 与前端/论文一致的方法配色（色盲友好）
METHOD_COLORS = {
    "web": "#8c8c8c",
    "rag": "#5b8db8",
    "binary": "#c98b3a",
    "hyper": "#4a8f6d",
}

QUADRANT_COLORS = {
    "potential_novel": "#4a8f6d",
    "known": "#5b8db8",
    "externally_only": "#c98b3a",
    "unsupported": "#b5b5b5",
}

QUADRANT_LABELS = {
    "potential_novel": "Internally supported,\nexternally unknown",
    "known": "Supported both sides",
    "externally_only": "External only\n(KG missed)",
    "unsupported": "Unsupported",
}


def _mpl():
    """延迟导入 matplotlib，并统一 RC 参数。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 140,
        # 位图导出 600 dpi：论文排版与汇报投影都要经得起放大，300 dpi 在 4K 屏上偏软。
        # SVG / PDF 是矢量，与这个值无关。
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })
    if FONT_FAMILY:
        plt.rcParams["font.family"] = FONT_FAMILY
        plt.rcParams["axes.unicode_minus"] = False
    return plt


def save_figure(fig, out_dir: Path, name: str,
                formats: Sequence[str] = ("svg", "pdf", "png")) -> Dict[str, str]:
    """把图保存为多种格式，返回 {格式: 路径}。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        try:
            fig.savefig(p, format=fmt)
            paths[fmt] = str(p)
        except Exception as exc:  # 单格式失败不应影响其它格式
            logger.warning("[Figures] 保存 %s 失败: %s", p.name, exc)
    return paths


def _clean(values: Sequence[Any]) -> List[float]:
    out: List[float] = []
    for v in values or []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not np.isnan(f):
            out.append(f)
    return out


# ----------------------------------------------------------------------
# 图 1：各方法指标分布（小提琴 + 箱线 + 散点）
# ----------------------------------------------------------------------

def violin_by_method(
    per_method_values: Dict[str, Sequence[float]],
    ylabel: str,
    title: str,
    out_dir: Path,
    name: str,
    ylim: Optional[tuple] = None,
    show_points: bool = False,
    seed: int = 42,
    label_map: Optional[Dict[str, str]] = None,
    color_map: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """分组对比的分布图：小提琴 + 内嵌箱线。

    默认**不画**逐观测散点 —— 观测一多就糊成一片，反而看不出分布形态。
    ``show_points=True`` 可以要回散点（少数观测时才有意义）。

    默认按"方法"分组（web/rag/binary/hyper）。``label_map`` / ``color_map`` 允许换成
    别的分组维度（例如按条目类型 entity/binary/hyperedge 展示质量指标分布）。
    """
    labels = METHOD_LABELS_EN if label_map is None else label_map
    colors = METHOD_COLORS if color_map is None else color_map
    plt = _mpl()
    methods = [m for m, v in per_method_values.items() if _clean(v)]
    if not methods:
        logger.info("[Figures] %s: 无数据，跳过", name)
        return {}

    data = [_clean(per_method_values[m]) for m in methods]
    fig, ax = plt.subplots(figsize=(max(3.4, 1.15 * len(methods) + 1.4), 3.4))

    positions = np.arange(1, len(methods) + 1)
    parts = ax.violinplot(data, positions=positions, widths=0.72,
                          showmeans=False, showmedians=False, showextrema=False)
    for i, body in enumerate(parts["bodies"]):
        color = colors.get(methods[i], "#7a7a7a")
        body.set_facecolor(color)
        body.set_alpha(0.32)
        body.set_edgecolor(color)
        body.set_linewidth(1.0)

    bp = ax.boxplot(data, positions=positions, widths=0.18, patch_artist=True,
                    showfliers=False, medianprops={"color": "#222", "linewidth": 1.2},
                    whiskerprops={"color": "#555", "linewidth": 0.8},
                    capprops={"color": "#555", "linewidth": 0.8})
    for i, box in enumerate(bp["boxes"]):
        color = colors.get(methods[i], "#7a7a7a")
        box.set_facecolor(color)
        box.set_alpha(0.85)
        box.set_edgecolor("#333")
        box.set_linewidth(0.7)

    if show_points:
        rng = np.random.default_rng(seed)
        for i, vals in enumerate(data):
            jitter = rng.uniform(-0.10, 0.10, size=len(vals))
            ax.scatter(np.full(len(vals), positions[i]) + jitter, vals,
                       s=7, color="#2b2b2b", alpha=0.45, linewidths=0, zorder=3)

    means = [float(np.mean(v)) for v in data]
    ax.scatter(positions, means, marker="D", s=18, color="white",
               edgecolors="#111", linewidths=0.8, zorder=4,
               label="mean")

    ax.set_xticks(positions)
    ax.set_xticklabels([labels.get(m, m) for m in methods],
                       rotation=0, ha="center")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="lower right")

    for i, vals in enumerate(data):
        ax.annotate(f"n={len(vals)}", (positions[i], ax.get_ylim()[0]),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=7, color="#666")

    fig.tight_layout()
    paths = save_figure(fig, out_dir, name)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------
# 图 2：比例指标 + 置信区间
# ----------------------------------------------------------------------

def bar_with_ci(
    per_method_stats: Dict[str, Dict[str, Any]],
    ylabel: str,
    title: str,
    out_dir: Path,
    name: str,
    value_key: str = "rate",
    lo_key: str = "ci_low",
    hi_key: str = "ci_high",
    ylim: tuple = (0.0, 1.0),
) -> Dict[str, str]:
    """柱状图 + 误差棒（用于达标率这类比例指标，误差棒为 Wilson CI）。"""
    plt = _mpl()
    methods = [m for m, s in per_method_stats.items() if s.get(value_key) is not None]
    if not methods:
        logger.info("[Figures] %s: 无数据，跳过", name)
        return {}

    vals = [float(per_method_stats[m][value_key]) for m in methods]
    lows = [per_method_stats[m].get(lo_key) for m in methods]
    highs = [per_method_stats[m].get(hi_key) for m in methods]
    err = None
    if all(v is not None for v in lows) and all(v is not None for v in highs):
        err = np.array([[max(0.0, v - float(lo)) for v, lo in zip(vals, lows)],
                        [max(0.0, float(hi) - v) for v, hi in zip(vals, highs)]])

    fig, ax = plt.subplots(figsize=(max(3.0, 1.1 * len(methods) + 1.2), 3.2))
    positions = np.arange(len(methods))
    colors = [METHOD_COLORS.get(m, "#7a7a7a") for m in methods]
    ax.bar(positions, vals, width=0.6, color=colors, alpha=0.85,
           edgecolor="#333", linewidth=0.7,
           yerr=err, capsize=3.5, error_kw={"elinewidth": 0.9, "ecolor": "#444"})

    for i, (v, m) in enumerate(zip(vals, methods)):
        n = per_method_stats[m].get("n")
        label = f"{v:.3f}" + (f"\nn={n}" if n else "")
        ax.annotate(label, (positions[i], min(v + 0.03, ylim[1])),
                    ha="center", fontsize=7.5, color="#222")

    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABELS_EN.get(m, m) for m in methods])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    fig.tight_layout()
    paths = save_figure(fig, out_dir, name)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------
# 图 3：新颖性象限（堆叠柱）
# ----------------------------------------------------------------------

def quadrant_stacked_bar(
    per_method_counts: Dict[str, Dict[str, int]],
    title: str,
    out_dir: Path,
    name: str,
) -> Dict[str, str]:
    """各方法断言的「新颖性象限」构成（堆叠百分比柱状图）。"""
    plt = _mpl()
    methods = [m for m, c in per_method_counts.items() if sum(c.values()) > 0]
    if not methods:
        logger.info("[Figures] %s: 无数据，跳过", name)
        return {}

    order = ["potential_novel", "known", "externally_only", "unsupported"]
    fig, ax = plt.subplots(figsize=(max(3.4, 1.15 * len(methods) + 1.4), 3.4))
    positions = np.arange(len(methods))
    bottoms = np.zeros(len(methods))

    for q in order:
        vals = np.array([
            per_method_counts[m].get(q, 0) / max(1, sum(per_method_counts[m].values()))
            for m in methods
        ])
        ax.bar(positions, vals, bottom=bottoms, width=0.6,
               color=QUADRANT_COLORS[q], edgecolor="white", linewidth=0.6,
               label=QUADRANT_LABELS[q].replace("\n", " "))
        bottoms += vals

    for i, m in enumerate(methods):
        total = sum(per_method_counts[m].values())
        ax.annotate(f"n={total}", (positions[i], 1.02), ha="center",
                    fontsize=7.5, color="#444")

    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABELS_EN.get(m, m) for m in methods])
    ax.set_ylabel("Share of assertions")
    ax.set_title(title)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    paths = save_figure(fig, out_dir, name)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------
# 图 4：惊奇度分布（按证据来源分组）
# ----------------------------------------------------------------------

def surprise_by_source(
    per_group_values: Dict[str, Sequence[float]],
    title: str,
    out_dir: Path,
    name: str,
) -> Dict[str, str]:
    """惊奇度分布（内部证据 vs 外部证据）。"""
    return violin_by_method(
        per_group_values,
        ylabel="Normalised Bayesian surprise",
        title=title,
        out_dir=out_dir,
        name=name,
        ylim=(0.0, 1.05),
    )


# ----------------------------------------------------------------------
# 图 5：多指标网格
# ----------------------------------------------------------------------

def metrics_grid(
    panels: Sequence[Dict[str, Any]],
    out_dir: Path,
    name: str = "metrics_grid",
    ncols: int = 2,
) -> Dict[str, str]:
    """把多个指标画成一张多面板图，便于放进论文。

    每个 panel: ``{"title", "ylabel", "values": {method: [obs]}, "ylim"?}``
    """
    plt = _mpl()
    panels = [p for p in panels if any(_clean(v) for v in (p.get("values") or {}).values())]
    if not panels:
        logger.info("[Figures] %s: 无数据，跳过", name)
        return {}

    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.9 * nrows),
                             squeeze=False)

    for idx, panel in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        values = panel["values"]
        methods = [m for m, v in values.items() if _clean(v)]
        data = [_clean(values[m]) for m in methods]
        positions = np.arange(1, len(methods) + 1)

        parts = ax.violinplot(data, positions=positions, widths=0.72,
                              showmeans=False, showmedians=False, showextrema=False)
        for i, body in enumerate(parts["bodies"]):
            color = METHOD_COLORS.get(methods[i], "#7a7a7a")
            body.set_facecolor(color)
            body.set_alpha(0.3)
            body.set_edgecolor(color)

        bp = ax.boxplot(data, positions=positions, widths=0.16, patch_artist=True,
                        showfliers=False, medianprops={"color": "#222", "linewidth": 1.0},
                        whiskerprops={"color": "#555", "linewidth": 0.8},
                        capprops={"color": "#555", "linewidth": 0.8})
        for i, box in enumerate(bp["boxes"]):
            color = METHOD_COLORS.get(methods[i], "#7a7a7a")
            box.set_facecolor(color)
            box.set_alpha(0.85)
            box.set_edgecolor("#333")
            box.set_linewidth(0.7)
        # 不画逐观测散点：观测数一多就糊成一片黑，反而看不清分布本身。
        # 小提琴轮廓 + 内嵌箱线已经表达了分布形态。

        ax.set_xticks(positions)
        ax.set_xticklabels([METHOD_LABELS_EN.get(m, m) for m in methods],
                           rotation=18, ha="right")
        ax.set_title(panel.get("title", ""))
        ax.set_ylabel(panel.get("ylabel", ""))
        if panel.get("ylim"):
            ax.set_ylim(*panel["ylim"])

    for extra in range(len(panels), nrows * ncols):
        axes[extra // ncols][extra % ncols].axis("off")

    fig.tight_layout()
    paths = save_figure(fig, out_dir, name)
    plt.close(fig)
    return paths


__all__ = [
    "save_figure",
    "violin_by_method",
    "bar_with_ci",
    "quadrant_stacked_bar",
    "surprise_by_source",
    "metrics_grid",
    "METHOD_LABELS_EN",
    "METHOD_COLORS",
    "FONT_FAMILY",
]
