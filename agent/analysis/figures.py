"""
figures.py — 论文级图表生成（matplotlib）

每张图同时导出 SVG / PDF（矢量，Word/LaTeX 首选）与 PNG（位图，便于预览与投稿），
默认画小提琴 + 内嵌箱线 + 逐观测散点，避免均值相同但分布不同时误读。

图内文字默认用英文（论文正文为英文），以免中文字体缺失渲染成豆腐块；
需要中文标签时把 ``FONT_FAMILY`` 设为系统里可用的中文字体。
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

SOURCE_COLORS = {
    "internal": "#4a8f6d",
    "external": "#c98b3a",
    "none": "#b5b5b5",
}

SOURCE_LABELS = {
    "internal": "Internal (KG + source text)",
    "external": "External (literature / web / DB)",
    "none": "Unsupported",
}


def _mpl():
    """延迟导入 matplotlib，并统一 RC 参数。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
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
        }
    )
    if FONT_FAMILY:
        plt.rcParams["font.family"] = FONT_FAMILY
        plt.rcParams["axes.unicode_minus"] = False
    return plt


def save_figure(
    fig, out_dir: Path, name: str, formats: Sequence[str] = ("svg", "pdf", "png")
) -> Dict[str, str]:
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

    默认不画逐观测散点（观测一多就糊成一片，反而看不出分布形态），``show_points=True``
    可以要回。默认按方法分组，``label_map`` / ``color_map`` 可换成别的分组维度
    （例如按条目类型 entity/binary/hyperedge 展示质量指标分布）。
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
    parts = ax.violinplot(
        data,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for i, body in enumerate(parts["bodies"]):
        color = colors.get(methods[i], "#7a7a7a")
        body.set_facecolor(color)
        body.set_alpha(0.32)
        body.set_edgecolor(color)
        body.set_linewidth(1.0)

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.18,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222", "linewidth": 1.2},
        whiskerprops={"color": "#555", "linewidth": 0.8},
        capprops={"color": "#555", "linewidth": 0.8},
    )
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
            ax.scatter(
                np.full(len(vals), positions[i]) + jitter,
                vals,
                s=7,
                color="#2b2b2b",
                alpha=0.45,
                linewidths=0,
                zorder=3,
            )

    means = [float(np.mean(v)) for v in data]
    ax.scatter(
        positions,
        means,
        marker="D",
        s=18,
        color="white",
        edgecolors="#111",
        linewidths=0.8,
        zorder=4,
        label="mean",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels([labels.get(m, m) for m in methods], rotation=0, ha="center")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="lower right")

    for i, vals in enumerate(data):
        ax.annotate(
            f"n={len(vals)}",
            (positions[i], ax.get_ylim()[0]),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=7,
            color="#666",
        )

    fig.tight_layout()
    paths = save_figure(fig, out_dir, name)
    plt.close(fig)
    return paths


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
        err = np.array(
            [
                [max(0.0, v - float(lo)) for v, lo in zip(vals, lows)],
                [max(0.0, float(hi) - v) for v, hi in zip(vals, highs)],
            ]
        )

    fig, ax = plt.subplots(figsize=(max(3.0, 1.1 * len(methods) + 1.2), 3.2))
    positions = np.arange(len(methods))
    colors = [METHOD_COLORS.get(m, "#7a7a7a") for m in methods]
    ax.bar(
        positions,
        vals,
        width=0.6,
        color=colors,
        alpha=0.85,
        edgecolor="#333",
        linewidth=0.7,
        yerr=err,
        capsize=3.5,
        error_kw={"elinewidth": 0.9, "ecolor": "#444"},
    )

    for i, (v, m) in enumerate(zip(vals, methods)):
        n = per_method_stats[m].get("n")
        label = f"{v:.3f}" + (f"\nn={n}" if n else "")
        ax.annotate(
            label, (positions[i], min(v + 0.03, ylim[1])), ha="center", fontsize=7.5, color="#222"
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABELS_EN.get(m, m) for m in methods])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    fig.tight_layout()
    paths = save_figure(fig, out_dir, name)
    plt.close(fig)
    return paths


def source_stacked_bar(
    per_method_counts: Dict[str, Dict[str, int]],
    title: str,
    out_dir: Path,
    name: str,
) -> Dict[str, str]:
    """各方法断言的依据来源构成（内部 / 外部 / 无依据，堆叠百分比柱状图）。"""
    plt = _mpl()
    methods = [m for m, c in per_method_counts.items() if sum(c.values()) > 0]
    if not methods:
        logger.info("[Figures] %s: 无数据，跳过", name)
        return {}

    order = ["internal", "external", "none"]
    fig, ax = plt.subplots(figsize=(max(3.4, 1.15 * len(methods) + 1.4), 3.4))
    positions = np.arange(len(methods))
    bottoms = np.zeros(len(methods))

    for q in order:
        vals = np.array(
            [
                per_method_counts[m].get(q, 0) / max(1, sum(per_method_counts[m].values()))
                for m in methods
            ]
        )
        ax.bar(
            positions,
            vals,
            bottom=bottoms,
            width=0.6,
            color=SOURCE_COLORS[q],
            edgecolor="white",
            linewidth=0.6,
            label=SOURCE_LABELS[q],
        )
        bottoms += vals

    for i, m in enumerate(methods):
        total = sum(per_method_counts[m].values())
        ax.annotate(f"n={total}", (positions[i], 1.02), ha="center", fontsize=7.5, color="#444")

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


def surprise_distribution(
    per_method_values: Dict[str, Sequence[float]],
    title: str,
    out_dir: Path,
    name: str,
) -> Dict[str, str]:
    """各方法的惊奇度分布（小提琴图）。"""
    return violin_by_method(
        per_method_values,
        ylabel="Normalised Bayesian surprise",
        title=title,
        out_dir=out_dir,
        name=name,
        ylim=(0.0, 1.05),
    )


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
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.9 * nrows), squeeze=False)

    for idx, panel in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        values = panel["values"]
        methods = [m for m, v in values.items() if _clean(v)]
        data = [_clean(values[m]) for m in methods]
        positions = np.arange(1, len(methods) + 1)

        parts = ax.violinplot(
            data,
            positions=positions,
            widths=0.72,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for i, body in enumerate(parts["bodies"]):
            color = METHOD_COLORS.get(methods[i], "#7a7a7a")
            body.set_facecolor(color)
            body.set_alpha(0.3)
            body.set_edgecolor(color)

        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.16,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222", "linewidth": 1.0},
            whiskerprops={"color": "#555", "linewidth": 0.8},
            capprops={"color": "#555", "linewidth": 0.8},
        )
        for i, box in enumerate(bp["boxes"]):
            color = METHOD_COLORS.get(methods[i], "#7a7a7a")
            box.set_facecolor(color)
            box.set_alpha(0.85)
            box.set_edgecolor("#333")
            box.set_linewidth(0.7)
        # 不画逐观测散点：观测数一多就糊成一片，小提琴轮廓 + 内嵌箱线已表达分布形态。

        ax.set_xticks(positions)
        ax.set_xticklabels([METHOD_LABELS_EN.get(m, m) for m in methods], rotation=18, ha="right")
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


def metrics_overview(
    groups: Sequence[str],
    metrics_by_group: Dict[str, Dict[str, Dict[str, float]]],
    item_labels: Dict[str, str],
    metric_labels: Dict[str, str],
    out_dir: Path,
    name: str,
    item_colors: Optional[Dict[str, str]] = None,
    title: str = "",
) -> Dict[str, str]:
    """把各配置 × 三维指标 × 三种条目压到一张图里：三张折线 + 一张数量。

    ``metrics_by_group``: ``{指标: {组: {条目类型: {"mean": float, "std": float}}}}``；
    数量通过同一个字典的 ``"count"`` 伪指标传入。同一面板里三条线分别是实体 / 二元
    关系 / 超边，误差棒为标准差；数量也进图，避免把质量高误读成条目少。
    """
    plt = _mpl()
    colors = item_colors or {"entity": "#4c72b0", "binary": "#dd8452", "hyperedge": "#55a868"}
    panels = list(metrics_by_group.keys())
    if not panels:
        logger.info("[Figures] %s: 无数据，跳过", name)
        return {}

    ncols = 2
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.4 * nrows), squeeze=False)

    xs = np.arange(len(groups))
    for idx, key in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        per_group = metrics_by_group[key]
        for item_type, color in colors.items():
            means, stds = [], []
            for g in groups:
                cell = (per_group.get(g) or {}).get(item_type) or {}
                means.append(cell.get("mean"))
                stds.append(cell.get("std") or 0.0)
            if all(m is None for m in means):
                continue
            ax.errorbar(
                xs,
                means,
                yerr=stds,
                marker="o",
                markersize=4,
                linewidth=1.4,
                capsize=2.5,
                color=color,
                label=item_labels.get(item_type, item_type),
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(list(groups), rotation=30, ha="right", fontsize=8)
        ax.set_title(metric_labels.get(key, key), fontsize=10)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.tick_params(labelsize=8)

    for extra in range(len(panels), nrows * ncols):
        axes[extra // ncols][extra % ncols].axis("off")

    axes[0][0].legend(fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    paths = save_figure(fig, out_dir, name)
    plt.close(fig)
    return paths


__all__ = [
    "save_figure",
    "violin_by_method",
    "bar_with_ci",
    "source_stacked_bar",
    "surprise_distribution",
    "metrics_grid",
    "metrics_overview",
    "METHOD_LABELS_EN",
    "METHOD_COLORS",
    "SOURCE_COLORS",
    "SOURCE_LABELS",
    "FONT_FAMILY",
]
