#!/usr/bin/env python
"""figure_ablation_significance.py — 消融配对显著性检验的效应量热力图。

读 ``output/stats/`` 下两份**按轴分开**的检验报告（Holm 校正的族内比较次数 =
该轴的两两比较数，不把两个轴混进同一个族）。两种落盘布局都认：扁平的
``sig_preprocess.json``，或集群上的 ``sig_preprocess/ablation_significance.json``。

- (a) 预处理轴 ``sig_preprocess``：P4（摘要+预标注全开）对 P1/P2/P3（3 次比较）；
- (b) 后处理轴 ``sig_postprocess``：Q8（三项后处理全开）对 Q1~Q7（7 次比较，
  Q1 的配置与 P4 相同，报告里存的是 P4）。

单元格填 **Cliff's δ**（正值 = 参考配置更高），``*`` / ``**`` / ``***`` 表示
Holm–Bonferroni 校正后 p < 0.05 / 0.01 / 0.001。配色与项目其他出图一致（600 dpi、中文黑体）。

用法::

    python scripts/figures/figure_ablation_significance.py -o output/stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # E402: 入口脚本先补 sys.path 再导入 agent

from agent.analysis import figures as figmod  # noqa: E402

#: 论文里的配置名（Q1 的配置与 P4 相同，报告里存的是 P4）
PANEL_Q_COLS: List[Tuple[str, str]] = [
    ("P4", "Q1"),
    ("Q2", "Q2"),
    ("Q3", "Q3"),
    ("Q4", "Q4"),
    ("Q5", "Q5"),
    ("Q6", "Q6"),
    ("Q7", "Q7"),
]
PANEL_P_COLS: List[Tuple[str, str]] = [("P1", "P1"), ("P2", "P2"), ("P3", "P3")]

#: 图内文字。指标名在检验报告里是中文（那是给中文报告用的），画图时换英文。
LABELS = {
    "en": {
        "panel_a": "(a) Preprocessing axis:  P4 vs P1-P3",
        "panel_b": "(b) Post-processing axis:  Q8 vs Q1-Q7",
        "cbar": "Cliff's delta   (positive = reference configuration higher)",
    },
    "zh": {
        "panel_a": "(a) 预处理轴：P4 vs P1–P3",
        "panel_b": "(b) 后处理轴：Q8 vs Q1–Q7",
        "cbar": "Cliff's δ（正值 = 参考配置更高）",
    },
}

METRIC_EN = {
    "n_entity": "Entity count",
    "n_binary": "Binary count",
    "n_hyperedge": "Hyperedge count",
    "entity_confidence": "Entity confidence",
    "entity_clarity": "Entity clarity",
    "entity_relevance": "Entity relevance",
    "binary_confidence": "Binary confidence",
    "binary_clarity": "Binary clarity",
    "binary_relevance": "Binary relevance",
    "hyperedge_confidence": "Hyperedge confidence",
    "hyperedge_clarity": "Hyperedge clarity",
    "hyperedge_relevance": "Hyperedge relevance",
    "low_conf_ratio": "Low-quality ratio (confidence)",
    "low_score_ratio": "Low-quality ratio (composite)",
}


def _stars(p: Optional[float]) -> str:
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def resolve_report(indir: Path, stem: str) -> Path:
    """两种落盘布局都认。

    本脚本原来只认扁平的 ``<dir>/sig_preprocess.json``；而集群上产物是
    ``<dir>/sig_preprocess/ablation_significance.json``（每个轴一个子目录）。
    两边都在用时，写死一种就会在另一种布局上直接 FileNotFoundError ——
    实测本地能跑、集群上跑不了，就是这么来的。
    """
    flat = indir / f"{stem}.json"
    if flat.exists():
        return flat
    nested = indir / stem / "ablation_significance.json"
    if nested.exists():
        return nested
    raise FileNotFoundError(f"找不到 {stem} 的检验报告：既没有 {flat}，也没有 {nested}")


def load_report(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_matrix(
    report: Dict[str, Any], cols: List[Tuple[str, str]], lang: str = "en"
) -> Tuple[np.ndarray, List[str], List[str], List[List[str]]]:
    """→ (δ 矩阵(指标×列), 行标签, 列标签, 星号)。缺失的组合填 NaN。

    只画与论文表格对应的「数量 + 三维质量」12 项：``low_*``（低质量项占比）是罕见事件，
    两边绝大多数取值并列，Cliff's δ 会虚高到 0.4 却不显著，放进热力图会误导读者。
    """
    keys = [k for k in report["metrics"] if not k.startswith("low_")]
    labels = [(METRIC_EN.get(k, k) if lang == "en" else report["metrics"][k]["zh"]) for k in keys]
    mat = np.full((len(keys), len(cols)), np.nan)
    stars = [["" for _ in cols] for _ in keys]
    for j, (cfg, _disp) in enumerate(cols):
        block = (report["configs"] or {}).get(cfg)
        if not block:
            continue
        for i, k in enumerate(keys):
            m = block.get(k) or {}
            d = m.get("cliffs_delta")
            if d is not None:
                mat[i, j] = float(d)
            stars[i][j] = _stars(m.get("p_value_holm"))
    return mat, labels, [d for _c, d in cols], stars


def draw_panel(ax, mat, row_labels, col_labels, stars, title: str, show_rows: bool) -> None:
    vmax = max(0.35, float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 1.0)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8.5)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels if show_rows else [""] * len(row_labels), fontsize=8)
    ax.set_title(title, fontsize=10, pad=6)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isfinite(v):
                continue
            ax.text(
                j,
                i,
                f"{v:.2f}{stars[i][j]}",
                ha="center",
                va="center",
                fontsize=6.6,
                color="black" if abs(v) < 0.6 * vmax else "white",
            )
    for s in ax.spines.values():
        s.set_visible(True)
    return im


def significant_items(report: Dict[str, Any], cfg: str, alpha: float = 0.05) -> List[str]:
    """列出某个对照配置在 Holm 校正后仍显著的指标（供写正文时照抄）。

    注意别写成 ``(p or 1) < alpha``：``p_value_holm`` 恰为 ``0.0`` 时会被当成 falsy
    换掉，于是最显著的那批（往往整片 ``p_holm = 0.0``，包括所有「数量」项）反而消失。
    本函数以前就是这样，摘要里一直缺 P4 vs P1 的三个数量项。
    """
    block = (report.get("configs") or {}).get(cfg)
    if not block:
        return []
    out: List[str] = []
    for k in report["metrics"]:
        p = (block.get(k) or {}).get("p_value_holm")
        if p is None or p >= alpha:
            continue
        out.append(f"{report['metrics'][k]['zh']}(δ={block[k]['cliffs_delta']:.2f}, p={p:.4f})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="消融显著性检验的效应量热力图")
    ap.add_argument("-d", "--dir", default="output/stats", help="检验报告所在目录")
    ap.add_argument("-o", "--out", default="output/stats", help="图片输出目录")
    ap.add_argument("--lang", choices=("en", "zh"), default="en", help="图内文字语言")
    ap.add_argument(
        "--font", default=None, help="字体名；不传则 en 用 matplotlib 默认、zh 用微软雅黑"
    )
    args = ap.parse_args()

    indir = ROOT / args.dir
    main_rep = load_report(resolve_report(indir, "sig_postprocess"))
    pre_rep = load_report(resolve_report(indir, "sig_preprocess"))

    L = LABELS[args.lang]
    figmod.FONT_FAMILY = args.font or (None if args.lang == "en" else "Microsoft YaHei")
    plt = figmod._mpl()

    mat_p, labels, cols_p, stars_p = build_matrix(pre_rep, PANEL_P_COLS, args.lang)
    mat_q, _labels_q, cols_q, stars_q = build_matrix(main_rep, PANEL_Q_COLS, args.lang)
    assert labels == _labels_q, "两份报告的指标顺序不一致"

    fig = plt.figure(figsize=(9.6, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 7], wspace=0.08)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    im = draw_panel(ax1, mat_p, labels, cols_p, stars_p, L["panel_a"], show_rows=True)
    draw_panel(ax2, mat_q, labels, cols_q, stars_q, L["panel_b"], show_rows=False)
    cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.026, pad=0.015)
    cbar.set_label(L["cbar"], fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)

    paths = figmod.save_figure(
        fig, ROOT / args.out, "fig_ablation_significance", formats=("png", "svg", "pdf")
    )
    for fmt, p in paths.items():
        print(f"  {fmt:4} -> {p}")

    # 把「显著格子」汇总打印出来，便于写正文
    print("\n显著项（Holm 校正后 p < 0.05）:")
    for tag, rep, cols in (
        ("预处理轴 P4 vs", pre_rep, PANEL_P_COLS),
        ("后处理轴 Q8 vs", main_rep, PANEL_Q_COLS),
    ):
        for cfg, disp in cols:
            sig = significant_items(rep, cfg)
            print(f"  {tag} {disp}: " + ("；".join(sig) if sig else "无"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
