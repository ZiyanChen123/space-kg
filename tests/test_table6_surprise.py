"""表 6 的口径：四种方法同一评估器、逐问题一位、单一惊奇度。

锁死三件事：
1. 断言支持率与达标率的观测单位是「每问题一个值」，且四种方法序列等长（配对检验的前提）；
2. 依据来源由轨迹审计逐条标注，表 6 里按内部 / 外部 / 无依据原样报告；
3. 贝叶斯惊奇度是单一指标（只看断言 vs 看完整生成上下文），不再分内/外两行。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluation.evaluate_comparison import build_statistics, write_table6  # noqa: E402
from tests.checker import Checker  # noqa: E402

METHODS = ["web", "rag", "binary", "hyper"]
N_Q = 6


def _summary():
    """造一份四个方法的评测结果：四种方法都有轨迹审计结果。"""
    out = {}
    for i, m in enumerate(METHODS):
        kg_method = m in ("binary", "hyper")
        base = 0.30 + 0.10 * i
        out[m] = {
            "structural": {
                "assertion_support_rate": round(base, 4),
                "values": [round(base + 0.01 * j, 4) for j in range(N_Q)],
                "threshold_successes": 4,
                "n_questions": N_Q,
                "threshold_rate": round(4 / N_Q, 4),
                "source_counts": (
                    {"internal": 6, "external": 3, "none": 3}
                    if kg_method
                    else {"internal": 0, "external": 6, "none": 0}
                ),
                # 锚点覆盖率只有知识图谱两法有
                "anchor_values": (
                    [round(0.40 + 0.01 * j + 0.01 * i, 4) for j in range(N_Q)] if kg_method else []
                ),
            },
            # 惊奇度：单一指标，每问题一个值
            "surprise": {
                "per_query": [round(0.20 + 0.01 * j + 0.01 * i, 4) for j in range(N_Q)],
            },
        }
    return out


def main() -> int:
    c = Checker("表 6 统计口径")
    summary = _summary()

    stats = build_statistics(summary, threshold=0.6, bootstrap=200)

    c.check("统计结果里只有一项支持率", "assertion_support_rate" in stats, list(stats.keys()))
    c.check(
        "不再有内外两套支持率",
        "external_assertion_support_rate" not in stats
        and "internal_assertion_support_rate" not in stats,
    )
    c.check("统计结果里有单一惊奇度", "surprise" in stats, list(stats.keys()))

    sup = (stats.get("assertion_support_rate") or {}).get("distributions") or {}
    c.check("四种方法都进了支持率统计", set(sup) == set(METHODS), sorted(sup))
    c.check(
        "观测单位是每个问题一个值（不是每条断言）",
        all(d.get("n") == N_Q for d in sup.values()),
        {m: d.get("n") for m, d in sup.items()},
    )
    c.check(
        "支持率均值落在 [0,1]",
        all(0.0 <= (d.get("mean") or 0) <= 1.0 for d in sup.values()),
        {m: d.get("mean") for m, d in sup.items()},
    )

    c.check(
        "支持率带配对检验（四种方法逐位对齐）",
        bool((stats.get("assertion_support_rate") or {}).get("comparisons")),
    )
    c.check("达标率只有一项，不再是内部达标率", "threshold_rate" in stats)

    sur = (stats.get("surprise") or {}).get("distributions") or {}
    c.check("四种方法都进了惊奇度统计", set(sur) == set(METHODS), sorted(sur))
    c.check("惊奇度带配对检验", bool((stats.get("surprise") or {}).get("comparisons")))

    # ---- 表 6 渲染 ----
    tmp = Path(tempfile.mkdtemp(prefix="table6_"))
    md, csv = tmp / "table6.md", tmp / "table6.csv"
    write_table6(summary, md, csv, threshold=0.6, stats=stats)
    text = md.read_text(encoding="utf-8")

    c.check("表 6 含断言支持率行", "| 断言支持率 (mean ± SD)" in text)
    c.check("表 6 含达标率行", "达标率" in text)
    c.check("表 6 含单一惊奇度行", "贝叶斯惊奇度 (mean ± SD)" in text)
    c.check(
        "表 6 不再出现内外两行惊奇度",
        "贝叶斯惊奇度（外部证据）" not in text and "贝叶斯惊奇度（内部证据）" not in text,
    )
    c.check(
        "表 6 不再出现内部/外部断言支持率两行",
        "外部断言支持率" not in text and "内部断言支持率" not in text,
    )
    c.check("表 6 含依据来源行", "依据来源（内部·外部）" in text)
    c.check("依据来源行报出内部分类", "内部 6 (50.0%)" in text, text.splitlines()[-6:])
    c.check("表 6 写了 CSV", csv.exists() and csv.stat().st_size > 0)

    row = next((ln for ln in text.splitlines() if ln.startswith("| 贝叶斯惊奇度 (mean ± SD)")), "")
    cells = [x.strip() for x in row.strip("|").split("|")]
    c.check(
        "惊奇度行四个方法都有数值",
        len(cells) == 5 and all(x and x != "N/A" for x in cells[1:]),
        cells,
    )

    # 论文表 6 的前 6 行次序必须与渲染输出逐行一致，否则照抄就会错位
    metric_rows = [
        ln
        for ln in text.splitlines()
        if ln.startswith("|")
        and not ln.startswith("| 指标")
        and not ln.startswith("|---")
        and ln.split("|")[1].strip()
    ]
    labels = [ln.split("|")[1].strip() for ln in metric_rows]
    paper_order = [
        "断言支持率 (mean ± SD)",
        "断言支持率 95% CI",
        "达标率(断言支持率≥0.6 且结论可由断言推出) [Wilson 95% CI]",
        "依据来源（内部·外部）",
        "贝叶斯惊奇度 (mean ± SD)",
        "锚点覆盖率 (mean ± SD)",
    ]
    c.check("表 6 前 6 行的次序与论文表 6 逐行一致", labels[:6] == paper_order, labels[:8])
    c.check(
        "补充区间排在正文行之后",
        labels[6:7] == ["补充区间（论文表 6 不含）"] if len(labels) > 6 else True,
        labels[6:10],
    )
    c.check(
        "锚点覆盖率只对知识图谱两法有值",
        "N/A" in next(ln for ln in text.splitlines() if ln.startswith("| 锚点覆盖率 (mean ± SD)")),
        next(ln for ln in text.splitlines() if ln.startswith("| 锚点覆盖率 (mean ± SD)")),
    )

    # ---- 依据来源：只认轨迹审计给出的 source_counts ----
    src = stats.get("source_counts") or {}
    c.check(
        "依据来源随支持率统计一起产出",
        src.get("hyper") == {"internal": 6, "external": 3, "none": 3},
        src,
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
