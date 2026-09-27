"""表 6 的贝叶斯惊奇度口径：能不能统计、观测单位对不对、缺失怎么处理。

论文表 6 要求内/外证据各报一项惊奇度。这里锁死三件事：

1. `build_statistics` 必须真的把惊奇度汇进统计结果（此前只汇了支持率与达标率，
   惊奇度只存在于 summary 原始数据里，表 6 与前端统计表都拿不到）；
2. 观测单位必须是**每个问题一个值** —— 同一问题下的多条断言不独立，
   直接拿逐断言值做配对 Wilcoxon 会破坏配对前提；
3. 某一侧没测（联网检索/向量检索没有内部核验）必须落成 N/A，
   **不能当 0 计入** —— 把"没测"算成 0 会系统性拉低均值。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_comparison import build_statistics, write_table6  # noqa: E402
from tests.checker import Checker  # noqa: E402

METHODS = ["web", "rag", "binary", "hyper"]
N_Q = 6


def _summary():
    """造一份四个方法的评测结果：只有 binary/hyper 有内部核验。"""
    out = {}
    for i, m in enumerate(METHODS):
        kg_method = m in ("binary", "hyper")
        base = 0.30 + 0.10 * i
        out[m] = {
            "external": {
                "external_assertion_support_rate": base,
                "per_query": [{"query": f"q{j}", "n": 3, "n_supported": 1,
                               "rate": base + 0.01 * j, "items": []}
                              for j in range(N_Q)],
            },
            "structural": {
                "internal_assertion_support_rate": base + 0.05 if kg_method else None,
                "values": [base + 0.05 + 0.01 * j for j in range(N_Q)] if kg_method else [],
                "threshold_successes": 3 if kg_method else 0,
                "n_questions": N_Q,
                "threshold_rate": 0.5 if kg_method else None,
            },
            # 外部惊奇度四个方法都有；内部惊奇度只有两个 KG 方法有
            "surprise": {
                "per_query": {
                    "external": [round(0.20 + 0.01 * j + 0.01 * i, 4) for j in range(N_Q)],
                    "internal": ([round(0.40 + 0.01 * j + 0.01 * i, 4) for j in range(N_Q)]
                                 if kg_method else [None] * N_Q),
                },
            },
        }
    return out


def main() -> int:
    c = Checker("表 6 惊奇度统计口径")
    summary = _summary()

    stats = build_statistics(summary, threshold=0.6, bootstrap=200)

    c.check("统计结果里有外部惊奇度", "external_surprise" in stats,
            list(stats.keys()))
    c.check("统计结果里有内部惊奇度", "internal_surprise" in stats,
            list(stats.keys()))

    ext = (stats.get("external_surprise") or {}).get("distributions") or {}
    intl = (stats.get("internal_surprise") or {}).get("distributions") or {}
    c.check("四个方法都进了外部惊奇度", set(ext) == set(METHODS), sorted(ext))
    c.check("只有两个 KG 方法进了内部惊奇度",
            set(intl) == {"binary", "hyper"}, sorted(intl))

    c.check("观测单位是每个问题一个值（不是每条断言）",
            all(d.get("n") == N_Q for d in ext.values()),
            {m: d.get("n") for m, d in ext.items()})
    c.check("外部惊奇度均值落在 [0,1]",
            all(0.0 <= (d.get("mean") or 0) <= 1.0 for d in ext.values()),
            {m: d.get("mean") for m, d in ext.items()})

    # 缺失侧不能当 0：web 的内部均值必须是"没有"，不是 0
    c.check("联网检索没有内部惊奇度（N/A 而不是 0）", "web" not in intl)
    c.check("内部惊奇度没有被 0 拉低",
            (intl.get("binary", {}).get("mean") or 0) > 0.35,
            intl.get("binary", {}).get("mean"))

    c.check("外部惊奇度带配对检验",
            bool((stats.get("external_surprise") or {}).get("comparisons")),
            len((stats.get("external_surprise") or {}).get("comparisons") or []))

    # ---- 表 6 渲染 ----
    tmp = Path(tempfile.mkdtemp(prefix="table6_"))
    md, csv = tmp / "table6.md", tmp / "table6.csv"
    write_table6(summary, md, csv, threshold=0.6, stats=stats)
    text = md.read_text(encoding="utf-8")

    c.check("表 6 含外部惊奇度行", "贝叶斯惊奇度（外部证据）" in text)
    c.check("表 6 含内部惊奇度行", "贝叶斯惊奇度（内部证据）" in text)
    c.check("表 6 保留了原有的支持率与达标率行",
            "外部断言支持率" in text and "内部断言支持率" in text
            and "达标率" in text)
    c.check("表 6 写了 CSV", csv.exists() and csv.stat().st_size > 0)

    # 找到内部惊奇度那一行，确认 web/rag 列是 N/A
    row = next((ln for ln in text.splitlines()
                if ln.startswith("| 贝叶斯惊奇度（内部证据）")), "")
    cells = [x.strip() for x in row.strip("|").split("|")]
    c.check("内部惊奇度行里前两列（联网/向量）是 N/A",
            len(cells) >= 3 and cells[1] == "N/A" and cells[2] == "N/A", cells)

    row_ext = next((ln for ln in text.splitlines()
                    if ln.startswith("| 贝叶斯惊奇度（外部证据）")), "")
    cells_ext = [x.strip() for x in row_ext.strip("|").split("|")]
    c.check("外部惊奇度行四个方法都有数值",
            len(cells_ext) == 5 and all(x and x != "N/A" for x in cells_ext[1:]),
            cells_ext)

    # ---- 边界：完全没有惊奇度数据时不该崩，也不该凭空造行 ----
    bare = _summary()
    for m in METHODS:
        bare[m].pop("surprise", None)
    stats2 = build_statistics(bare, threshold=0.6, bootstrap=200)
    c.check("没有惊奇度数据时不产生该项统计",
            "external_surprise" not in stats2 and "internal_surprise" not in stats2,
            [k for k in stats2 if "surprise" in k])
    md2 = tmp / "t2.md"
    write_table6(bare, md2, tmp / "t2.csv", threshold=0.6, stats=stats2)
    c.check("没有惊奇度数据时表 6 不出现空行",
            "贝叶斯惊奇度" not in md2.read_text(encoding="utf-8"))

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
