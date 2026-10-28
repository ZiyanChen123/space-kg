#!/usr/bin/env python
"""id_correctness_significance.py — 本体标识符"正确率"的两系统比较检验。

论文表 7 的「标识符正确率」一栏写的是"本系统显著高于 KARMA"，本脚本给出这句话的检验依据。

口径
----
数据直接读两份核验明细（``data/reports/ours_id_check.json`` /
``karma_id_check.json``），取其中的 **census** 段：
- 分母 = ``exists`` + ``not_found``（即"真的查到了这个标识符"的条目；``unsupported``
  是本体不在支持列表里，不算进正确率的分母）
- 分子 = ``correct_mapping``（标识符所指条目与实体一致）
- 与表 7 的 ``correct_mapping_rate_pct`` 完全一致，不另算一套。

比例型指标用 **Fisher 精确检验**（两比例，小样本也成立），并给出率差的正态近似置信区间。
两个系统抽的条目集合不同（各自图里的唯一标识符全集），所以这是**两独立样本**的比较，
不是配对检验。

用法::

    python scripts/evaluation/id_correctness_significance.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # E402: 入口脚本先补 sys.path 再导入 agent

OURS = ROOT / "data" / "reports" / "ours_id_check.json"
KARMA = ROOT / "data" / "reports" / "karma_id_check.json"


def census_counts(path: Path) -> Tuple[int, int, Dict[str, Any]]:
    """返回 (正确数, 分母, census 原文)。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    c = (data.get("headline") or {}).get("census")
    if not c:
        raise SystemExit(f"[ERR] {path} 里没有 headline.census")
    denom = int(c.get("exists", 0)) + int(c.get("not_found", 0))
    return int(c.get("correct_mapping", 0)), denom, c


def main() -> int:
    o_ok, o_n, o_c = census_counts(OURS)
    k_ok, k_n, k_c = census_counts(KARMA)
    p1, p2 = o_ok / o_n, k_ok / k_n

    try:
        from scipy.stats import fisher_exact

        odds, p_value = fisher_exact([[o_ok, o_n - o_ok], [k_ok, k_n - k_ok]])
        test = "fisher_exact"
    except Exception as exc:  # pragma: no cover - scipy 缺失时降级
        odds, p_value, test = None, None, f"scipy 不可用（{type(exc).__name__}），未做检验"

    se = math.sqrt(p1 * (1 - p1) / o_n + p2 * (1 - p2) / k_n)
    diff = p1 - p2
    ci = (diff - 1.96 * se, diff + 1.96 * se)

    print(f"本系统：correct={o_ok}/{o_n} = {p1 * 100:.2f}%")
    print(f"KARMA ：correct={k_ok}/{k_n} = {p2 * 100:.2f}%")
    print(f"率差  ：{diff * 100:.2f} pp   95%CI [{ci[0] * 100:.2f}, {ci[1] * 100:.2f}] pp")
    print(f"检验  ：{test}   OR={odds if odds is None else round(odds, 3)}   p={p_value}")

    out = {
        "ours": {"correct": o_ok, "denominator": o_n, "rate": round(p1, 4), "census": o_c},
        "karma": {"correct": k_ok, "denominator": k_n, "rate": round(p2, 4), "census": k_c},
        "test": test,
        "odds_ratio": odds,
        "p_value": p_value,
        "rate_diff_pp": round(diff * 100, 3),
        "rate_diff_ci95_pp": [round(ci[0] * 100, 3), round(ci[1] * 100, 3)],
    }
    out_path = ROOT / "output" / "stats" / "id_correctness_significance.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"明细 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
