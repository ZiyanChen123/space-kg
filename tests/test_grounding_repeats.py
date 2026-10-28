"""表 5 的重复判定：多数票与噪声统计。

锁三件事：
1. 同一条目 N 次判定取多数票；**平票时取更保守的一档**（与表 5 表注「找不到对应表述的
   保守计入不忠实」同一取向）；
2. 多数票之后再统计，四行三类计数仍是整数（若改成"把 N 次的聚合值求平均"，
   计数会变成小数，表 5 的"每行和为 100"就不成立了）；
3. 噪声统计能报出：逐条一致率、跨「忠实 ↔ 非忠实」翻转的条数、重复间加权忠实率的极差。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.kg.grounding_repeats import majority_row, noise_stats  # noqa: E402
from tests.checker import Checker  # noqa: E402


def _row(kind, unit, verdict, **kw):
    return {
        "kind": kind,
        "unit": unit,
        "verdict": verdict,
        "error_type": "",
        "error": None,
        "span_verified": None,
        **kw,
    }


def main() -> int:
    c = Checker("表 5 重复判定（多数票）")

    r = majority_row(
        [
            _row("binary", "u1", "faithful"),
            _row("binary", "u1", "faithful"),
            _row("binary", "u1", "unfaithful"),
        ]
    )
    c.check("2:1 取多数票", r["verdict"] == "faithful", r["verdict"])
    c.check("票数被记录下来", r["votes"] == {"faithful": 2, "unfaithful": 1}, r["votes"])
    c.check("全票一致时标记 unanimous", r["unanimous"] is False, r["unanimous"])

    r2 = majority_row(
        [
            _row("binary", "u2", "faithful"),
            _row("binary", "u2", "faithful"),
            _row("binary", "u2", "faithful"),
        ]
    )
    c.check("全票一致", r2["verdict"] == "faithful" and r2["unanimous"] is True, r2)

    r3 = majority_row(
        [
            _row("binary", "u3", "faithful"),
            _row("binary", "u3", "unfaithful"),
            _row("binary", "u3", "not_in_passage"),
        ]
    )
    c.check("三票各一时取更保守的一档", r3["verdict"] == "not_in_passage", r3["verdict"])

    r4 = majority_row([_row("binary", "u4", "faithful"), _row("binary", "u4", "unfaithful")])
    c.check("两票平票时取不忠实而非忠实", r4["verdict"] == "unfaithful", r4["verdict"])

    repeats = [
        [
            _row("binary", "a", "faithful"),
            _row("binary", "b", "faithful"),
            _row("binary", "c", "unfaithful"),
        ],
        [
            _row("binary", "a", "faithful"),
            _row("binary", "b", "unfaithful"),
            _row("binary", "c", "unfaithful"),
        ],
        [
            _row("binary", "a", "partially_faithful"),
            _row("binary", "b", "faithful"),
            _row("binary", "c", "unfaithful"),
        ],
    ]
    keys = [("binary", "a"), ("binary", "b"), ("binary", "c")]
    n = noise_stats(repeats, keys)
    c.check("逐条一致率只算三条全同的条目", n["unanimous_items"] == 1, n["unanimous_items"])
    c.check(
        "跨忠实/非忠实翻转的条目数（只有 b 变了档）",
        n["flipped_across_faithful"] == 1,
        n["flipped_across_faithful"],
    )
    c.check(
        "重复间加权忠实率的极差按百分点给出",
        n["spread_pp"] == 33.34 and n["per_repeat_weighted_correctness"] == [0.6667, 0.3333, 0.5],
        (n["spread_pp"], n["per_repeat_weighted_correctness"]),
    )
    c.check(
        "记录了逐条票数",
        n["item_votes"]["binary|a"] == ["faithful", "faithful", "partially_faithful"],
        n["item_votes"].get("binary|a"),
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
