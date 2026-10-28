#!/usr/bin/env python
"""ablation_summary.py — 把 P1–P4 / Q1–Q8 十二个消融组的规模与三维质量汇总成表。

复用 ``agent.analysis.kg_stats``（结构计数、三维质量、归一化映射率），不另算一套。
终端输出规模表与三维质量均值表；``--json`` 另存含均值/标准差/分位数的 JSON。

用法: python scripts/evaluation/ablation_summary.py --json data/reports/ablation_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # E402: 入口脚本先补 sys.path 再导入 agent

from agent.analysis.kg_stats import (  # noqa: E402
    ITEM_TYPES,
    QUALITY_METRICS,
    load_kg,
    normalize_status,
    quality_summary,
    structural_counts,
)
from src.kgstore import existing_kg_path  # noqa: E402

GROUPS = ["P1", "P2", "P3", "P4", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
TYPE_ZH = {"entity": "实体", "binary": "二元关系", "hyperedge": "超边"}


def collect(kg_dir: Path, groups: list) -> dict:
    out = {}
    for g in groups:
        p = existing_kg_path(kg_dir / f"kg_global_{g}.db")
        if p is None:
            print(f"  [跳过] {g}: 没有 {kg_dir / f'kg_global_{g}.json'}")
            continue
        kg = load_kg(p)
        counts = structural_counts(kg)
        norm = normalize_status(kg)
        out[g] = {
            "path": str(p),
            "counts": counts,
            "normalize": norm,
            "mapped_rate": round(norm["mapped"] / max(1, norm["mapped"] + norm["unmapped"]), 4),
            "quality": quality_summary(kg),
        }
    return out


def print_tables(data: dict) -> None:
    if not data:
        print("没有可汇总的组")
        return

    print("\n表 A · 规模与归一化映射率")
    head = f"{'组':<4}{'实体':>8}{'二元关系':>10}{'超边':>8}{'映射率':>9}"
    print(head)
    print("-" * len(head))
    for g, d in data.items():
        c = d["counts"]
        print(
            f"{g:<4}{c['entity']:>8}{c['binary']:>10}{c['hyperedge']:>8}"
            f"{d['mapped_rate'] * 100:>8.1f}%"
        )

    for metric in QUALITY_METRICS:
        print(f"\n表 B · {metric} 均值（按条目类型 × 组）")
        head = f"{'条目类型':<10}" + "".join(f"{g:>8}" for g in data)
        print(head)
        print("-" * len(head))
        for t in ITEM_TYPES:
            row = f"{TYPE_ZH.get(t, t):<10}"
            for g in data:
                cell = (data[g]["quality"].get(t) or {}).get(metric) or {}
                mean = cell.get("mean")
                row += f"{mean:>8.3f}" if isinstance(mean, (int, float)) else f"{'—':>8}"
            print(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg-dir", default=str(ROOT / "data" / "final"))
    ap.add_argument("--groups", nargs="*", default=GROUPS)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    data = collect(Path(args.kg_dir), args.groups)
    print_tables(data)

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
