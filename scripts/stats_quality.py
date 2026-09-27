"""
统计置信度/清晰度/相关性的分布（实体、二元关系、超边）

取值与分箱口径统一到 ``agent.analysis.kg_stats``：
本文件只负责把统一结果**改写成历史返回形状**（供 generate_report / web 层使用），
不再自带一份 quality 提取与分箱实现。
"""

import sys
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from agent.analysis.kg_stats import (  # noqa: E402
    ITEM_TYPES,
    QUALITY_METRICS,
    load_kg,
    quality_distributions,
    structural_counts,
)


def stats_quality(kg: Dict) -> Dict:
    """三类条目 × 三指标的质量分布。

    返回形状与重构前完全一致：
    ``{"entity_count", "binary_count", "hyperedge_count",
       "<prefix>_<metric>_dist": {"bin_width": float, "counts": {标签: 计数}}}``
    其中 ``counts`` 只保留非空箱（与旧实现一致），无数据时为 ``{}``。

    数值来源换成 ``kg_stats``：质量分优先取嵌套 ``quality``、回落平铺字段，
    且**缺失/非法值不计入**（旧实现把缺失值当 0 计入，这是有意的口径修正）。
    """
    counts = structural_counts(kg)
    dists = quality_distributions(kg, bins=10)

    result = {
        "entity_count": counts["entity"],
        "binary_count": counts["binary"],
        "hyperedge_count": counts["hyperedge"],
    }

    for item_type in ITEM_TYPES:
        for metric in QUALITY_METRICS:
            d = dists[item_type][metric]
            if d["n"]:
                block = {
                    "bin_width": d["bin_width"],
                    "counts": {label: c for label, c in zip(d["bins"], d["counts"]) if c},
                }
            else:
                block = {}
            result[f"{item_type}_{metric}_dist"] = block

    return result


def print_stats(stats: Dict):
    print("\n" + "=" * 60)
    print("Quality Distribution Statistics")
    print("=" * 60)
    print(f"Entities: {stats['entity_count']}")
    print(f"Binary relations: {stats['binary_count']}")
    print(f"Hyperedges: {stats['hyperedge_count']}")

    for item_type, prefix in [
        ("Entity", "entity"),
        ("Binary", "binary"),
        ("Hyperedge", "hyperedge"),
    ]:
        count = stats.get(f"{prefix}_count", 0)
        if count == 0:
            continue
        print(f"\n[{item_type}]")
        for key in ["confidence", "clarity", "relevance"]:
            dist = stats.get(f"{prefix}_{key}_dist", {})
            print(f"  {key}:")
            for range_str, c in dist.get("counts", {}).items():
                pct = c / count * 100 if count > 0 else 0
                bar = "█" * int(pct / 2)
                print(f"    {range_str}: {c:>6} ({pct:>5.1f}%) {bar}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Quality distribution")
    parser.add_argument("--kg", default="data/final/kg_global.json", help="Path to KG JSON")
    args = parser.parse_args()

    kg_path = ROOT_DIR / args.kg
    if not kg_path.exists():
        print(f"KG file not found: {kg_path}")
        return

    kg = load_kg(kg_path)
    stats = stats_quality(kg)
    print_stats(stats)


if __name__ == "__main__":
    main()