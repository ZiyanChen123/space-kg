"""统计 KG 的基本指标：实体 / 二元关系 / 超边及其质量三指标。"""

import sys
from pathlib import Path
from collections import Counter
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from agent.analysis.kg_stats import (  # noqa: E402
    QUALITY_METRICS,
    load_kg,
    normalize_status,
    quality_distributions,
    quality_summary,
    structural_counts,
)
from src.kgstore import existing_kg_path  # noqa: E402


def compute_quality_stats(items: List[Dict], score_keys: List[str]) -> Dict:
    """单个条目列表的质量分块统计（历史返回形状）。

    形状保持 ``{key: {avg, min, max, count, distribution}}``，数值一律来自
    ``agent.analysis.kg_stats``（``avg`` 即统一口径的 mean，4 位小数；统一 5 分箱）。
    """
    # 统一实现按「kg + 条目类型」组织，这里把条目列表包成最小 kg 走同一套口径。
    proxy = {"knowledge_nodes": items}
    summary = quality_summary(proxy)["entity"]
    dists = quality_distributions(proxy, bins=5)["entity"]

    stats = {}
    for key in score_keys:
        d = summary.get(key, {})
        n = d.get("n", 0)
        if n:
            dist = dists[key]
            stats[key] = {
                "avg": d["mean"],
                "min": d["min"],
                "max": d["max"],
                "count": n,
                "distribution": {label: c for label, c in zip(dist["bins"], dist["counts"]) if c},
            }
        else:
            stats[key] = {"avg": 0.0, "min": 0.0, "max": 0.0, "count": 0, "distribution": {}}
    return stats


def stats_kg(kg: Dict) -> Dict:
    counts = structural_counts(kg)
    entities = kg.get("knowledge_nodes", [])
    binary = kg.get("binary_relations", [])
    hyperedges = kg.get("hyperedges", [])

    entity_types = Counter(e.get("type", "Unknown") for e in entities)
    binary_relation_types = Counter(b.get("relation", "Unknown") for b in binary)

    hyperedge_entity_counts = []
    for h in hyperedges:
        entities_list = h.get("entities", [])
        hyperedge_entity_counts.append(len(entities_list))

    entity_quality = compute_quality_stats(entities, list(QUALITY_METRICS))
    binary_quality = compute_quality_stats(binary, list(QUALITY_METRICS))
    hyperedge_quality = compute_quality_stats(hyperedges, list(QUALITY_METRICS))

    # 口径统一到 agent.analysis.kg_stats（它按数据模型实际使用的 normalized_id 判定，
    # 兼容 canonical_name / normalized_name）。
    norm_status = Counter(normalize_status(kg))

    def avg_from_stats(stats_dict, key):
        return stats_dict.get(key, {}).get("avg", 0)

    return {
        "total_entities": counts["entity"],
        "total_binary_relations": counts["binary"],
        "total_hyperedges": counts["hyperedge"],
        "entity_types": dict(entity_types),
        "binary_relation_types": dict(binary_relation_types),
        "hyperedge_entity_counts": {
            "avg": sum(hyperedge_entity_counts) / max(1, len(hyperedge_entity_counts)),
            "min": min(hyperedge_entity_counts) if hyperedge_entity_counts else 0,
            "max": max(hyperedge_entity_counts) if hyperedge_entity_counts else 0,
            "distribution": dict(Counter(hyperedge_entity_counts)),
        },
        "entity_quality": entity_quality,
        "binary_quality": binary_quality,
        "hyperedge_quality": hyperedge_quality,
        "normalization_status": dict(norm_status),
        "quality_comparison": {
            "entity": {
                "confidence": avg_from_stats(entity_quality, "confidence"),
                "clarity": avg_from_stats(entity_quality, "clarity"),
                "relevance": avg_from_stats(entity_quality, "relevance"),
            },
            "binary": {
                "confidence": avg_from_stats(binary_quality, "confidence"),
                "clarity": avg_from_stats(binary_quality, "clarity"),
                "relevance": avg_from_stats(binary_quality, "relevance"),
            },
            "hyperedge": {
                "confidence": avg_from_stats(hyperedge_quality, "confidence"),
                "clarity": avg_from_stats(hyperedge_quality, "clarity"),
                "relevance": avg_from_stats(hyperedge_quality, "relevance"),
            },
        },
    }


def print_stats(stats: Dict):
    print("\n" + "=" * 60)
    print("Knowledge Graph Statistics (Entities + Binary + Hyperedges)")
    print("=" * 60)

    print("\n[Overview]")
    print(f"  Entities: {stats['total_entities']:,}")
    print(f"  Binary relations: {stats['total_binary_relations']:,}")
    print(f"  Hyperedges: {stats['total_hyperedges']:,}")

    print("\n[Entity Types]")
    for etype, count in sorted(stats["entity_types"].items(), key=lambda x: -x[1]):
        print(f"  {etype}: {count}")

    print("\n[Entity Quality Scores]")
    for key in ["confidence", "clarity", "relevance"]:
        q = stats["entity_quality"].get(key, {})
        print(
            f"  {key}: avg={q.get('avg', 0):.3f}, min={q.get('min', 0):.3f}, max={q.get('max', 0):.3f}"
        )

    print("\n[Binary Relations]")
    print(f"  Total: {stats['total_binary_relations']:,}")
    print("  Quality scores:")
    for key in ["confidence", "clarity", "relevance"]:
        q = stats["binary_quality"].get(key, {})
        print(
            f"    {key}: avg={q.get('avg', 0):.3f}, min={q.get('min', 0):.3f}, max={q.get('max', 0):.3f}"
        )

    print("\n[Hyperedges]")
    print(f"  Total: {stats['total_hyperedges']:,}")
    ec = stats["hyperedge_entity_counts"]
    print(f"  Entities per hyperedge: avg={ec['avg']:.1f}, min={ec['min']}, max={ec['max']}")
    print("  Quality scores:")
    for key in ["confidence", "clarity", "relevance"]:
        q = stats["hyperedge_quality"].get(key, {})
        print(
            f"    {key}: avg={q.get('avg', 0):.3f}, min={q.get('min', 0):.3f}, max={q.get('max', 0):.3f}"
        )

    print("\n[Three-way Comparison (avg scores)]")
    comp = stats["quality_comparison"]
    print(f"  {'Metric':<12} {'Entity':<10} {'Binary':<10} {'Hyperedge':<10}")
    print(f"  {'-' * 42}")
    for key in ["confidence", "clarity", "relevance"]:
        print(
            f"  {key:<12} {comp['entity'][key]:<10.3f} {comp['binary'][key]:<10.3f} {comp['hyperedge'][key]:<10.3f}"
        )

    print("\n[Normalization Status]")
    for status, count in stats["normalization_status"].items():
        print(f"  {status}: {count}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="KG statistics")
    parser.add_argument("--kg", default="data/final/kg_global.json", help="Path to KG JSON")
    args = parser.parse_args()

    kg_path = existing_kg_path(ROOT_DIR / args.kg)
    if kg_path is None:
        print(f"KG file not found: {ROOT_DIR / args.kg}")
        return

    kg = load_kg(kg_path)
    stats = stats_kg(kg)
    print_stats(stats)


if __name__ == "__main__":
    main()
