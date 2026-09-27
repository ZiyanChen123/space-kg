"""
去重阶段统计
- 单篇内部去重（从 output 目录累加 metadata.dedup_stats）
- 全局最终去重（从 kg 的 deduplication_map 统计）
- 合并组大小分布
"""

import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
# scripts/ 内部是平级 import：直接执行 `python scripts/xxx.py` 时脚本目录
# 本来就在 sys.path[0]；被 `import scripts.xxx` 引入时这里补上，两种入口都能解析。
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.analysis.kg_stats import (  # noqa: E402
    iter_items,
    load_kg,
    structural_counts,
)


def find_result_files(kg_path: Path) -> list:
    """
    根据 KG 文件路径，自动查找对应的 output 目录下的 *_result.json 文件

    本函数是全项目唯一实现；``scripts/stats_pipeline.py`` 从这里 import。
    """
    kg_name = kg_path.stem
    if kg_name.startswith("kg_global_"):
        config_name = kg_name.replace("kg_global_", "")
    else:
        config_name = kg_name

    possible_dirs = [
        ROOT_DIR / f"output/abl_{config_name}",
        ROOT_DIR / f"output/{config_name}",
        ROOT_DIR / "output",
    ]

    for out_dir in possible_dirs:
        if out_dir.exists():
            result_files = list(out_dir.glob("*_result.json"))
            if result_files:
                return result_files
    return []


def stats_dedup(kg: Dict, log_path: Path = None, kg_path: Optional[Path] = None) -> Dict:
    """
    去重统计：同时统计单篇内部去重（从 output 累加）和全局最终去重（从 kg）

    注意：``log_path`` **保留但当前未使用**（历史遗留参数）。web 层按位置传了
    三个实参 ``stats_dedup(kg, None, loaded.path)``，删参数会破坏调用方，
    因此签名保持不变；单篇内部去重改为从 ``kg_path`` 对应的 output 目录读取，
    不再需要日志文件。
    """
    counts = structural_counts(kg)
    entities = iter_items(kg, "entity")
    dedup_map = kg.get("deduplication_map", {})

    # ============================================================
    # 1. 单篇内部去重统计（从 output 目录累加 metadata.dedup_stats）
    # ============================================================
    per_paper_dedup = {"entity_merged": 0, "binary_merged": 0, "hyperedge_merged": 0}
    per_paper_files = 0

    if kg_path:
        result_files = find_result_files(kg_path)
        for rf in result_files:
            try:
                with open(rf, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                meta = data.get("metadata", {})
                ds = meta.get("dedup_stats", {})
                if ds:
                    per_paper_dedup["entity_merged"] += ds.get("entity_merged", 0)
                    per_paper_dedup["binary_merged"] += ds.get("binary_merged", 0)
                    per_paper_dedup["hyperedge_merged"] += ds.get("hyperedge_merged", 0)
                    per_paper_files += 1
            except Exception:
                pass

    # ============================================================
    # 2. 全局最终去重统计（从 kg 的 deduplication_map）
    # ============================================================
    # 解析 dedup_map：键为旧ID，值为新ID
    # 如果键以 "hyper_" 开头，视为超边合并；否则为实体合并
    entity_merge_map = {}
    hyperedge_merge_map = {}
    for old_key, new_key in dedup_map.items():
        if old_key.startswith("hyper_"):
            hyperedge_merge_map[old_key] = new_key
        else:
            entity_merge_map[old_key] = new_key

    entity_dedup_count = len(entity_merge_map)
    hyperedge_dedup_count = len(hyperedge_merge_map)

    # 二元关系去重：从 metadata.conflict_stats 中提取（如果有）
    binary_dedup_count = 0
    meta = kg.get("metadata", {})
    if meta.get("dedup_stats"):
        binary_dedup_count = meta.get("dedup_stats", {}).get("binary_merged", 0)
    else:
        # 如果 dedup_map 中有非 hyper_ 前缀的键，但无法区分实体和二元关系
        # 我们保守估计，只统计明确的 hyper_ 前缀
        binary_dedup_count = 0

    # 合并组大小分布（仅实体，从 dedup_map 推断）
    merge_groups = defaultdict(list)
    for old_id, new_id in dedup_map.items():
        if not old_id.startswith("hyper_"):
            merge_groups[new_id].append(old_id)

    merge_sizes = [len(v) + 1 for v in merge_groups.values()]

    # 原始名称统计
    original_names_count = 0
    for e in entities:
        original_names_count += len(e.get("original_names", []))

    return {
        # ---- 单篇内部去重 ----
        "per_paper": {
            "entity_merged": per_paper_dedup["entity_merged"],
            "binary_merged": per_paper_dedup["binary_merged"],
            "hyperedge_merged": per_paper_dedup["hyperedge_merged"],
            "total": sum(per_paper_dedup.values()),
            "files": per_paper_files,
        },
        # ---- 全局最终去重 ----
        "global": {
            "entity_merged": entity_dedup_count,
            "binary_merged": binary_dedup_count,
            "hyperedge_merged": hyperedge_dedup_count,
            "total": entity_dedup_count + binary_dedup_count + hyperedge_dedup_count,
            "merge_groups_count": len(merge_groups),
            "merge_group_sizes": {
                "avg": sum(merge_sizes) / max(1, len(merge_sizes)),
                "max": max(merge_sizes) if merge_sizes else 0,
                "distribution": dict(Counter(merge_sizes)),
            },
            "dedup_map_size": len(dedup_map),
        },
        "avg_original_names": original_names_count / max(1, len(entities)),
        "total_entities": counts["entity"],
        "total_hyperedges": counts["hyperedge"],
    }


def print_stats(stats: Dict):
    print("\n" + "=" * 60)
    print("Deduplication Statistics")
    print("=" * 60)

    per_paper = stats.get("per_paper", {})
    global_stats = stats.get("global", {})

    print("\n[Overview]")
    print(f"  Total entities: {stats['total_entities']:,}")
    print(f"  Total hyperedges: {stats['total_hyperedges']:,}")
    print(f"  Dedup map entries: {global_stats.get('dedup_map_size', 0)}")

    # ---- 单篇内部去重 ----
    print(f"\n[单篇内部去重 (Per-Paper Dedup, from {per_paper.get('files', 0)} files)]")
    print(f"  Entity merges:    {per_paper.get('entity_merged', 0)}")
    print(f"  Binary merges:    {per_paper.get('binary_merged', 0)}")
    print(f"  Hyperedge merges: {per_paper.get('hyperedge_merged', 0)}")
    print(f"  Total merges:     {per_paper.get('total', 0)}")

    # ---- 全局最终去重 ----
    print("\n[全局最终去重 (Global Final Dedup, after merging all papers)]")
    print(f"  Entity merges:    {global_stats.get('entity_merged', 0)}")
    print(f"  Binary merges:    {global_stats.get('binary_merged', 0)}")
    print(f"  Hyperedge merges: {global_stats.get('hyperedge_merged', 0)}")
    print(f"  Total merges:     {global_stats.get('total', 0)}")

    print("\n[Entity Merge Groups (global)]")
    print(f"  Merge groups: {global_stats.get('merge_groups_count', 0)}")
    mgs = global_stats.get('merge_group_sizes', {})
    print(f"  Avg group size: {mgs.get('avg', 0):.2f}")
    print(f"  Max group size: {mgs.get('max', 0)}")
    if mgs.get('distribution'):
        print("  Distribution:")
        for size, count in sorted(mgs['distribution'].items()):
            print(f"    {size} entities: {count} groups")

    print("\n[Original Names]")
    print(f"  Avg original names per entity: {stats['avg_original_names']:.2f}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Deduplication statistics")
    parser.add_argument("--kg", default="data/final/kg_global_agent.json",
                        help="Path to KG JSON file")
    args = parser.parse_args()

    kg_path = ROOT_DIR / args.kg
    if not kg_path.exists():
        print(f"KG file not found: {kg_path}")
        return

    kg = load_kg(kg_path)
    stats = stats_dedup(kg, kg_path=kg_path)
    print_stats(stats)


if __name__ == "__main__":
    main()