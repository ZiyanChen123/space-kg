#!/usr/bin/env python
"""审计「KG 知识单元 → 原始文本分块」的回溯可靠性。

用来回答一个具体问题：**现在能不能从 KG 回到原文？回到的比例是多少？**

    python scripts/audit_provenance.py --kg data/final/kg_global_Q8.json --sample 300
    python scripts/audit_provenance.py --kg data/final/kg_global_Q8.json --show 5

检查项：
1. 全局 KG 的 ``metadata`` 里有没有 ``cache_suffix``（决定读哪一份分块缓存）；
2. 知识单元的嵌套 ``source_files``（``[{file, chunk_ids}]``）完整度；
3. 实际回溯成功率（能取到原文的比例）、配对歧义比例；
4. 每篇文档在 ``data/processed/chunks/`` 下存在几份缓存（多份即说明后缀问题真实存在）；
5. 抽样打印若干「KG 断言 → 原文块」对照，便于人工判断是否对得上。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from agent.logging_utils import print_header, print_info, setup_logging  # noqa: E402
from agent.data_types import get_source_entries, source_is_ambiguous  # noqa: E402
from agent.reasoning.chunk_store import (  # noqa: E402
    ChunkStore, item_source_files, item_source_pairs,
)


def load_kg(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def audit(items: List[Dict[str, Any]], kind: str, store: ChunkStore,
          rng: random.Random, sample: int) -> Dict[str, Any]:
    pool = [it for it in items if isinstance(it, dict)]
    picked = rng.sample(pool, min(sample, len(pool))) if pool else []

    n = len(picked)
    stat = {
        "kind": kind,
        "n_total": len(pool),
        "n_sampled": n,
        "with_source_files": 0,
        "with_source_chunk_ids": 0,
        "with_evidence_sentence": 0,
        "paired": 0,
        "ambiguous": 0,
        "resolved": 0,
        "resolved_no_evidence": 0,
        "notes": Counter(),
        "resolved_files": Counter(),
    }
    for it in picked:
        entries = get_source_entries(it)
        if any(e.get("file") for e in entries):
            stat["with_source_files"] += 1
        if any(e.get("chunk_ids") for e in entries):
            stat["with_source_chunk_ids"] += 1
        if (it.get("evidence_sentence") or "").strip():
            stat["with_evidence_sentence"] += 1
        if item_source_pairs(it):
            stat["paired"] += 1
        if source_is_ambiguous(it):
            stat["ambiguous"] += 1

        res = store.get_for_item(it)
        if res.found:
            stat["resolved"] += 1
            stat["resolved_files"][res.resolved_file] += 1
            if not (it.get("evidence_sentence") or "").strip():
                stat["resolved_no_evidence"] += 1
        for note in res.notes:
            stat["notes"][note[:80]] += 1
    return stat


def print_stat(s: Dict[str, Any]) -> None:
    n = max(1, s["n_sampled"])
    print(f"\n[{s['kind']}]  总体 {s['n_total']} 条，抽样 {s['n_sampled']} 条")
    print(f"  有 source_files(嵌套): {s['with_source_files']:>4} ({s['with_source_files']/n:.0%})")
    print(f"  有 chunk_ids        : {s['with_source_chunk_ids']:>4} ({s['with_source_chunk_ids']/n:.0%})")
    print(f"  有 evidence_sentence:{s['with_evidence_sentence']:>4} ({s['with_evidence_sentence']/n:.0%})")
    print(f"  (file, chunk) 可配对: {s['paired']:>4} ({s['paired']/n:.0%})")
    print(f"  配对歧义（多文档合并）: {s['ambiguous']:>3} ({s['ambiguous']/n:.0%})")
    print(f"  **成功回溯到原文**  : {s['resolved']:>4} ({s['resolved']/n:.0%})")
    if s["notes"]:
        print("  说明:")
        for note, cnt in s["notes"].most_common(5):
            print(f"    - {note}  ×{cnt}")


def show_examples(items: List[Dict[str, Any]], kind: str, store: ChunkStore,
                  rng: random.Random, k: int) -> None:
    pool = [it for it in items if isinstance(it, dict) and item_source_files(it)]
    if not pool or k <= 0:
        return
    print_header(f"{kind}：回溯示例")
    for it in rng.sample(pool, min(k, len(pool))):
        if kind == "entity":
            stmt = f"实体 {it.get('name')} ({it.get('type')})"
        elif kind == "binary":
            stmt = f"({it.get('head')}) --[{it.get('relation')}]--> ({it.get('tail')})"
        else:
            stmt = f"({', '.join(it.get('entities') or [])}) → {(it.get('description') or '')[:60]}"
        res = store.get_for_item(it)
        print(f"\n  ▸ {stmt}")
        print(f"    KG 证据句: {(it.get('evidence_sentence') or '（无）')[:150]}")
        pairs = item_source_pairs(it)
        shown = ", ".join(f"{str(f).split('/')[-1]}#{ids}" for f, ids in pairs[:3])
        print(f"    来源: {shown or '（无）'}")
        if res.resolved_file:
            print(f"    缓存文件: {res.resolved_file}")
        if not res.found:
            print(f"    ✗ 未能取到原文（{'; '.join(res.notes) or '索引不在缓存中'}）")
            continue
        for c in res.found[:2]:
            print(f"    ✓ [{c.source_file} #{c.chunk_index} / {c.origin}] "
                  f"{c.text[:220]}...")
        ctx = store.context_window(res.found[0], window=1)
        if len(ctx) > 1:
            print(f"    ↳ 邻块上下文共 {len(ctx)} 块可用（用于补全上下文）")


def main() -> int:
    p = argparse.ArgumentParser(description="审计 KG→原文分块 回溯可靠性")
    p.add_argument("--kg", "-k", default="data/final/kg_global_Q8.json")
    p.add_argument("--sample", "-n", type=int, default=200, help="每类抽样条数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show", type=int, default=3, help="每类打印几个回溯示例")
    p.add_argument("--chunk-dir", default=None)
    p.add_argument("--summary-dir", default=None)
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    setup_logging(verbose=args.verbose)

    kg_path = Path(args.kg)
    if not kg_path.is_absolute():
        kg_path = ROOT_DIR / kg_path
    if not kg_path.exists():
        print(f"[ERR] KG 不存在: {kg_path}")
        return 1

    kg = load_kg(kg_path)
    meta = kg.get("metadata") or {}
    suffix = meta.get("cache_suffix")

    print_header("KG → 原文分块 回溯审计")
    print_info(f"KG: {kg_path}")
    print_info(f"metadata.cache_suffix = {suffix!r}")
    if suffix is None:
        print_info("  ⚠ metadata 里没有 cache_suffix（旧 KG）。"
                   "回溯将靠「索引覆盖率」自动挑候选缓存文件；")
        print_info("    新建的 KG 会写入该字段。")
    print_info(f"provenance_schema = {meta.get('provenance_schema')!r}")
    for key in ("papers_merged", "built_at", "chunk_size"):
        if key in meta:
            print_info(f"  {key} = {meta[key]}")

    store = ChunkStore(
        chunk_dir=Path(args.chunk_dir) if args.chunk_dir else None,
        summary_dir=Path(args.summary_dir) if args.summary_dir else None,
        cache_suffix=suffix,
    )
    stats = store.stats()
    print_info(f"分块缓存目录: {stats['chunk_dir']}  (存在={stats['chunk_dir_exists']}, "
               f"文档数={stats['n_documents_cached']})")
    print_info(f"摘要缓存目录: {stats['summary_dir']}  (存在={stats['summary_dir_exists']})")

    if not stats["chunk_dir_exists"]:
        print("\n[WARN] 分块缓存目录不存在，无法回溯。请确认在集群上运行，"
              "或检查 config/pipeline.yaml 的 paths.processed_chunks。")

    # 每篇文档的缓存份数（后缀问题的直接证据）——用 KG 的 source_file 精确锚定，
    # 不靠文件名解析（后缀含任意输出目录名，反推文档名不可靠）。
    all_source_files = []
    for items in (kg.get("knowledge_nodes", []), kg.get("binary_relations", []),
                  kg.get("hyperedges", [])):
        for it in items[:2000]:
            if isinstance(it, dict):
                all_source_files.extend(item_source_files(it))
    per_doc = store.count_caches_per_document(list(dict.fromkeys(all_source_files)))
    if per_doc:
        multi = {k: v for k, v in per_doc.items() if v > 1}
        print_info(f"KG 涉及 {len(per_doc)} 篇文档；其中有多份缓存的有 {len(multi)} 篇"
                   f"（最多 {max(per_doc.values())} 份）")
        if multi:
            top = sorted(multi.items(), key=lambda x: -x[1])[:3]
            print_info(f"  例: {', '.join(f'{k}×{v}' for k, v in top)}")
    print_info(f"缓存目录下共有 {len(store.available_cache_keys())} 份分块缓存")

    rng = random.Random(args.seed)
    pools = {
        "entity": kg.get("knowledge_nodes", []),
        "binary": kg.get("binary_relations", []),
        "hyperedge": kg.get("hyperedges", []),
    }

    print_header("回溯覆盖率")
    results = {}
    for kind, items in pools.items():
        s = audit(items, kind, store, rng, args.sample)
        results[kind] = s
        print_stat(s)

    for kind, items in pools.items():
        show_examples(items, kind, store, rng, args.show)

    print_header("结论")
    total = sum(s["n_sampled"] for s in results.values())
    resolved = sum(s["resolved"] for s in results.values())
    ambiguous = sum(s["ambiguous"] for s in results.values())
    ev_only = sum(s["resolved_no_evidence"] for s in results.values())
    if total:
        print_info(f"抽样 {total} 条，成功回溯原文 {resolved} 条（{resolved/total:.1%}）")
        print_info(f"其中配对歧义 {ambiguous} 条；无 evidence_sentence 但取到原文 {ev_only} 条")
    print_info(f"缓存读取统计: {store.stats()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
