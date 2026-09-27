#!/usr/bin/env python
"""把单篇结果文件合并进全局知识图谱（供集群补跑脚本调用）。

为什么要有这个脚本
------------------
``rerun_failed.sh`` 原先把合并逻辑**内联复制**在 bash 里（一段 python -c），
它与 :func:`pipeline.merge_paper_to_global` 是两份独立实现，且那份副本仍是旧行为：
只并 ``source_files``、不并 ``source_chunk_ids``/``provenance``，二元素组的重复项
还会被整条丢弃。结果是**补跑过的论文会绕过修复**，其来源配对再次损坏。

现在改为调用同一个函数，消除重复实现：

    python scripts/merge_paper_into_global.py \
        --global-kg data/final/kg_global_P1.json \
        --paper-result output/abl_P1/xxx_result.json

已存在则跳过（与旧脚本行为一致，输出 ``already_merged`` 供 shell 判断）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from agent.data_types import source_file_names  # noqa: E402
from pipeline import merge_paper_to_global  # noqa: E402

EMPTY_KG = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}


def main() -> int:
    p = argparse.ArgumentParser(description="合并单篇结果到全局 KG（复用 pipeline 的实现）")
    p.add_argument("--global-kg", required=True, help="全局 KG 路径")
    p.add_argument("--paper-result", required=True, help="单篇结果 JSON（*_result.json）")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    g_path = Path(args.global_kg)
    r_path = Path(args.paper_result)

    if not r_path.exists():
        print(f"[ERR] 单篇结果不存在: {r_path}")
        return 2

    with open(r_path, "r", encoding="utf-8") as f:
        paper = json.load(f)

    src = paper.get("source_file", "")
    if g_path.exists():
        with open(g_path, "r", encoding="utf-8") as f:
            global_kg = json.load(f)
    else:
        global_kg = dict(EMPTY_KG)

    # 已合并过就跳过（merge_paper_to_global 内部也会短路，这里提前报告状态）
    if src and any(src in source_file_names(n)
                   for n in global_kg.get("knowledge_nodes", [])):
        if not args.quiet:
            print("already_merged")
        return 0

    before = len(global_kg.get("knowledge_nodes", []))
    global_kg = merge_paper_to_global(global_kg, paper)

    g_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = g_path.with_suffix(g_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(global_kg, f, ensure_ascii=False, indent=2)
    tmp.replace(g_path)

    if not args.quiet:
        print(f"merged: nodes +{len(global_kg.get('knowledge_nodes', [])) - before} "
              f"(total {len(global_kg.get('knowledge_nodes', []))}, "
              f"binary {len(global_kg.get('binary_relations', []))}, "
              f"hyper {len(global_kg.get('hyperedges', []))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
