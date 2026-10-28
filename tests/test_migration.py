"""跨文档合并必须保持 (文件, 分块索引) 配对。

单篇 KG / 分块缓存是单文档产物，配对天然无歧义；真正会破坏配对的是
`pipeline.merge_paper_to_global` 把多篇论文的同一知识单元并到一起的那一步。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.data_types import KGEntity  # noqa: E402
from pipeline import merge_paper_to_global  # noqa: E402
from tests.checker import Checker  # noqa: E402


def _paper(name: str, chunk_id: int) -> dict:
    src = f"data/raw/md/{name}.md"
    return {
        "source_file": src,
        "knowledge_nodes": [
            {
                "id": "ent_X",
                "name": "thrombosis",
                "type": "DISEASE",
                "source_file": src,
                "source_chunk_ids": [chunk_id],
            }
        ],
        "binary_relations": [
            {
                "id": "bin_X",
                "head": "h",
                "relation": "r",
                "tail": "t",
                "source_file": src,
                "source_chunk_ids": [chunk_id],
            }
        ],
        "hyperedges": [
            {
                "id": "hyper_X",
                "entities": ["a", "b", "c"],
                "description": "d",
                "source_file": src,
                "source_chunk_ids": [chunk_id],
            }
        ],
    }


def main() -> int:
    c = Checker("跨文档合并保持来源配对")

    expected = [
        {"file": "data/raw/md/a.md", "chunk_ids": [3]},
        {"file": "data/raw/md/b.md", "chunk_ids": [9]},
    ]

    global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}
    merge_paper_to_global(global_kg, _paper("a", 3))
    merge_paper_to_global(global_kg, _paper("b", 9))

    node = global_kg["knowledge_nodes"][0]
    c.check("实体来源配对正确", node["source_files"] == expected, node["source_files"])
    c.check(
        "实体无历史字段",
        not any(
            k in node for k in ("source_file", "source_chunk_ids", "source_chunks", "provenance")
        ),
    )
    rel = global_kg["binary_relations"][0]
    c.check("二元关系来源配对正确", rel["source_files"] == expected, rel["source_files"])
    hyp = global_kg["hyperedges"][0]
    c.check("超边来源配对正确", hyp["source_files"] == expected, hyp["source_files"])

    # 重复合并同一篇不应产生重复来源条目
    merge_paper_to_global(global_kg, _paper("a", 3))
    c.check(
        "重复合并幂等",
        global_kg["knowledge_nodes"][0]["source_files"] == expected,
        global_kg["knowledge_nodes"][0]["source_files"],
    )

    # 往返不丢信息
    c.check(
        "from_dict/to_dict 往返保持嵌套",
        KGEntity.from_dict(node).to_dict()["source_files"] == expected,
    )
    c.check("from_dict 后内存镜像已同步", KGEntity.from_dict(node).source_chunk_ids == [3, 9])

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
