"""来源字段规范化（nested source_files）的读写、兼容与合并规则。

覆盖真实故障：`kg_global_P1.json` 里实体带扁平的
`source_file` / `source_files` / `source_chunk_ids` / `source_chunks`，
文件与分块索引无法配对，因而无法回溯原文。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.data_types import (  # noqa: E402
    BinaryRelation,
    Hyperedge,
    KGEntity,
    get_source_entries,
    merge_into,
    source_chunk_ids,
    source_file_names,
    source_is_ambiguous,
)
from tests.checker import Checker  # noqa: E402


def main() -> int:
    c = Checker("来源字段 schema")

    # 1) 新形态：to_dict 只写嵌套 source_files
    e = KGEntity(
        name="thrombosis",
        entity_type="PHENOTYPE",
        evidence_sentence="...",
        source_file="data/raw/md/a.md",
        source_chunk_ids=[1],
    )
    d = e.to_dict()
    c.check(
        "to_dict 写出嵌套 source_files",
        d["source_files"] == [{"file": "data/raw/md/a.md", "chunk_ids": [1]}],
        d["source_files"],
    )
    for legacy in ("source_file", "source_chunk_ids", "source_chunks", "provenance"):
        c.check(f"to_dict 不再输出 {legacy}", legacy not in d, list(d))

    # 2) 旧形态读入（用户文件里的真实结构）
    legacy_entity = {
        "id": "ent_x",
        "name": "thrombosis",
        "type": "PHENOTYPE",
        "description": "d",
        "evidence_sentence": "ev",
        "source_file": "data/raw/md/10.1001_x.md",
        "source_files": ["data/raw/md/10.1001_x.md"],
        "source_chunk_ids": [1],
        "source_chunks": ["ev"],
        "quality": {"confidence": 1.0},
    }
    e2 = KGEntity.from_dict(legacy_entity)
    c.check(
        "旧扁平字段 -> 嵌套",
        e2.to_dict()["source_files"] == [{"file": "data/raw/md/10.1001_x.md", "chunk_ids": [1]}],
        e2.to_dict()["source_files"],
    )
    c.check("单文档旧形态不算歧义", not source_is_ambiguous(e2))

    # 3) 旧扁平多文件 + 并集 ids：配对已丢失，必须标歧义而不是瞎猜
    ambiguous = {
        "name": "Y",
        "source_files": ["a.md", "b.md"],
        "source_chunk_ids": [1, 7],
        "quality": {},
    }
    e3 = KGEntity.from_dict(ambiguous)
    c.check("旧多文件形态标记为歧义", source_is_ambiguous(e3), e3.to_dict()["source_files"])

    # 4) 旧 provenance 形态可读
    prov_old = {
        "name": "Z",
        "provenance": [
            {"source_file": "a.md", "source_chunk_ids": [1]},
            {"source_file": "b.md", "source_chunk_ids": [7]},
        ],
    }
    e4 = KGEntity.from_dict(prov_old)
    c.check(
        "旧 provenance -> 嵌套",
        e4.to_dict()["source_files"]
        == [{"file": "a.md", "chunk_ids": [1]}, {"file": "b.md", "chunk_ids": [7]}],
        e4.to_dict()["source_files"],
    )
    c.check("旧 provenance 形态不算歧义", not source_is_ambiguous(e4))

    # 5) 合并必须保持 (文件, 分块) 配对
    a = KGEntity(name="X", source_file="a.md", source_chunk_ids=[1, 2])
    b = KGEntity(name="X", source_file="b.md", source_chunk_ids=[7])
    merge_into(a, b)
    c.check(
        "合并保持配对",
        {x["file"]: x["chunk_ids"] for x in a.source_files} == {"a.md": [1, 2], "b.md": [7]},
        a.source_files,
    )
    c.check("合并后文件列表去重", source_file_names(a) == ["a.md", "b.md"], source_file_names(a))
    c.check("合并后索引取并集", source_chunk_ids(a) == [1, 2, 7], source_chunk_ids(a))

    # 6) dict 路径：写回嵌套并清除全部历史字段
    d1 = {
        "source_files": ["a.md"],
        "source_chunk_ids": [1],
        "source_file": "a.md",
        "source_chunks": ["ev"],
        "provenance": [],
    }
    merge_into(d1, {"source_files": ["b.md"], "source_chunk_ids": [9]})
    c.check(
        "dict 合并写回嵌套",
        d1["source_files"]
        == [{"file": "a.md", "chunk_ids": [1]}, {"file": "b.md", "chunk_ids": [9]}],
        d1["source_files"],
    )
    for legacy in ("source_file", "source_chunk_ids", "source_chunks", "provenance"):
        c.check(f"dict 合并清除 {legacy}", legacy not in d1, list(d1))

    # 7) 读写往返幂等
    rt = KGEntity.from_dict(e2.to_dict()).to_dict()
    c.check("往返幂等", rt["source_files"] == e2.to_dict()["source_files"], rt["source_files"])

    # 8) 对象 setter 路径：直接改 source_files 后读取方仍能拿到正确配对
    obj = KGEntity(name="W")
    obj.source_files = [{"file": "c.md", "chunk_ids": [5]}]
    c.check(
        "直接赋值 source_files 后读取正确",
        get_source_entries(obj) == [{"file": "c.md", "chunk_ids": [5]}],
        get_source_entries(obj),
    )

    # 9) BinaryRelation / Hyperedge
    br = BinaryRelation(head="A", relation="r", tail="B", source_file="a.md", source_chunk_ids=[4])
    c.check(
        "二元关系嵌套",
        br.to_dict()["source_files"] == [{"file": "a.md", "chunk_ids": [4]}],
        br.to_dict()["source_files"],
    )
    he = Hyperedge(
        entities=["A", "B", "C"], description="d", source_file="c.md", source_chunk_ids=[0]
    )
    c.check(
        "超边嵌套",
        he.to_dict()["source_files"] == [{"file": "c.md", "chunk_ids": [0]}],
        he.to_dict()["source_files"],
    )
    c.check(
        "超边不残留旧字段",
        not any(
            k in he.to_dict()
            for k in ("source_file", "source_chunk_ids", "source_chunks", "provenance")
        ),
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
