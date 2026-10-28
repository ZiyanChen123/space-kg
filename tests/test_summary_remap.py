"""启用 summarizer 的配置里，分块索引必须先经 parent_chunk_index 回映射。

summarizer 会按列表位置重编号（真实父块号在 ``parent_chunk_index``），而摘要位置
通常落在原始块数范围内 —— 直接拿它去查分块缓存会命中"编号相同但内容无关"的另一块。
12 个消融组里有 10 个开了摘要，所以这条路径是常态而非例外。
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.reasoning.chunk_store import ChunkStore  # noqa: E402
from tests.checker import Checker  # noqa: E402

#: 10 个摘要，父块号 ≠ 位置（模拟真实数据：0..11 被压成 0..9）
PARENTS = [0, 1, 2, 4, 5, 6, 7, 9, 10, 12]


def main() -> int:
    c = Checker("摘要位置 -> 父块号 回映射")

    tmp = Path(tempfile.mkdtemp(prefix="chunkmap_"))
    cd, sd = tmp / "chunks", tmp / "summaries"
    cd.mkdir()
    sd.mkdir()

    (cd / "doc_abl_P2_x_chunks.json").write_text(
        json.dumps({"chunks": [{"chunk_index": i, "text": f"RAW-CHUNK-{i}"} for i in range(13)]}),
        encoding="utf-8",
    )
    (sd / "doc_abl_P2_x_summaries.json").write_text(
        json.dumps(
            {
                "summaries": [
                    {"chunk_index": i, "parent_chunk_index": p, "summary": f"SUMMARY-{i}"}
                    for i, p in enumerate(PARENTS)
                ]
            }
        ),
        encoding="utf-8",
    )

    store = ChunkStore(chunk_dir=cd, summary_dir=sd, cache_suffix="abl_P2_x")
    res = store.get_chunks("data/raw/md/doc.md", [3, 7])
    c.check(
        "启用摘要时按父块号取原文",
        [x.text for x in res.found] == [f"RAW-CHUNK-{PARENTS[3]}", f"RAW-CHUNK-{PARENTS[7]}"],
        [x.text for x in res.found],
    )
    c.check("给出回映射说明", any("parent_chunk_index" in n for n in res.notes), res.notes)
    c.check("第 3 号摘要不再误取 RAW-CHUNK-3", res.found[0].text != "RAW-CHUNK-3")

    plain = ChunkStore(chunk_dir=cd, summary_dir=tmp / "none", cache_suffix="abl_P1_x")
    r2 = plain.get_chunks("data/raw/md/doc.md", [3, 7])
    c.check(
        "无摘要缓存时保持原样",
        [x.text for x in r2.found] == ["RAW-CHUNK-3", "RAW-CHUNK-7"],
        [x.text for x in r2.found],
    )

    (sd / "doc2_abl_P2_x_summaries.json").write_text(
        json.dumps({"summaries": [{"chunk_index": 0, "summary": "S"}]}), encoding="utf-8"
    )
    (cd / "doc2_abl_P2_x_chunks.json").write_text(
        json.dumps(
            {
                "chunks": [
                    {"chunk_index": 0, "text": "RAW-CHUNK-0"},
                    {"chunk_index": 1, "text": "RAW-CHUNK-1"},
                ]
            }
        ),
        encoding="utf-8",
    )
    r3 = store.get_chunks("data/raw/md/doc2.md", [1])
    c.check(
        "摘要缺 parent_chunk_index 时退回原号",
        [x.text for x in r3.found] == ["RAW-CHUNK-1"],
        [x.text for x in r3.found],
    )

    c.check("Chunk.to_dict 带 parent_chunk_index", "parent_chunk_index" in res.found[0].to_dict())

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
