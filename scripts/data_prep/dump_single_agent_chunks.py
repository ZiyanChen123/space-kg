#!/usr/bin/env python
"""离线补写「单智能体基线」的分块原文缓存。

为什么需要这个脚本
------------------
``scripts/kg/single_agent_baseline.py`` 给每个知识单元都写了 ``source_files[].chunk_ids``，
但**没有把分块原文落盘** —— 而忠实度核验要靠 ``ChunkStore`` 从
``data/processed/chunks/{stem}_{suffix}_chunks.json`` 把下标还原成文本。
缺了这份缓存，单智能体基线会和 KARMA / kg-gen 一样「解析不到分块」。

好消息是它的切块是**纯确定性**的（``SimpleChunker``：按段落切 + 按字符上限切长段，
不调 LLM），所以不必重跑基线，按同一份代码对同一批原文重算一遍即可，
结果与抽取时逐字一致。

用法::

    python scripts/data_prep/dump_single_agent_chunks.py \
        --file-list config/subset100.txt \
        --suffix baseline_single_agent
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # SimpleChunker 仅在类型注解里出现
    from single_agent_baseline import SimpleChunker

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_chunker_cls():
    """按路径加载 ``SimpleChunker``（scripts/ 不是包，不能直接 import scripts.*）。

    必须复用**同一份**实现：换了切块代码，chunk_id 指向的文本就与抽取时不一致，
    忠实度核验会把条目对错原文块。
    """
    import importlib.util

    path = ROOT / "scripts" / "single_agent_baseline.py"
    spec = importlib.util.spec_from_file_location("_sa_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SimpleChunker


DEFAULT_CHUNK_DIR = ROOT / "data" / "processed" / "chunks"


def dump_one(md_path: Path, chunker: SimpleChunker, chunk_dir: Path, suffix: str) -> int:
    text = md_path.read_text(encoding="utf-8", errors="replace")
    chunks = chunker.chunk_text(text)
    payload = {
        "source_file": md_path.name,
        "cache_suffix": suffix,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "chunk_index": c["chunk_index"],
                "text": c["text"],
                "char_count": c.get("char_count", len(c["text"])),
                "origin": "single_agent_chunk",
            }
            for c in chunks
        ],
    }
    chunk_dir.mkdir(parents=True, exist_ok=True)
    out = chunk_dir / f"{md_path.stem}_{suffix}_chunks.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return len(chunks)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--input", "-i", default="data/raw/md/")
    ap.add_argument(
        "--file-list",
        default="config/subset100.txt",
        help="只处理清单里的文献（与其他方法同一子集）",
    )
    ap.add_argument(
        "--suffix",
        default="baseline_single_agent",
        help="分块缓存后缀；与基线输出目录名一致，核验时用它精确命中",
    )
    ap.add_argument("--chunk-size", type=int, default=3000)
    ap.add_argument("--min-chunk-size", type=int, default=200)
    ap.add_argument("--chunk-dir", default=str(DEFAULT_CHUNK_DIR))
    args = ap.parse_args()

    input_dir = (ROOT / args.input).resolve()
    chunk_dir = (ROOT / args.chunk_dir).resolve()
    chunker = _load_chunker_cls()(chunk_size=args.chunk_size, min_chunk_size=args.min_chunk_size)

    if args.file_list:
        names = [
            ln.strip()
            for ln in (ROOT / args.file_list).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        files = [input_dir / n for n in names if (input_dir / n).exists()]
        missing = [n for n in names if not (input_dir / n).exists()]
        if missing:
            print(f"[warn] 清单里 {len(missing)} 篇在 {input_dir} 找不到（例：{missing[:3]}）")
    else:
        files = sorted(input_dir.glob("*.md"))

    total = 0
    for fp in files:
        n = dump_one(fp, chunker, chunk_dir, args.suffix)
        total += n
        print(f"  {fp.name}: {n} 块")

    print(f"完成：{len(files)} 篇，共 {total} 块 → {chunk_dir}")
    print(f"核验时用 --chunk-suffix {args.suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
