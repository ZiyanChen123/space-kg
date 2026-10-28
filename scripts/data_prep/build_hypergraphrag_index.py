#!/usr/bin/env python
"""build_hypergraphrag_index.py — 为 HyperGraphRAG 基线预建索引（只建一次）。

语料与 LightRAG 基线完全相同：``config/subset100.txt`` + ``data/raw/md/``。
产物落在 ``--working-dir``（默认 ``data/processed/hypergraphrag_index``）。

与 ``build_lightrag_index.py`` 的三点差别：
1. 上游把 KV / 向量 / 图分别落盘（kv_store_*.json、*.graphml、vdb_*.json），
   没有 ``initialize_storages``，构造即初始化；
2. 分块用 tiktoken（1200 tokens / 100 overlap），不是字符数；
3. LLM 与 embedding 都走我们自己的 OpenAI 兼容接入点，不依赖上游的 OpenAI 默认值。

用法（集群）::

    export PYTHONPATH=$HOME/HyperGraphRAG:$PYTHONPATH
    conda run -n hgrag_env python scripts/data_prep/build_hypergraphrag_index.py --limit 2
    # 正式：
    conda run -n hgrag_env python scripts/data_prep/build_hypergraphrag_index.py

断点续建：``working_dir/inserted.json`` 记录已完成的文件名，重跑会自动跳过。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import List

def _find_root() -> Path:
    """向上找到仓库根（含 config/pipeline.yaml）；本地 scripts/data_prep/ 与
    集群 scripts/ 两种布局都能用。"""
    for p in Path(__file__).resolve().parents:
        if (p / "config" / "pipeline.yaml").exists():
            return p
    return Path(__file__).resolve().parents[2]


ROOT = _find_root()
sys.path.insert(0, str(ROOT))

from agent.hypergraphrag_adapter import (  # noqa: E402
    DEFAULT_WORKING_DIR,
    HyperGraphRAGConfig,
    create_hypergraphrag,
    index_status,
)


def load_dotenv_like_project() -> None:
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    env_path = ROOT / "config" / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def read_docs(file_list: Path, input_dir: Path) -> List[tuple[str, str]]:
    names = [
        ln.strip()
        for ln in file_list.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    docs = []
    for name in names:
        p = input_dir / name
        if not p.exists():
            print(f"  [WARN] 缺文件：{p}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace").strip()
        if len(text) < 200:
            print(f"  [WARN] 文本过短，跳过：{name}")
            continue
        docs.append((name, text))
    return docs


def load_done(working_dir: Path) -> set:
    f = working_dir / "inserted.json"
    if not f.exists():
        return set()
    try:
        return set(json.loads(f.read_text(encoding="utf-8")))
    except Exception:
        return set()


def save_done(working_dir: Path, done: set) -> None:
    (working_dir / "inserted.json").write_text(
        json.dumps(sorted(done), ensure_ascii=False, indent=1), encoding="utf-8"
    )


async def main_async(args) -> int:
    load_dotenv_like_project()
    working_dir = Path(args.working_dir)
    if not working_dir.is_absolute():
        working_dir = ROOT / working_dir
    working_dir.mkdir(parents=True, exist_ok=True)

    docs = read_docs(Path(args.file_list), Path(args.input_dir))
    if args.limit:
        docs = docs[: args.limit]
    done = load_done(working_dir)
    todo = [(n, t) for n, t in docs if n not in done]
    print(f"  文档 {len(docs)} 篇，已完成 {len(done)}，本次待建 {len(todo)}")

    cfg = HyperGraphRAGConfig.from_env(
        working_dir=str(working_dir),
        endpoint=getattr(args, "endpoint", None),
        mode=args.mode,
        top_k=args.top_k,
    )
    cfg.llm_max_async = args.llm_max_async
    cfg.embedding_max_async = args.embedding_max_async
    cfg.gleaning = args.gleaning
    cfg.chunk_token_size = args.chunk_tokens
    cfg.llm_max_tokens = args.llm_max_tokens
    print(f"  接入点: {cfg.resolved()}")
    if args.dry_run:
        print("  [dry-run] 不实际建索引")
        return 0
    if not todo:
        print("  没有待建文档")
        return 0

    rag = create_hypergraphrag(cfg)
    started_all = time.monotonic()
    failures = []
    for i, (name, text) in enumerate(todo, start=1):
        t0 = time.monotonic()
        try:
            await rag.ainsert(text)
            done.add(name)
            save_done(working_dir, done)
            print(f"  [{i}/{len(todo)}] {name}  {time.monotonic() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001 - 单篇失败不影响整体
            failures.append((name, str(e)[:200]))
            print(f"  [{i}/{len(todo)}] FAIL {name}: {type(e).__name__}: {e}")
            await asyncio.sleep(5)
    total = time.monotonic() - started_all
    print(f"  完成 {len(todo) - len(failures)}/{len(todo)}，用时 {total/60:.1f} min")
    if failures:
        print("  失败清单：")
        for name, err in failures:
            print(f"    - {name}: {err}")
    status = index_status(str(working_dir))
    print(f"  索引状态：{status}")
    return 0 if not failures else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="为 HyperGraphRAG 预建索引")
    ap.add_argument("--file-list", default="config/subset100.txt")
    ap.add_argument("--input-dir", default="data/raw/md")
    ap.add_argument("--working-dir", default=DEFAULT_WORKING_DIR)
    ap.add_argument("--limit", type=int, default=0, help="只建前 N 篇（校准用）")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "local", "global", "naive"])
    ap.add_argument("--top-k", type=int, default=60)
    ap.add_argument("--llm-max-async", type=int, default=2)
    ap.add_argument("--llm-max-tokens", type=int, default=6000,
                    help="单次生成上限（本地 9B 会退化成长输出，必须封顶）")
    ap.add_argument("--gleaning", type=int, default=0,
                    help="上游默认 2；本地模型建议 0，否则建索引时间翻三倍")
    ap.add_argument("--chunk-tokens", type=int, default=1800,
                    help="分块大小（tokens）；上游默认 1200，调大减少调用次数")
    ap.add_argument("--embedding-max-async", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
