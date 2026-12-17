#!/usr/bin/env python
"""Rebuild chunk caches from raw markdown."""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from spacekg.tasks.chunk_cache_common import (  # noqa: E402
    clean_and_segment,
    decode_bytes,
    read_pipeline_chunking,
    write_chunks,
)

def raw_graph_index(raw_dir: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """stem -> {max_chunk_id, text_length}，用于构建一致性校验。"""
    out: Dict[str, Dict[str, Any]] = {}
    if not raw_dir or not raw_dir.exists():
        return out
    for path in sorted(raw_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        source = str(data.get("source_file") or "")
        if not source:
            continue
        stem = Path(source).stem
        max_id = -1
        for kind in ("binary_relations", "hyperedges"):
            for item in data.get(kind) or []:
                sf = item.get("source_files") or (item.get("properties") or {}).get("source_files")
                if isinstance(sf, str):
                    try:
                        sf = json.loads(sf)
                    except Exception:
                        sf = []
                for entry in sf or []:
                    if isinstance(entry, dict):
                        for cid in entry.get("chunk_ids") or []:
                            try:
                                max_id = max(max_id, int(cid))
                            except (TypeError, ValueError):
                                pass
        out[stem] = {
            "max_chunk_id": max_id,
            "text_length": int((data.get("metadata") or {}).get("text_length") or 0),
        }
    return out

def main() -> int:
    cfg_chunk, cfg_min = read_pipeline_chunking()
    ap = argparse.ArgumentParser(description="重建 graph 分块缓存（CPU，无 LLM）")
    ap.add_argument("--md-dir", default=str(ROOT / "data" / "raw" / "md"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "chunks"))
    ap.add_argument("--suffix", default="graph", help="缓存后缀，产物为 {stem}_{suffix}_chunks.json")
    ap.add_argument("--chunk-size", type=int, default=cfg_chunk)
    ap.add_argument("--min-chunk-size", type=int, default=cfg_min)
    ap.add_argument("--raw-check", default=str(ROOT / "data" / "graph" / "raw" / "P4_I1"),
                    help="用该目录的 raw 图核对 text_length / 最大 chunk_id；传空字符串跳过")
    ap.add_argument("--verify-extraction", action="store_true",
                    help="与 data/graph/extraction 的抽取快照逐块比对（构建时保存的原始 segments）")
    ap.add_argument("--extraction-dir", default=str(ROOT / "data" / "graph" / "extraction"),
                    help="抽取快照根目录（配合 --verify-extraction）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="覆盖已存在的缓存")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写盘")
    ap.add_argument("--strict", action="store_true", help="一致性校验不通过时返回非零")
    args = ap.parse_args()

    md_dir = Path(args.md_dir)
    out_dir = Path(args.out)
    if not md_dir.exists():
        print(f"[fail] md 目录不存在: {md_dir}", file=sys.stderr)
        return 1
    md_files = sorted(md_dir.glob("*.md"))
    if args.limit:
        md_files = md_files[: args.limit]
    if not md_files:
        print(f"[fail] {md_dir} 下没有 .md", file=sys.stderr)
        return 1

    refs = raw_graph_index(Path(args.raw_check)) if args.raw_check else {}
    print(f"[cfg] chunk_size={args.chunk_size} min_chunk_size={args.min_chunk_size} suffix={args.suffix}")
    print(f"[cfg] md_dir={md_dir} out={out_dir} papers={len(md_files)}")

    written = skipped = total_chunks = 0
    len_bad: List[str] = []
    id_bad: List[str] = []
    max_seen = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for md_path in md_files:
        stem = md_path.stem
        dst = out_dir / f"{stem}_{args.suffix}_chunks.json"
        if dst.exists() and not args.force:
            skipped += 1
            continue

        raw = decode_bytes(md_path.read_bytes())
        segments, expanded = clean_and_segment(
            raw, f"{stem}.md", args.chunk_size, args.min_chunk_size
        )
        if not segments:
            print(f"[warn] {stem}: 分块为空，跳过", file=sys.stderr)
            continue

        if not args.dry_run:
            write_chunks(dst, f"{stem}.md", args.suffix, segments)

        written += 1
        total_chunks += len(segments)
        max_seen = max(max_seen, len(segments))

        ref = refs.get(stem)
        if ref:
            if ref["text_length"] and abs(ref["text_length"] - len(expanded)) > 2:
                len_bad.append(stem)
            if ref["max_chunk_id"] >= len(segments):
                id_bad.append(stem)

    print(f"[done] 写入 {written} 篇 / 跳过 {skipped} 篇 / 共 {total_chunks} 块 / 单篇最大 {max_seen} 块"
          f"{'（dry-run，未写盘）' if args.dry_run else ''}")
    if refs:
        checked = len(refs)
        print(f"[check] 对照 raw 图 {checked} 篇：text_length 不一致 {len(len_bad)} 篇，"
              f"chunk_id 越界 {len(id_bad)} 篇")
        for stem in (len_bad + id_bad)[:10]:
            print(f"  [warn] {stem}")
        if (len_bad or id_bad) and args.strict:
            print("[fail] 重建结果与构建记录不一致，拒绝继续（检查 pipeline.yaml / md 是否被改动）",
                  file=sys.stderr)
            return 2

    if args.verify_extraction:
        ext_root = Path(args.extraction_dir)
        checked = same = diff = absent = 0
        examples: List[str] = []
        if ext_root.exists():
            for snap in sorted(ext_root.glob("*/*.json")):
                chunk_path = out_dir / f"{snap.stem}_{args.suffix}_chunks.json"
                if not chunk_path.exists():
                    absent += 1
                    continue
                try:
                    original = json.loads(snap.read_text(encoding="utf-8"))
                    rebuilt = json.loads(chunk_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                orig_texts = [s.get("text", "") for s in (original.get("segments") or [])]
                reb_texts = [s.get("text", "") for s in (rebuilt.get("chunks") or [])]
                checked += 1
                if orig_texts == reb_texts:
                    same += 1
                else:
                    diff += 1
                    if len(examples) < 5:
                        examples.append(f"{snap.stem}({len(orig_texts)} vs {len(reb_texts)})")
        print(f"[verify] 抽取快照比对 {checked} 篇：逐字一致 {same}，不一致 {diff}，缺块文件 {absent}")
        if examples:
            for item in examples:
                print(f"  [diff] {item}")
        if diff or (args.strict and absent):
            print("[fail] 重建分块与构建时的抽取快照不一致，拒绝继续", file=sys.stderr)
            return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
