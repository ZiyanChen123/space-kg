#!/usr/bin/env python
"""Materialize chunk caches from extraction snapshots."""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from spacekg.tasks.chunk_cache_common import (  # noqa: E402
    clean_and_segment,
    decode_bytes,
    read_pipeline_chunking,
    write_chunks,
)

def snapshot_map(extraction_dir: Path) -> Dict[str, List[Tuple[str, Path]]]:
    """stem -> [(variant, snapshot path), ...]，按优先级排序。

    同一篇可能有多份抽取快照；不能只看第一份（第一份可能没有 segments）。
    """
    priority = ["P4_I1", "P4_I0", "P2", "P3", "P1"]
    dirs = [d for d in extraction_dir.iterdir() if d.is_dir()] if extraction_dir.exists() else []
    names = priority + [d.name for d in sorted(dirs) if d.name not in priority]
    out: Dict[str, List[Tuple[str, Path]]] = {}
    for name in names:
        d = extraction_dir / name
        if not d.exists():
            continue
        for path in sorted(d.glob("*.json")):
            out.setdefault(path.stem, []).append((name, path))
    return out

def main() -> int:
    cfg_chunk, cfg_min = read_pipeline_chunking()
    ap = argparse.ArgumentParser(description="从抽取快照物化 graph 分块缓存（CPU，无 LLM）")
    ap.add_argument("--extraction-dir", default=str(ROOT / "data" / "graph" / "extraction"))
    ap.add_argument("--md-dir", default=str(ROOT / "data" / "raw" / "md"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "chunks"))
    ap.add_argument("--suffix", default="graph")
    ap.add_argument("--fallback-rebuild", action="store_true",
                    help="没有抽取快照的论文，用重建逻辑补齐")
    ap.add_argument("--summaries-out", default="",
                    help="可选：把原始 summaries 导出到独立目录（不要指向 data/processed/summaries）")
    ap.add_argument("--chunk-size", type=int, default=cfg_chunk)
    ap.add_argument("--min-chunk-size", type=int, default=cfg_min)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="覆盖已存在的块缓存")
    ap.add_argument("--verify", action="store_true", help="写完后与快照逐块比对文本")
    ap.add_argument("--strict", action="store_true", help="比对不一致 / 快照缺块文件时返回非零")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    md_dir = Path(args.md_dir)
    out_dir = Path(args.out)
    ext_dir = Path(args.extraction_dir)
    md_files = sorted(md_dir.glob("*.md"))
    if args.limit:
        md_files = md_files[: args.limit]
    if not md_files:
        print(f"[fail] {md_dir} 下没有 .md", file=sys.stderr)
        return 1

    snaps = snapshot_map(ext_dir)
    print(f"[cfg] extraction={ext_dir} snapshots={len(snaps)} md={len(md_files)} out={out_dir} suffix={args.suffix}")

    from_snapshot = rebuilt = skipped = missing = 0
    snap_used: Dict[str, Path] = {}
    for md_path in md_files:
        stem = md_path.stem
        dst = out_dir / f"{stem}_{args.suffix}_chunks.json"
        hit = snaps.get(stem)
        if dst.exists() and not args.force:
            skipped += 1
            if hit:
                snap_used[stem] = hit[0][1]
            continue

        if hit:
            data = {}
            snap_path = None
            for variant, candidate in hit:
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                except Exception as exc:
                    print(f"[warn] 读快照失败 {candidate}: {exc}", file=sys.stderr)
                    continue
                if data.get("segments"):
                    snap_path = candidate
                    break
                print(f"[warn] {stem}: 快照 {variant} 没有 segments，尝试下一份", file=sys.stderr)
            segments = (data.get("segments") or []) if snap_path else []
            if segments and snap_path:
                if not args.dry_run:
                    write_chunks(dst, md_path.name, args.suffix, segments)
                from_snapshot += 1
                snap_used[stem] = snap_path
                continue
            print(f"[warn] {stem}: 所有快照都没有 segments，尝试重建", file=sys.stderr)

        if not args.fallback_rebuild:
            missing += 1
            print(f"[warn] {stem}: 无快照且未开 --fallback-rebuild", file=sys.stderr)
            continue

        segments, _ = clean_and_segment(
            decode_bytes(md_path.read_bytes()),
            md_path.name,
            args.chunk_size,
            args.min_chunk_size,
        )
        if not segments:
            missing += 1
            print(f"[warn] {stem}: 重建结果为空", file=sys.stderr)
            continue
        if not args.dry_run:
            write_chunks(dst, md_path.name, args.suffix, segments)
        rebuilt += 1

    if args.summaries_out and not args.dry_run:
        sdir = Path(args.summaries_out)
        sdir.mkdir(parents=True, exist_ok=True)
        n_sum = 0
        for stem, candidates in snaps.items():
            data = {}
            for _, snap_path in candidates:
                try:
                    data = json.loads(snap_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if data.get("summaries"):
                    break
            summaries = data.get("summaries") or []
            if not summaries:
                continue
            (sdir / f"{stem}_{args.suffix}_summaries.json").write_text(
                json.dumps({"source_file": f"{stem}.md", "cache_suffix": args.suffix,
                            "summaries": summaries}, ensure_ascii=False),
                encoding="utf-8",
            )
            n_sum += 1
        print(f"[summaries] 写出 {n_sum} 篇到 {sdir}（不要把它当 ChunkStore 的 summaries 目录）")

    print(f"[done] 快照 {from_snapshot} 篇 / 重建 {rebuilt} 篇 / 跳过已存在 {skipped} 篇 / 缺数据 {missing} 篇"
          f"{'（dry-run，未写盘）' if args.dry_run else ''}")

    if args.verify:
        checked = same = diff = absent = 0
        examples: List[str] = []
        for stem, snap_path in sorted(snap_used.items()):
            chunk_path = out_dir / f"{stem}_{args.suffix}_chunks.json"
            if not chunk_path.exists():
                absent += 1
                continue
            try:
                original = json.loads(snap_path.read_text(encoding="utf-8"))
                made = json.loads(chunk_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            a = [s.get("text", "") for s in (original.get("segments") or [])]
            b = [s.get("text", "") for s in (made.get("chunks") or [])]
            checked += 1
            if a == b:
                same += 1
            else:
                diff += 1
                if len(examples) < 5:
                    examples.append(f"{stem}({len(a)} vs {len(b)})")
        print(f"[verify] 与快照逐块比对 {checked} 篇：一致 {same} / 不一致 {diff} / 缺文件 {absent}")
        for item in examples:
            print(f"  [diff] {item}")
        if diff or (args.strict and absent):
            print("[fail] 物化结果与抽取快照不一致", file=sys.stderr)
            return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
