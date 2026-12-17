#!/usr/bin/env python
"""预取 PubTator 标注并写入本地缓存。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import argparse
import json
import sys
import time
from pathlib import Path

MANIFEST = "prefetch_manifest.json"

def _names(file_list: Path) -> list[str]:
    names: list[str] = []
    for line in file_list.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        names.append(Path(line).name)
    return names

def _doi(name: str) -> str:
    return Path(name).stem.replace("_", "/")

def _load_manifest(cache_dir: Path) -> dict:
    path = cache_dir / MANIFEST
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}

def _save_manifest(cache_dir: Path, data: dict) -> None:
    path = cache_dir / MANIFEST
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def main() -> int:
    ap = argparse.ArgumentParser(description="Prefetch / verify PubTator annotations")
    ap.add_argument("--file-list", required=True)
    ap.add_argument("--cache-dir", default="cache/pubtator")
    ap.add_argument("--verify", action="store_true", help="只查缓存，不联网")
    ap.add_argument("--sleep", type=float, default=0.2, help="每篇额外等待秒数")
    ap.add_argument("--min-nonempty", type=int, default=1, help="至少多少篇有真实标注")
    args = ap.parse_args()

    file_list = Path(args.file_list)
    if not file_list.is_absolute():
        file_list = ROOT / file_list
    if not file_list.is_file():
        print(f"[prefetch][fail] 文件清单不存在: {file_list}", file=sys.stderr)
        return 2

    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    names = _names(file_list)
    dois = [_doi(n) for n in names]
    manifest = _load_manifest(cache_dir)

    if args.verify:
        from spacekg.agents.annotation.pubtator_annotator import PubTatorAnnotator

        ann = PubTatorAnnotator(cache_dir=cache_dir, offline=True)
        missing: list[str] = []
        for name, doi in zip(names, dois):
            entry = manifest.get(doi) or {}
            status = entry.get("status")
            if status not in ("cached", "empty"):
                missing.append(f"{name} ({status or 'no manifest entry'})")
            elif status == "cached":
                if ann._load_annotation_cache(doi, "doi") is None:
                    missing.append(f"{name} (cache file missing)")
        if missing:
            print(
                f"[prefetch][fail] PubTator 缓存覆盖 {len(names) - len(missing)}/{len(names)}；"
                f"缺 {len(missing)} 篇（例：{missing[:3]}）",
                file=sys.stderr,
            )
            return 1
        nonempty = sum(1 for d in dois if (manifest.get(d) or {}).get("status") == "cached")
        print(f"[prefetch][ok] PubTator 缓存覆盖 {len(names)}/{len(names)}（有标注 {nonempty} 篇）")
        return 0

    from spacekg.agents.annotation.pubtator_annotator import PubTatorAnnotator

    cache_dir.mkdir(parents=True, exist_ok=True)
    ann = PubTatorAnnotator(cache_dir=cache_dir, offline=False)
    errors: list[str] = []
    nonempty = 0
    for i, (name, doi) in enumerate(zip(names, dois), 1):
        entry = manifest.get(doi) or {}
        if entry.get("status") in ("cached", "empty"):
            if entry.get("status") == "cached":
                nonempty += 1
            print(f"[{i}/{len(names)}] cached {name}")
            continue
        try:
            annotations = ann.annotate_by_doi(doi)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            manifest[doi] = {"status": "error", "name": name, "error": str(exc)}
            _save_manifest(cache_dir, manifest)
            print(f"[{i}/{len(names)}] ERROR {name}: {exc}", file=sys.stderr)
            continue
        status = "cached" if annotations else "empty"
        if annotations:
            nonempty += 1
        manifest[doi] = {"status": status, "name": name, "count": len(annotations)}
        _save_manifest(cache_dir, manifest)
        print(f"[{i}/{len(names)}] {status} {name} ({len(annotations)} annotations)")
        if args.sleep > 0:
            time.sleep(args.sleep)

    _save_manifest(cache_dir, manifest)
    if errors:
        print(
            f"[prefetch][fail] {len(errors)} 篇失败（已成功的保留，可重跑续传）："
            f"{errors[:3]}",
            file=sys.stderr,
        )
        return 1
    if nonempty < args.min_nonempty:
        print(
            f"[prefetch][fail] 只有 {nonempty} 篇拿到标注（阈值 {args.min_nonempty}）。"
            "检查 login01 是否能访问 PubTator，或确认 DOI 是否正确。",
            file=sys.stderr,
        )
        return 1
    print(f"[prefetch][ok] {len(names)} 篇完成，有标注 {nonempty} 篇；缓存: {cache_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
