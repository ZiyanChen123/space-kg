"""为归一化检查点抓取 BioPortal 候选。按 (name, type) 生成逐篇候选 JSONL。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

try:
    from dotenv import load_dotenv

    ENV_PATH = ROOT / "config" / ".env"
    if ENV_PATH.is_file():
        load_dotenv(ENV_PATH, override=False)
except Exception:
    pass

from spacekg.evalkit.json_utils import iter_jsonl
from spacekg.kg.storage import RawStore, write_json

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="BioPortal candidate search")
    ap.add_argument("--raw", default="", help="raw paper directory (legacy mode)")
    ap.add_argument("--requests", default="", help="normalization request directory (per-paper mode)")
    ap.add_argument("--out", required=True, help="JSONL file (raw mode) or cache directory (requests mode)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-candidates", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--proxy", default=(
        os.getenv("BIOPORTAL_PROXY")
        or os.getenv("HTTPS_PROXY")
        or os.getenv("HTTP_PROXY")
        or ""
    ), help="optional HTTP(S) proxy for BioPortal; defaults to env")
    ap.add_argument("--types", default="")
    ap.add_argument("--force", action="store_true", help="redo terms already in the output")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()

def _drop_error_rows(path: Path) -> None:
    """Remove failed rows so a resumed run retries them instead of treating
    an API failure as a completed (empty) cache entry."""
    if not path.is_file():
        return
    keep = []
    changed = False
    for line in iter_jsonl(path.read_text(encoding="utf-8")):
        try:
            row = json.loads(line)
        except Exception:
            changed = True
            continue
        if row.get("status") == "error" or row.get("error"):
            changed = True
            continue
        keep.append(line)
    if changed:
        path.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")

def _existing_terms(path: Path) -> set[str]:
    out = set()
    if not path.is_file():
        return out
    for line in iter_jsonl(path.read_text(encoding="utf-8")):
        try:
            row = json.loads(line)
        except Exception:
            continue
        if row.get("name") and row.get("status") != "error" and not row.get("error"):
            out.add(str(row["name"]).strip().lower())
    return out

def _terms_from_raw(raw_dir: Path, wanted_types: set[str]) -> Dict[str, Tuple[str, str]]:
    terms: Dict[str, Tuple[str, str]] = {}
    for rec in RawStore(raw_dir).iter_records():
        for e in rec.entities:
            name = str(e.get("name") or "").strip()
            etype = str(e.get("type") or "Other")
            if not name or (wanted_types and etype not in wanted_types):
                continue
            terms.setdefault(name.lower(), (name, etype))
    return terms

async def main_async(args: argparse.Namespace) -> int:
    from spacekg.agents.core.normalization import (
        AsyncBioPortalClient,
        extract_definition,
        extract_source_from_id,
    )

    if not args.raw and not args.requests:
        print("[fail] 需要 --raw 或 --requests", file=sys.stderr)
        return 2
    if args.force and args.limit:
        print("[fail] --force 会重写整个缓存文件，不能和 --limit 同用", file=sys.stderr)
        return 2

    api_key = (os.getenv("BIOPORTAL_API_KEY") or os.getenv("BIOPORTAL_KEY") or "").strip()
    if not api_key:
        print("[fail] 未设置 BIOPORTAL_API_KEY", file=sys.stderr)
        return 1

    wanted_types = {x.strip() for x in args.types.split(",") if x.strip()}
    client = AsyncBioPortalClient(
        api_key=api_key, proxy=(args.proxy or None), trust_env=False
    )
    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def one(name: str, etype: str) -> Dict[str, Any]:
        async with sem:
            try:
                matches = await client.search_term(
                    name,
                    max_results=args.max_candidates * 2,
                    raise_on_error=True,
                )
            except Exception as exc:
                return {
                    "name": name,
                    "type": etype,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "candidates": [],
                }
        candidates = []
        for rank, match in enumerate(matches[: args.max_candidates]):
            cid = str(match.get("@id") or "")
            label = str(match.get("prefLabel") or "")
            if not cid or not label:
                continue
            synonyms = match.get("synonym") or []
            if isinstance(synonyms, str):
                synonyms = [synonyms]
            candidates.append(
                {
                    "id": cid,
                    "label": label,
                    "definition": extract_definition(match),
                    "synonyms": list(synonyms),
                    "cui": match.get("cui") or "",
                    "ontology": extract_source_from_id(cid),
                    "score": float(match.get("score") or 1.0 / (rank + 1)),
                }
            )
        return {"name": name, "type": etype, "status": "ok", "candidates": candidates}

    async def fill_file(out_file: Path, terms: Dict[str, Tuple[str, str]]) -> Tuple[int, int, int, int, int]:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if not args.force:
            _drop_error_rows(out_file)
        done = set() if args.force else _existing_terms(out_file)
        todo = [(n, t) for k, (n, t) in sorted(terms.items()) if k not in done]
        if args.limit and args.limit > 0:
            todo = todo[: args.limit]
        if args.dry_run:
            return len(terms), len(done), len(todo), 0, 0
        empty = errors = 0
        mode = "w" if args.force else "a"
        with open(out_file, mode, encoding="utf-8") as f:
            tasks = [asyncio.create_task(one(name, etype)) for name, etype in todo]
            for fut in asyncio.as_completed(tasks):
                row = await fut
                if row.get("status") != "ok":
                    errors += 1
                if not row.get("candidates"):
                    empty += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
        return len(terms), len(done), len(todo), empty, errors

    if args.requests:
        req_dir = Path(args.requests)
        if not req_dir.is_dir():
            print(f"[fail] request dir 不存在: {req_dir}", file=sys.stderr)
            return 2
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(req_dir.glob("*.json"))
        files = [p for p in files if p.name != "manifest.json"]
        manifest = {"papers": [], "request_dir": str(req_dir)}
        total_errors = 0
        for req_path in files:
            payload = json.loads(req_path.read_text(encoding="utf-8"))
            stem = payload.get("paper") or req_path.stem
            terms: Dict[str, Tuple[str, str]] = {}
            for e in payload.get("entities") or []:
                name = str(e.get("name") or "").strip()
                etype = str(e.get("type") or "Other")
                if name and (not wanted_types or etype in wanted_types):
                    terms.setdefault(name.lower(), (name, etype))
            out_file = out_dir / f"{stem}.jsonl"
            total, done, todo, empty, errors = await fill_file(out_file, terms)
            if args.dry_run:
                print(f"[candidates] {stem}: terms={total} existing={done} todo={todo}")
                manifest["papers"].append({"paper": stem, "terms": total, "todo": todo})
            else:
                total_errors += errors
                print(
                    f"[candidates] {stem}: terms={total} new={todo} "
                    f"empty={empty} errors={errors}"
                )
                manifest["papers"].append(
                    {
                        "paper": stem,
                        "terms": total,
                        "new": todo,
                        "empty": empty,
                        "errors": errors,
                        "cache": str(out_file),
                    }
                )
        if not args.dry_run:
            write_json(out_dir / "manifest.json", manifest)
        await client.close()
        print(f"[candidates] cache dir -> {out_dir}")
        if total_errors:
            print(
                f"[fail] {total_errors} 个词条检索失败；已成功的保留，重跑同一命令会只补失败项",
                file=sys.stderr,
            )
            return 1
        return 0

    raw_dir = Path(args.raw)
    records = list(RawStore(raw_dir).iter_records())
    if not records:
        print(f"[fail] raw 目录没有记录: {args.raw}", file=sys.stderr)
        return 1
    terms = _terms_from_raw(raw_dir, wanted_types)
    out = Path(args.out)
    total, _done, todo, _empty, errors = await fill_file(out, terms)
    await client.close()
    if args.dry_run:
        print(f"[candidates] terms={total} todo={todo}")
    else:
        print(f"[candidates] wrote {todo} rows -> {out}")
        if errors:
            print(
                f"[fail] {errors} 个词条检索失败；重跑同一命令会只补失败项",
                file=sys.stderr,
            )
            return 1
    return 0

def main() -> int:
    return asyncio.run(main_async(parse_args()))

if __name__ == "__main__":
    raise SystemExit(main())
