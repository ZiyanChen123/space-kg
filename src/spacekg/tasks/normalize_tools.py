"""归一化缓存/召回自检工具。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from spacekg.evalkit.json_utils import iter_jsonl

def _terms(record) -> set[str]:
    out = set()
    for e in record.entities:
        name = str(e.get("name") or "").strip()
        if name:
            out.add(name.lower())
    return out

def _load_rows(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in iter_jsonl(path.read_text(encoding="utf-8")):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"name": "", "status": "error", "error": "malformed JSON line"})
    return rows

def run_check_cache(args: argparse.Namespace) -> int:
    from spacekg.kg.storage import RawStore

    raw = RawStore(Path(args.raw))
    cache = Path(args.cache)
    if not cache.is_dir():
        print(f"[fail] cache dir 不存在: {cache}", file=sys.stderr)
        return 1

    papers = []
    totals = Counter()
    failed = False
    for rec in raw.iter_records():
        stem = Path(rec.source_file).stem
        expected = _terms(rec)
        rows = _load_rows(cache / f"{stem}.jsonl")
        got = {str(r.get("name") or "").strip().lower() for r in rows if r.get("name")}
        errors = [
            str(r.get("name") or "<unnamed>")
            for r in rows
            if r.get("status") == "error" or r.get("error")
        ]
        empty = [
            str(r.get("name") or "")
            for r in rows
            if r.get("name") and not (r.get("candidates") or [])
        ]
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        papers.append(
            {
                "paper": stem,
                "expected_terms": len(expected),
                "cached_terms": len(got),
                "missing_terms": missing,
                "extra_terms": extra,
                "error_rows": errors,
                "empty_rows": empty,
            }
        )
        totals["papers"] += 1
        totals["expected_terms"] += len(expected)
        totals["cached_terms"] += len(got)
        totals["missing_terms"] += len(missing)
        totals["extra_terms"] += len(extra)
        totals["error_rows"] += len(errors)
        totals["empty_rows"] += len(empty)
        if not rows and expected:
            print(f"[fail] {stem}: 缺 cache 文件 {cache / (stem + '.jsonl')}", file=sys.stderr)
            failed = True
        elif missing:
            print(f"[fail] {stem}: 缺 {len(missing)} 个词条（例：{missing[:5]}）", file=sys.stderr)
            failed = True
        if errors:
            print(f"[fail] {stem}: {len(errors)} 条检索错误（例：{errors[:3]}）", file=sys.stderr)
            failed = True

    ratio = totals["empty_rows"] / max(1, totals["cached_terms"])
    report = {
        "raw_dir": str(args.raw),
        "cache_dir": str(args.cache),
        "totals": dict(totals),
        "empty_ratio": round(ratio, 3),
        "max_empty_ratio": args.max_empty_ratio,
        "papers": papers,
    }
    print(
        json.dumps(
            {k: report[k] for k in ("raw_dir", "cache_dir", "totals", "empty_ratio")},
            ensure_ascii=False,
            indent=2,
        )
    )
    if ratio > args.max_empty_ratio:
        print(
            f"[fail] 空候选比例 {ratio:.1%} > {args.max_empty_ratio:.1%}；"
            "BioPortal 限流/断网或查询异常时不能继续 resolve（确属正常可用 --max-empty-ratio）",
            file=sys.stderr,
        )
        failed = True
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[report] -> {out}")
    if failed:
        return 1
    print(f"[ok] {totals['papers']} 篇 / {totals['expected_terms']} 个词条全部有候选缓存")
    return 0

def norm_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text or "")).lower()
    t = re.sub(r"[\-–—_/]+", " ", t)
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    return t

def load_entities(raw_dir: Path):
    from spacekg.kg.storage import RawStore

    entities = {}
    relations = defaultdict(int)
    papers = 0
    for rec in RawStore(raw_dir).iter_records():
        papers += 1
        for e in rec.entities:
            name = str(e.get("name") or "").strip()
            etype = str(e.get("type") or "Other")
            if not name:
                continue
            entities.setdefault((norm_text(name), etype), name)
        for r in rec.binary_relations:
            relations[norm_text(r.get("head"))] += 1
            relations[norm_text(r.get("tail"))] += 1
    return papers, entities, relations

def load_cache(cache_dir: Path):
    table = {}
    paths = sorted(cache_dir.glob("*.jsonl")) if cache_dir.is_dir() else [cache_dir]
    for path in paths:
        for line in iter_jsonl(path.read_text(encoding="utf-8")):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            term = str(row.get("name") or row.get("term") or "").strip()
            if term:
                table.setdefault(norm_text(term), list(row.get("candidates") or []))
    return table

def run_recall(args: argparse.Namespace) -> int:
    raw_dir = Path(args.raw)
    papers, entities, relations = load_entities(raw_dir)
    table = load_cache(Path(args.cache))

    counts = Counter()
    misses = []
    by_type = defaultdict(Counter)
    with_rel = 0

    for (key, etype), surface in sorted(entities.items()):
        cands = table.get(key) or []
        counts["keys"] += 1
        by_type[etype]["keys"] += 1
        if relations.get(key):
            with_rel += 1
            counts["with_relation_context"] += 1
        if not cands:
            counts["empty"] += 1
            by_type[etype]["empty"] += 1
            continue
        labels = []
        for c in cands:
            labels.append(norm_text(c.get("label") or c.get("prefLabel") or ""))
            for syn in c.get("synonyms") or c.get("synonym") or []:
                labels.append(norm_text(syn))
        counts["max_candidates"] = max(counts["max_candidates"], len(cands))
        if key in labels:
            counts["exact_hit"] += 1
            by_type[etype]["exact_hit"] += 1
        elif any(
            len(key) >= 4 and len(lab) >= 4 and (key in lab or lab in key)
            for lab in labels
            if lab
        ):
            counts["contains_hit"] += 1
            by_type[etype]["contains_hit"] += 1
        else:
            counts["no_hit"] += 1
            by_type[etype]["no_hit"] += 1
            if len(misses) < args.show_misses:
                misses.append(
                    {
                        "mention": surface,
                        "type": etype,
                        "candidates": [
                            (c.get("label") or c.get("prefLabel") or "") for c in cands
                        ],
                    }
                )

    keys = max(1, counts["keys"])
    ceiling = (counts["exact_hit"] + counts["contains_hit"]) / keys
    report = {
        "raw_dir": str(raw_dir),
        "cache_dir": str(args.cache),
        "papers": papers,
        "unique_keys": counts["keys"],
        "candidate_empty": counts["empty"],
        "with_relation_context": with_rel,
        "relation_context_ratio": round(with_rel / keys, 3),
        "exact_hit": counts["exact_hit"],
        "contains_hit": counts["contains_hit"],
        "no_hit": counts["no_hit"],
        "max_candidates_per_term": counts["max_candidates"],
        "recall_ceiling": round(ceiling, 3),
        "by_type": {
            t: {k: v for k, v in c.items()}
            for t, c in sorted(by_type.items(), key=lambda x: -x[1]["keys"])
        },
    }

    decisions_path = Path(args.decisions)
    if decisions_path.is_file():
        from spacekg.agents.core.cache_identity import model_tag
        from spacekg.agents.core.normalization import DECISION_SIGNATURE

        suffix = f"|{DECISION_SIGNATURE}|{model_tag()}"
        mapped = unmapped = 0
        for line in iter_jsonl(decisions_path.read_text(encoding="utf-8")):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not str(row.get("k") or "").endswith(suffix):
                continue
            status = (row.get("v") or {}).get("status")
            if status == "mapped":
                mapped += 1
            elif status == "unmapped":
                unmapped += 1
        total = max(1, mapped + unmapped)
        report["current_mapping_rate"] = round(mapped / total, 3)
        report["decision_cache_entries"] = mapped + unmapped
        report["headroom"] = round(report["recall_ceiling"] - mapped / total, 3)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if misses:
        print("\n# 候选里连「看起来对得上」的都没有（判定器无能为力），例如：")
        for m in misses:
            print(f"- [{m['type']}] {m['mention']}  ->  {m['candidates']}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n[report] -> {args.out}")
    return 0

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="normalize_tools", description="归一化缓存/召回自检")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check-cache", help="候选缓存覆盖率预检")
    pc.add_argument("--raw", required=True)
    pc.add_argument("--cache", required=True)
    pc.add_argument("--max-empty-ratio", type=float, default=0.9)
    pc.add_argument("--out", default="")
    pc.set_defaults(func=run_check_cache)

    pr = sub.add_parser("recall", help="候选召回上限报告")
    pr.add_argument("--raw", required=True)
    pr.add_argument("--cache", required=True)
    pr.add_argument("--decisions", default="cache/normalization/decisions.jsonl")
    pr.add_argument("--out", default="")
    pr.add_argument("--show-misses", type=int, default=10)
    pr.set_defaults(func=run_recall)
    return ap

def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
