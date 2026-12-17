#!/usr/bin/env python
"""Inspect and index evaluation run directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List

from spacekg.evalkit import runs as store

def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)

def resolve_run(name: str) -> Path:
    """把 run_id、绝对/相对路径解析成运行目录。"""
    path = Path(name)
    if path.is_dir():
        return path
    candidate = store.runs_root() / name
    if candidate.is_dir():
        return candidate
    raise SystemExit(f"[fail] 找不到运行目录：{name}")

def _metric_means(row: dict) -> tuple:
    metrics = row.get("metrics") or {}
    support = [
        m.get("assertion_support_rate")
        for m in metrics.values()
        if isinstance(m, dict) and m.get("assertion_support_rate") is not None
    ]
    qualified = [
        m.get("qualified_rate")
        for m in metrics.values()
        if isinstance(m, dict) and m.get("qualified_rate") is not None
    ]
    mean_support = sum(support) / len(support) if support else None
    mean_qualified = sum(qualified) / len(qualified) if qualified else None
    return mean_support, mean_qualified

def cmd_list(args: argparse.Namespace) -> int:
    rows = store.read_index()
    if not rows:
        print("[runs] 索引为空，先跑 python -m spacekg.reasoning runs index")
        return 0
    if args.purpose:
        rows = [r for r in rows if args.purpose in str(r.get("purpose", ""))]
    print(f"{'run_id':<34} {'arms':<24} {'support':>8} {'qualified':>9}  questions")
    for row in rows:
        support, qualified = _metric_means(row)
        arms = ",".join(row.get("arms") or []) or "-"
        questions = Path(str(row.get("questions") or "")).name
        print(
            f"{str(row.get('run_id'))[:34]:<34} {arms[:24]:<24} "
            f"{_fmt(support):>8} {_fmt(qualified):>9}  {questions}"
        )
    return 0

def cmd_show(args: argparse.Namespace) -> int:
    run_dir = resolve_run(args.run)
    meta = store.read_meta(run_dir)
    if not meta:
        raise SystemExit(f"[fail] {run_dir} 里没有 {store.META_NAME}")
    print(f"[run] {run_dir}")
    print(json.dumps(meta, ensure_ascii=False, indent=2)[:4000])
    summary = store.read_json(store.summary_file(run_dir), {})
    arms: List[str] = []
    if isinstance(summary, dict) and summary:
        print("\n[summary]")
        for arm, payload in summary.items():
            if not isinstance(payload, dict):
                continue
            arms.append(
                f"  {arm}: n={payload.get('questions')} "
                f"usable={payload.get('rows_usable')} "
                f"support={_fmt((payload.get('assertion_support_rate') or {}).get('mean'))} "
                f"qualified={_fmt((payload.get('qualified_rate') or {}).get('mean'))}"
            )
        print("\n".join(arms))
    return 0

def cmd_index(args: argparse.Namespace) -> int:
    count = store.rebuild_index()
    print(f"[runs] 重建索引：{count} 个运行 -> {store.index_path()}")
    return 0

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="统一运行目录（runs/）的查看与索引维护")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="列出索引里的运行")
    pl.add_argument("--purpose", default="", help="只看某类运行（qa_eval/pairwise/...）")
    pl.set_defaults(func=cmd_list)

    ps = sub.add_parser("show", help="打印单个运行的 meta 与指标摘要")
    ps.add_argument("run", help="run_id 或目录")
    ps.set_defaults(func=cmd_show)

    pi = sub.add_parser("index", help="从各 meta.json 重建 runs/index.jsonl")
    pi.set_defaults(func=cmd_index)
    return ap

def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())