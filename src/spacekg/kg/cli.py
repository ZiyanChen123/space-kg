"""`python -m spacekg.kg`：建图 / resolve / 剪枝 / 增量更新 / 摘要 CLI。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from .storage import ROOT, ResolvedStore, resolve_path

def _build(args) -> int:
    from .build import BuildPipeline

    if args.annotator:
        os.environ.setdefault("PUBTATOR_OFFLINE", "1")
    pipe = BuildPipeline(
        annotator=args.annotator,
        summarizer=not args.no_summarizer,
        iterative=not args.direct,
        max_iterations=args.max_iter,
        paper_timeout=args.paper_timeout,
        reuse_extraction=not args.no_reuse_extraction,
    )
    summary = asyncio.run(
        pipe.run_batch(
            resolve_path(args.input),
            resolve_path(args.out),
            file_list=resolve_path(args.file_list) if args.file_list else None,
            limit=args.limit,
            pattern=args.pattern,
            force=args.force,
            dry_run=args.dry_run,
            papers_concurrency=args.papers_concurrency,
        )
    )
    if not args.dry_run:
        print(json.dumps({k: summary.get(k) for k in
                          ("total_files", "completed", "skipped", "failed", "elapsed_seconds")},
                         ensure_ascii=False))
    return 0 if summary.get("failed", 0) == 0 else 1

def _normalize_request_key(entity: Dict[str, Any]) -> tuple:
    from spacekg.agents.entity_identity import sense_hash

    name = str(entity.get("name") or "").strip()
    etype = str(entity.get("type") or "Other")
    desc = str(entity.get("description") or "")
    evid = str(entity.get("evidence_sentence") or "")
    return (name.lower(), etype, sense_hash(name, etype, f"{desc} {evid}"))

def prepare_requests(raw_dir: str | Path, out_dir: str | Path) -> Dict[str, Any]:
    """为每篇论文生成实体归一化请求；候选缓存由本地检索生成，resolve 读取。"""
    from .storage import RawStore, write_json

    raw = RawStore(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    papers: List[Dict[str, Any]] = []
    total_entities = 0

    for rec in raw.iter_records():
        stem = Path(rec.source_file).stem
        seen: Dict[tuple, Dict[str, Any]] = {}
        for e in rec.entities:
            name = str(e.get("name") or "").strip()
            etype = str(e.get("type") or "Other")
            if not name:
                continue
            key = _normalize_request_key(e)
            if key in seen:
                continue
            seen[key] = {
                "entity_id": e.get("id", ""),
                "name": name,
                "type": etype,
                "description": e.get("description", ""),
                "evidence_sentence": e.get("evidence_sentence", ""),
            }
        payload = {
            "paper": stem,
            "source_file": rec.source_file,
            "entities": list(seen.values()),
            "entity_count": len(seen),
            "status": "waiting_for_candidates",
            "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        write_json(out / f"{stem}.json", payload)
        total_entities += len(seen)
        papers.append(
            {
                "paper": stem,
                "request": f"{stem}.json",
                "entity_count": len(seen),
                "status": "waiting_for_candidates",
            }
        )
        print(f"[prepare-normalize] {stem}: {len(seen)} entities")

    manifest = {
        "raw_dir": str(raw_dir),
        "papers": papers,
        "paper_count": len(papers),
        "entity_count": total_entities,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(out / "manifest.json", manifest)
    print(f"[prepare-normalize] {len(papers)} papers, {total_entities} unique entities -> {out}")
    return manifest

def _prepare_normalize(args) -> int:
    manifest = prepare_requests(resolve_path(args.raw), resolve_path(args.out))
    print(
        f"[prepare-normalize] papers={manifest['paper_count']} "
        f"entities={manifest['entity_count']} -> {resolve_path(args.out)}"
    )
    return 0

def _resolve(args) -> int:
    from .resolve import resolve

    mode = args.normalize_mode
    if (
        mode == "auto"
        and not args.candidates
        and not args.normalize_cache
        and not args.no_entity_normalization
    ):
        print("[warn] 没有 --candidates/--normalize-cache：降级到 cache 模式，缺失项留 pending")
        mode = "cache"
    report = asyncio.run(
        resolve(
            resolve_path(args.raw),
            resolve_path(args.out),
            resolve_path(args.candidates) if args.candidates else None,
            normalize_cache_dir=resolve_path(args.normalize_cache) if args.normalize_cache else None,
            require_normalize_cache=args.require_normalize_cache,
            min_confidence=args.min_confidence,
            relation_dedup=not args.no_relation_dedup,
            no_entity_normalization=args.no_entity_normalization,
            dry_run=args.dry_run,
            decision_cache_path=resolve_path(args.decision_cache) if args.decision_cache else None,
            normalization_mode=mode,
            concurrency=args.concurrency or None,
            dedup_mode=args.dedup_mode,
            llm_concurrency=args.llm_concurrency,
            llm_max_group=args.llm_max_group,
            require_decision_cache=args.require_decision_cache,
            decision_cache_miss_max=args.decision_cache_miss_max,
        )
    )
    if not args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

def _normalize_only(args) -> int:
    from .resolve import run_normalization_step

    candidates = args.normalize_cache or args.candidates
    if not candidates:
        print("[fail] 需要 --normalize-cache 或 --candidates", file=sys.stderr)
        return 2
    report = asyncio.run(
        run_normalization_step(
            resolve_path(args.raw),
            resolve_path(candidates),
            concurrency=args.concurrency or None,
            relation_limit=args.relation_limit,
            decision_cache_path=resolve_path(args.decision_cache) if args.decision_cache else None,
            snapshot_dir=resolve_path(args.snapshot_out) if args.snapshot_out else None,
            shard=args.shard,
            shards=args.shards,
        )
    )
    return 0 if report else 1

def _run(cmd: list[str], dry: bool) -> int:
    print("$ " + " ".join(cmd))
    if dry:
        return 0
    return subprocess.run(cmd, cwd=ROOT).returncode

def _baselines(args) -> int:
    out_root = resolve_path(args.out)
    kg_dir = resolve_path(args.kg_dir)
    kg_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    common = [
        "-i",
        str(resolve_path(args.input)),
        "--file-list",
        str(resolve_path(args.file_list)),
    ]
    flags = []
    if args.limit:
        flags += ["--limit", str(args.limit)]
    if args.force:
        flags += ["--force"]

    methods = ["karma", "kggen", "single-agent"] if args.method == "all" else [args.method]
    rc = 0
    for method in methods:
        if method == "karma":
            cmd = [
                sys.executable,
                "-m",
                "spacekg.baselines.run",
                "karma",
                *common,
                "-o",
                str(out_root / "karma"),
                "--kg-global-path",
                str(kg_dir / "kg_global_KARMA.json"),
                *flags,
            ]
        elif method == "kggen":
            py = args.kggen_py or os.getenv("KGGEN_PY") or sys.executable
            if not Path(py).exists() and py != sys.executable:
                print(f"[fail] kg-gen 解释器不存在: {py}", file=sys.stderr)
                return 2
            cmd = [
                py,
                "-m",
                "spacekg.baselines.run",
                "kggen",
                *common,
                "-o",
                str(out_root / "kggen"),
                "--kg-global-path",
                str(kg_dir / "kg_global_KGGEN.json"),
                "--chunk-size",
                "3000",
                "--provider",
                "hosted_vllm",
                "--llm-timeout",
                "1800",
                "--max-tokens",
                "4096",
                *flags,
            ]
        else:
            cmd = [
                sys.executable,
                "-m",
                "spacekg.baselines.run",
                "single-agent",
                *common,
                "-o",
                str(out_root / "single_agent"),
                "--chunk-size",
                "3000",
                "--max-concurrent",
                str(args.max_concurrent),
                "--timeout",
                str(args.timeout),
                *flags,
            ]
        rc = _run(cmd, args.dry_run) or rc
    return rc

def _stats(args) -> int:
    with ResolvedStore(resolve_path(args.db)) as store:
        print(json.dumps({"counts": store.counts(), "meta": store.meta()}, ensure_ascii=False, indent=2))
    return 0

def _prune(args) -> int:
    from .prune import PruneConfig, prune_bundle

    config = PruneConfig(
        min_node_freq=args.min_node_freq,
        max_node_freq_std=args.max_node_freq_std,
        min_node_degree=args.min_node_degree,
        max_node_degree_std=args.max_node_degree_std,
        min_edge_weight_pct=args.min_edge_weight_pct,
        remove_ego_nodes=args.remove_ego_nodes,
        lcc_only=args.lcc_only,
        count_hyperedges=not args.binary_degree_only,
        filter_hyperedge_weight=args.filter_hyperedge_weight,
    )
    report = prune_bundle(
        resolve_path(args.bundle),
        resolve_path(args.out),
        config,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

def _update(args) -> int:
    from .incremental import UpdateConfig, update_bundle
    config = UpdateConfig(
        base=resolve_path(args.base),
        raw_dir=resolve_path(args.raw),
        out=resolve_path(args.out),
        candidates=resolve_path(args.candidates) if args.candidates else None,
        normalize_cache=resolve_path(args.normalize_cache) if args.normalize_cache else None,
        decision_cache=resolve_path(args.decision_cache) if args.decision_cache else None,
        normalize_mode=args.normalize_mode,
        min_confidence=args.min_confidence,
        dedup_mode=args.dedup_mode,
        require_normalize_cache=not args.allow_missing_cache,
        no_entity_normalization=args.no_entity_normalization,
        concurrency=args.concurrency or None,
        prune_deleted=args.prune_deleted,
        keep_delta=args.keep_delta,
        dry_run=args.dry_run,
    )
    report = asyncio.run(update_bundle(config))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m spacekg.kg", description="decoupled KG build/resolve framework")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="per-paper raw KG (no normalization/dedup)")
    b.add_argument("--input", "-i", default="data/raw/md")
    b.add_argument("--out", "-o", default="data/graph/raw/run")
    b.add_argument("--file-list", default="config/subset100.txt")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--pattern", default="*.md")
    b.add_argument("--force", action="store_true")
    b.add_argument(
        "--no-reuse-extraction",
        action="store_true",
        help="忽略抽取快照（raw 已是最新时仍会跳过；要全量重抽请配合 --force）",
    )
    b.add_argument("--annotator", action="store_true", help="enable PubTator pre-annotation (offline cache)")
    b.add_argument("--no-summarizer", action="store_true")
    b.add_argument("--direct", action="store_true", help="disable evaluation correction")
    b.add_argument("--max-iter", type=int, default=2)
    b.add_argument("--paper-timeout", type=float, default=7200.0)
    b.add_argument(
        "--papers-concurrency",
        type=int,
        default=1,
        help="同时处理几篇论文（每篇用独立的一套 agent；1 = 串行）",
    )
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(func=_build)

    r = sub.add_parser("resolve", help="entity normalization + merging + relation dedup")
    r.add_argument("--raw", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--candidates", default="", help="single candidate JSONL")
    r.add_argument("--normalize-cache", default="", help="per-paper candidate cache directory")
    r.add_argument("--require-normalize-cache", action="store_true")
    r.add_argument("--min-confidence", type=float, default=0.6)
    r.add_argument("--no-relation-dedup", action="store_true")
    r.add_argument("--no-entity-normalization", action="store_true")
    r.add_argument(
        "--decision-cache",
        default="",
        help="逐实体判定缓存 JSONL（默认 cache/normalization/decisions.jsonl，多个任务可共用）",
    )
    r.add_argument("--dry-run", action="store_true")
    r.add_argument(
        "--normalize-mode",
        choices=["auto", "cache", "live"],
        default="auto",
        help="auto=缓存优先+缺失走 LLM；cache=只用判定缓存；live=全部走 normalizer",
    )
    r.add_argument("--concurrency", type=int, default=0, help="0 = 用 pipeline.yaml 的值")
    r.add_argument(
        "--dedup-mode",
        choices=["bucket", "off"],
        default="off",
        help="off=只做精确规则（默认）；bucket=exact seed + blocking + LLM A/B/C/D",
    )
    r.add_argument("--llm-concurrency", type=int, default=8, help="bucket 模式 LLM 并发；off 不使用")
    r.add_argument("--llm-max-group", type=int, default=20, help="bucket 模式每轮送入 LLM 的候选数；off 不使用")
    r.add_argument(
        "--require-decision-cache",
        action="store_true",
        help=(
            "规范化判定缓存失效比例超过 --decision-cache-miss-max 时快速失败。"
            "缓存 key 含 model_tag（LLM_MODEL + GEN_MODEL_PATH + 端点主机名），"
            "解压位置或服务名变了会导致全量缓存失效；重建流程应打开这个开关。"
        ),
    )
    r.add_argument(
        "--decision-cache-miss-max",
        type=float,
        default=0.5,
        help=(
            "允许的判定缓存未命中比例上限（默认 0.5）。raw 重抽后部分实体的描述/证据会变，"
            "这类 miss 属正常增量，交给 auto 模式 live 补判；只有大面积失效（环境不一致）才失败。"
        ),
    )
    r.set_defaults(func=_resolve)

    pn = sub.add_parser("prepare-normalize", help="stop before normalization: one request per paper")
    pn.add_argument("--raw", required=True)
    pn.add_argument("--out", required=True)
    pn.set_defaults(func=_prepare_normalize)

    no = sub.add_parser(
        "normalize",
        help="run only entity normalization (writes cache/normalization/decisions.jsonl)",
    )
    no.add_argument("--raw", required=True)
    no.add_argument("--candidates", default="", help="single candidate JSONL")
    no.add_argument("--normalize-cache", default="", help="per-paper candidate cache directory")
    no.add_argument("--concurrency", type=int, default=0, help="0 = 用 pipeline.yaml 的值")
    no.add_argument("--relation-limit", type=int, default=8, help="每个实体最多取几条边当上下文")
    no.add_argument("--decision-cache", default="", help="判定缓存 JSONL 路径（默认 cache/normalization/decisions.jsonl）")
    no.add_argument(
        "--snapshot-out",
        default="",
        help="把每个实体的规范化结果落盘到该目录（normalized.jsonl + manifest.json）",
    )
    no.add_argument("--shard", type=int, default=0, help="分片序号（0 起）")
    no.add_argument("--shards", type=int, default=1, help="分片总数；>1 时按篇名取模")
    no.set_defaults(func=_normalize_only)

    bl = sub.add_parser("baselines", help="run KARMA / kg-gen / single-agent on the same subset")
    bl.add_argument("--method", choices=["karma", "kggen", "single-agent", "all"], default="all")
    bl.add_argument("--input", "-i", default="data/raw/md")
    bl.add_argument("--file-list", default="config/subset100.txt")
    bl.add_argument("--out", "-o", default="datasets/baselines")
    bl.add_argument("--kg-dir", default="data/graph/baselines")
    bl.add_argument("--limit", type=int, default=0)
    bl.add_argument("--force", action="store_true")
    bl.add_argument("--kggen-py", default="")
    bl.add_argument("--max-concurrent", type=int, default=8)
    bl.add_argument("--timeout", type=float, default=1200.0)
    bl.add_argument("--dry-run", action="store_true")
    bl.set_defaults(func=_baselines)

    s = sub.add_parser("stats", help="show resolved DB counts/meta")
    s.add_argument("--db", required=True)
    s.set_defaults(func=_stats)

    pr = sub.add_parser(
        "prune",
        help="prune a resolved graph by frequency/degree/edge weight/LCC (marks status=pruned)",
    )
    pr.add_argument("--bundle", required=True, help="resolved bundle dir or db")
    pr.add_argument("--out", required=True, help="output bundle dir or db")
    pr.add_argument("--min-node-freq", type=int, default=1)
    pr.add_argument("--max-node-freq-std", type=float, default=None)
    pr.add_argument("--min-node-degree", type=int, default=0)
    pr.add_argument("--max-node-degree-std", type=float, default=None)
    pr.add_argument("--min-edge-weight-pct", type=float, default=0.0)
    pr.add_argument("--remove-ego-nodes", action="store_true")
    pr.add_argument("--lcc-only", action="store_true")
    pr.add_argument(
        "--binary-degree-only",
        action="store_true",
        help="度数只统计二元关系，不计超边成员",
    )
    pr.add_argument(
        "--filter-hyperedge-weight",
        action="store_true",
        help="对超边也应用边权分位过滤",
    )
    pr.add_argument("--dry-run", action="store_true")
    pr.set_defaults(func=_prune)

    up = sub.add_parser(
        "update",
        help="incrementally merge new papers into an existing resolved bundle",
    )
    up.add_argument("--base", required=True, help="base resolved bundle dir or db")
    up.add_argument("--raw", required=True, help="raw directory containing base + delta papers")
    up.add_argument("--out", required=True, help="output bundle dir or db")
    up.add_argument("--candidates", default="", help="single candidate JSONL")
    up.add_argument("--normalize-cache", default="", help="per-paper candidate cache directory")
    up.add_argument("--decision-cache", default="", help="entity decision cache JSONL")
    up.add_argument(
        "--normalize-mode",
        choices=["auto", "cache", "live"],
        default="auto",
        help="auto=缓存优先+缺失走 LLM；cache=只用判定缓存；live=全部走 normalizer",
    )
    up.add_argument("--min-confidence", type=float, default=0.6)
    up.add_argument("--dedup-mode", choices=["off"], default="off", help="当前只支持 off")
    up.add_argument(
        "--allow-missing-cache",
        action="store_true",
        help="允许 delta 论文缺候选缓存（默认缺缓存直接失败）",
    )
    up.add_argument("--no-entity-normalization", action="store_true")
    up.add_argument("--concurrency", type=int, default=0)
    up.add_argument(
        "--prune-deleted",
        action="store_true",
        help="把来源论文已不在 raw 目录中的旧单元标 archived",
    )
    up.add_argument("--keep-delta", action="store_true", help="保留临时 delta bundle 供排查")
    up.add_argument("--dry-run", action="store_true")
    up.set_defaults(func=_update)

    return ap

def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
