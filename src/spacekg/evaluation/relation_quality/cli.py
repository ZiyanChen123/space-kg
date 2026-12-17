"""Command-line interface for relation-quality evaluation."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from spacekg.paths import ROOT

from .adapters import DEFAULT_PATHS, MissingSummaryError
from .context import DEFAULT_MAX_CHARS
from .runner import (
    RunConfig,
    parse_plan,
    plan_total,
    preview,
    resolve_plan,
    run,
)
from .units import GRAPHS, GRAPH_LABELS

DEFAULT_OUT_DIR = ROOT / "runs" / "relation_quality"

def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--all",
        action="store_true",
        help="评测四套图（ours / karma / kggen / single_agent）",
    )
    parser.add_argument(
        "--graphs",
        default="",
        help="逗号分隔的子集，如 ours,single_agent（默认四套全评）",
    )
    parser.add_argument(
        "--graph",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="覆盖某图输入路径（可重复），如 --graph ours=data/graph/resolved/full_main.db",
    )
    parser.add_argument(
        "--plan",
        default="",
        help=(
            "抽样量覆盖，如 ours:binary=200,hyperedge=200,karma:binary=100；"
            "不写图的 kind=n 作用于所有图；未提到的组合沿用默认"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stratify-paper",
        action="store_true",
        help="按论文轮转分配名额，避免高产论文主导",
    )
    parser.add_argument(
        "--allow-missing-summary",
        action="store_true",
        help="合并实体缺 canonical.summary 时仍然评估（默认报错并列出数量）",
    )
    parser.add_argument(
        "--chunk-dir",
        default="",
        help="分块缓存目录（默认 data/processed/chunks；全量图用 data/processed/chunks_full）",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"每条 prompt 材料总字符预算（默认 {DEFAULT_MAX_CHARS}）",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=8,
        help="每条单元最多回溯几条来源文块（默认 8）",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="",
        help="推理模型用：'none' 关闭 thinking（LM Studio 支持）；空=不传",
    )
    parser.add_argument("--out", default="", help="输出 JSONL（默认 runs/relation_quality/<label>.jsonl）")
    parser.add_argument("--summary", default="", help="summary.json 路径（默认与输出同名）")
    parser.add_argument("--label", default="", help="本次运行的名字，写进行与汇总")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--base-url", default="", help="OpenAI 兼容端点（或 AUD_BASE_URL）")
    parser.add_argument("--model", default="", help="服务名（或 AUDIT_MODEL）")
    parser.add_argument("--api-key", default="", help="API key（或 AUD_API_KEY）")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spacekg.evaluation.relation_quality",
        description="四套图谱的关系质量系统评估（multidimensional rubric，32B judge）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dry = sub.add_parser("dry-run", help="不调 LLM，打印抽样计划与完整 prompt")
    _add_common(dry)
    dry.add_argument(
        "--limit",
        type=int,
        default=2,
        help="每图展示几条完整 prompt（默认 2）",
    )

    run_p = sub.add_parser("run", help="调用 32B 端点逐条判定并写 jsonl + summary")
    _add_common(run_p)
    run_p.add_argument("--limit", type=int, default=0, help="本次最多判定多少条（冒烟用 5）")
    run_p.add_argument("--dry-run", action="store_true", help="等价于 dry-run 子命令")
    run_p.add_argument("--preview-units", type=int, default=2, help="--dry-run 时每图展示几条 prompt")
    return parser

def _selected_graphs(args: argparse.Namespace) -> List[str]:
    overrides = _graph_overrides(args)
    selected: List[str] = []
    if args.all:
        selected = list(GRAPHS)
    elif str(args.graphs or "").strip():
        selected = [name.strip() for name in str(args.graphs).split(",") if name.strip()]
    elif overrides:
        selected = [graph for graph in GRAPHS if graph in overrides]
    else:
        selected = list(GRAPHS)
    unknown = [name for name in selected if name not in GRAPHS]
    if unknown:
        raise SystemExit(
            f"[fail] 未知图谱: {', '.join(unknown)}（可选 {', '.join(GRAPHS)}）"
        )
    return list(dict.fromkeys(selected))

def _graph_overrides(args: argparse.Namespace) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in getattr(args, "graph", []) or []:
        text = str(item or "").strip()
        if not text:
            continue
        if "=" not in text:
            raise SystemExit(f"[fail] --graph 需要 NAME=PATH，收到 {text!r}")
        name, path = text.split("=", 1)
        name = name.strip().lower()
        if name not in GRAPHS:
            raise SystemExit(
                f"[fail] --graph 未知图谱 {name!r}（可选 {', '.join(GRAPHS)}）"
            )
        out[name] = path.strip()
    return out

def _make_config(args: argparse.Namespace) -> RunConfig:
    graphs = _selected_graphs(args)
    overrides = parse_plan(getattr(args, "plan", ""))
    plan = resolve_plan(graphs, overrides)

    label = str(args.label or "").strip()
    if not label:
        tag = "dryrun" if args.command == "dry-run" or getattr(args, "dry_run", False) else "run"
        label = f"rq_{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
    out = Path(args.out) if args.out else DEFAULT_OUT_DIR / f"{label}.jsonl"
    summary = Path(args.summary) if args.summary else None
    chunk_dir = Path(args.chunk_dir) if args.chunk_dir else None

    return RunConfig(
        out=out,
        summary_path=summary,
        label=label,
        graphs=graphs,
        plan=plan,
        graph_paths=_graph_overrides(args),
        seed=args.seed,
        stratify_paper=bool(args.stratify_paper),
        limit=int(args.limit or 0),
        max_chars=int(args.max_chars),
        reasoning_effort=str(getattr(args, "reasoning_effort", "") or ""),
        max_chunks=int(args.max_chunks),
        chunk_dir=chunk_dir,
        allow_missing_summary=bool(args.allow_missing_summary),
        concurrency=max(1, int(args.concurrency)),
        timeout=float(args.timeout),
        retries=max(0, int(args.retries)),
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        resume=bool(args.resume),
        progress_every=max(1, int(args.progress_every)),
        dry_run=args.command == "dry-run" or bool(getattr(args, "dry_run", False)),
        preview_units=int(getattr(args, "limit", 2) if args.command == "dry-run" else getattr(args, "preview_units", 2) or 2),
    )

def _print_config(config: RunConfig) -> None:
    print("[config] graphs=" + ",".join(config.graphs))
    for graph in config.graphs:
        path = config.graph_paths.get(graph) or DEFAULT_PATHS[graph]
        print(
            f"[config] {graph:<14} {GRAPH_LABELS.get(graph, graph)}  "
            f"input={path}  plan={config.plan.get(graph)}"
        )
    print(
        f"[config] 合计计划 {plan_total(config.plan)} 条；out={config.out}"
    )

def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = _make_config(args)
    _print_config(config)

    try:
        if config.dry_run:
            return preview(config)
        return asyncio.run(run(config))
    except MissingSummaryError as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        print(
            "[hint] 合并实体只允许用 canonical.summary：先跑 bucket summary，"
            "或加 --allow-missing-summary（会警告并降级为 observed description）。",
            file=sys.stderr,
        )
        return 2
    except FileNotFoundError as exc:
        print(f"[fail] 输入文件不存在: {exc}", file=sys.stderr)
        return 2

__all__ = ["DEFAULT_OUT_DIR", "build_parser", "main"]