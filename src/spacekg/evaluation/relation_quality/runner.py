"""Sampling, resumable judging and summary for relation-quality evaluation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .adapters import build_all_adapters
from .client import JudgeResult, RubricClient
from .context import DEFAULT_MAX_CHARS
from .rubric import AXES, AXIS_VALUES, PROMPT_SIGNATURE, build_prompt
from .units import (
    GRAPH_KGGEN,
    GRAPH_KARMA,
    GRAPH_LABELS,
    GRAPH_OURS,
    GRAPH_SINGLE_AGENT,
    GRAPHS,
    KIND_BINARY,
    KIND_HYPEREDGE,
    KINDS,
    EvalUnit,
    sample_sort_key,
)

#: 用户指定的默认抽样量：合计 1,200 条。
DEFAULT_PLAN: Dict[str, Dict[str, int]] = {
    GRAPH_OURS: {KIND_BINARY: 300, KIND_HYPEREDGE: 300},
    GRAPH_SINGLE_AGENT: {KIND_BINARY: 300, KIND_HYPEREDGE: 300},
    GRAPH_KARMA: {KIND_BINARY: 300, KIND_HYPEREDGE: 0},
    GRAPH_KGGEN: {KIND_BINARY: 300, KIND_HYPEREDGE: 0},
}

# ------------------------------------------------------------------ plan

def parse_plan(spec: str) -> Dict[str, Dict[str, int]]:
    """解析 ``--plan``：``ours:binary=200,hyperedge=200,karma:binary=100``。"""
    overrides: Dict[str, Dict[str, int]] = {}
    if not spec or not str(spec).strip():
        return overrides

    def set_one(graph: Optional[str], kind: str, value: str) -> None:
        kind = kind.strip().lower()
        if kind not in KINDS:
            raise ValueError(f"--plan 里有未知单元类型: {kind!r}（可选 binary/hyperedge）")
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            raise ValueError(f"--plan 的数量不是整数: {value!r}") from None
        if number < 0:
            raise ValueError(f"--plan 的数量不能为负: {number}")
        if graph is None:
            for name in GRAPHS:
                overrides.setdefault(name, {})[kind] = number
        else:
            if graph not in GRAPHS:
                raise ValueError(
                    f"--plan 里有未知图谱: {graph!r}（可选 {', '.join(GRAPHS)}）"
                )
            overrides.setdefault(graph, {})[kind] = number

    current: Optional[str] = None
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            graph, rest = token.split(":", 1)
            current = graph.strip().lower() or None
            token = rest
        if "=" not in token:
            raise ValueError(f"--plan 片段缺少 '=': {token!r}")
        kind, value = token.split("=", 1)
        set_one(current, kind, value)
    return overrides

def resolve_plan(
    graphs: Sequence[str], overrides: Optional[Dict[str, Dict[str, int]]] = None
) -> Dict[str, Dict[str, int]]:
    """默认计划 × ``--plan`` 覆盖，得到每个图的 ``{kind: n}``。"""
    plan: Dict[str, Dict[str, int]] = {}
    for graph in graphs:
        base = DEFAULT_PLAN.get(graph) or {KIND_BINARY: 0, KIND_HYPEREDGE: 0}
        row = {kind: int(base.get(kind, 0)) for kind in KINDS}
        row.setdefault(KIND_HYPEREDGE, 0)
        for kind, number in (overrides or {}).get(graph, {}).items():
            row[kind] = int(number)
        plan[graph] = row
    return plan

def plan_total(plan: Dict[str, Dict[str, int]]) -> int:
    return sum(sum(row.values()) for row in plan.values())

# ------------------------------------------------------------------ config

@dataclass
class RunConfig:
    out: Path
    summary_path: Optional[Path] = None
    label: str = ""
    graphs: Sequence[str] = GRAPHS
    plan: Dict[str, Dict[str, int]] = field(default_factory=lambda: resolve_plan(GRAPHS))
    graph_paths: Dict[str, str] = field(default_factory=dict)
    seed: int = 42
    stratify_paper: bool = False
    limit: int = 0
    max_chars: int = DEFAULT_MAX_CHARS
    reasoning_effort: str = ""  # 仅对推理模型有效（LM Studio 上 "none" 关闭 thinking）
    max_chunks: int = 8
    chunk_dir: Optional[Path] = None
    allow_missing_summary: bool = False
    concurrency: int = 8
    timeout: float = 600.0
    retries: int = 2
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    resume: bool = True
    progress_every: int = 20
    dry_run: bool = False
    preview_units: int = 2

@dataclass
class Batch:
    graph: str
    kind: str
    pool_size: int
    picked: List[EvalUnit] = field(default_factory=list)

    @property
    def requested(self) -> int:
        return len(self.picked)

# ------------------------------------------------------------------ fingerprint

#: 续跑语义的版本号；改动 key 组成时递增，使旧行自动失效。

class ResumeFingerprintMismatch(RuntimeError):
    """同一 ``--out`` 里已有来自不同 model/prompt_signature/seed/plan 的行。"""

def plan_fingerprint(plan: Dict[str, Dict[str, int]]) -> str:
    """抽样计划的稳定指纹（与 dict 插入顺序无关）。"""
    normalized = {
        str(graph): {
            str(kind): int(number) for kind, number in sorted((row or {}).items())
        }
        for graph, row in sorted((plan or {}).items())
    }
    payload = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

def run_fingerprint(
    config: "RunConfig", plan: Dict[str, Dict[str, int]], model: str
) -> str:
    """一次运行的续跑指纹：model / prompt_signature / seed / 抽样计划等。

    只有指纹完全一致的行才会被当作"已完成"；``base_url`` 与行内参数留在
    row/summary 里供核对，不进入指纹（同一 model 的多个端点视为同一判官）。
    """
    payload = {
        "model": str(model or ""),

        "prompt_signature": PROMPT_SIGNATURE,
        "seed": int(config.seed),
        "plan_fingerprint": plan_fingerprint(plan),
        "graphs": list(config.graphs),
        "stratify_paper": bool(config.stratify_paper),
        "max_chars": int(config.max_chars),
        "reasoning_effort": str(getattr(config, "reasoning_effort", "") or ""),
        "allow_missing_summary": bool(config.allow_missing_summary),
    }
    digest = hashlib.sha1(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest[:16]

def effective_endpoint(
    config: "RunConfig", client: Any = None
) -> Tuple[str, str]:
    """本次实际使用的 (base_url, model)；与行内记录保持一致。"""
    if client is not None:
        return (
            str(getattr(client, "base_url", "") or config.base_url),
            str(getattr(client, "model", "") or config.model),
        )
    from .client import resolve_endpoint

    base, model, _ = resolve_endpoint(config.base_url, config.model, config.api_key)
    return base, model

def _row_fingerprint(row: Dict[str, Any]) -> str:
    return str(row.get("fingerprint") or "")

def resume_key(unit_key: str, fingerprint: str) -> str:
    """行级续跑 key = 单元身份 × 运行指纹（model/prompt_signature/seed/plan）。

    行内 ``key`` 仍是图/k/unit_id 身份（用于去重与 summary 计数），
    ``resume_key`` 才是"这行能不能复用"的判据。
    """
    payload = f"{unit_key}|{fingerprint}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

# ------------------------------------------------------------------ sampling

def sample_units(
    pool: Sequence[EvalUnit],
    n: int,
    seed: int = 42,
    *,
    graph: str = "",
    kind: str = "",
    stratify_paper: bool = False,
) -> List[EvalUnit]:
    """确定性抽 ``n`` 条；``n<=0`` 返回空，``n>=len`` 全取。"""
    items = list(pool)
    if n <= 0 or not items:
        return []
    if n >= len(items):
        return sorted(items, key=lambda unit: unit.unit_id)

    def sort_key(unit: EvalUnit) -> str:
        return sample_sort_key(
            seed,
            graph or unit.graph,
            kind or unit.kind,
            unit.unit_id,
        )

    if not stratify_paper:
        ordered = sorted(items, key=sort_key)
        return ordered[:n]

    groups: Dict[str, List[EvalUnit]] = {}
    for unit in items:
        paper = (unit.papers or ["unknown"])[0]
        groups.setdefault(str(paper), []).append(unit)

    group_order = sorted(
        groups,
        key=lambda paper: sample_sort_key(seed, graph or "", "paper", paper),
    )
    for paper in group_order:
        groups[paper].sort(key=sort_key)

    picked: List[EvalUnit] = []
    queue = [paper for paper in group_order]
    while len(picked) < n and queue:
        remaining: List[str] = []
        for paper in queue:
            if groups[paper] and len(picked) < n:
                picked.append(groups[paper].pop(0))
            if groups[paper]:
                remaining.append(paper)
        queue = remaining
    return picked

def build_batches(
    adapters: Dict[str, Any],
    plan: Dict[str, Dict[str, int]],
    *,
    seed: int = 42,
    stratify_paper: bool = False,
) -> List[Batch]:
    """按 图 → 单元类型 逐一取样；某图无该类型（如 KARMA 无超边）就抽 0 条。"""
    batches: List[Batch] = []
    for graph, kinds in plan.items():
        adapter = adapters.get(graph)
        if adapter is None:
            continue
        for kind in KINDS:
            wanted = int(kinds.get(kind, 0) or 0)
            pool = adapter.units(kind)
            picked = sample_units(
                pool,
                wanted,
                seed,
                graph=graph,
                kind=kind,
                stratify_paper=stratify_paper,
            )
            batches.append(Batch(graph=graph, kind=kind, pool_size=len(pool), picked=picked))
    return batches

def selected_units(batches: Sequence[Batch]) -> List[EvalUnit]:
    return [unit for batch in batches for unit in batch.picked]

# ------------------------------------------------------------------ io

def _ensure_trailing_newline(path: Path) -> None:
    """崩溃后最后一行可能没有换行；直接 append 会把新记录粘在坏行上。"""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as handle:
        handle.seek(-1, 2)
        if handle.read(1) != b"\n":
            with path.open("ab") as append:
                append.write(b"\n")

def inspect_resume(
    path: Path, fingerprint: str
) -> Tuple[set, List[Dict[str, Any]]]:
    """读取续跑状态：返回 (指纹一致的已完成 resume_key, 指纹不一致的旧行)。

    指纹不一致的旧行**不**算完成，由调用方决定报错；这里不静默混用。
    """
    done: set = set()
    stale: List[Dict[str, Any]] = []
    for row in read_rows(path):
        if _row_fingerprint(row) != fingerprint:
            stale.append(row)
            continue
        unit = str(row.get("key") or "")
        if not unit:
            continue
        done.add(str(row.get("resume_key") or resume_key(unit, fingerprint)))
    return done, stale

def done_keys(path: Path, fingerprint: Optional[str] = None) -> set:
    """已完成条目的单元 ``key`` 集合；给了 ``fingerprint`` 时只认指纹一致的行。

    注意 ``run`` 实际用的是 :func:`inspect_resume` 返回的 ``resume_key``
    （单元 key × 指纹）；这里保留单元 key 语义方便核对。
    """
    keys: set = set()
    if not path.exists():
        return keys
    for row in read_rows(path):
        if fingerprint is not None and _row_fingerprint(row) != fingerprint:
            continue
        key = row.get("key")
        if key:
            keys.add(str(key))
    return keys

def read_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows

def dedupe_rows(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """按 key 去重、保留最后一次出现。"""
    unique: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    for row in rows:
        key = str(row.get("key") or "")
        if not key:
            key = "row-%d" % len(unique)
        unique.pop(key, None)
        unique[key] = row
    return list(unique.values()), len(rows) - len(unique)

def write_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)

# ------------------------------------------------------------------ summary

def file_sha256(path: Any) -> Optional[str]:
    """普通文件才取 sha256（resolved bundle 是目录，取不到就返回 None）。"""
    try:
        candidate = Path(path)
        if not candidate.is_file():
            return None
        return hashlib.sha256(candidate.read_bytes()).hexdigest()
    except OSError:
        return None

def graph_source_report(
    adapters: Optional[Dict[str, Any]], config: "RunConfig"
) -> Dict[str, Dict[str, Any]]:
    """summary 用：每个图的输入路径 + 能取则取的 sha256。"""
    report: Dict[str, Dict[str, Any]] = {}
    for graph in config.graphs:
        adapter = (adapters or {}).get(graph)
        path = getattr(adapter, "path", None) or config.graph_paths.get(graph)
        report[str(graph)] = {
            "path": str(path) if path else None,
            "sha256": file_sha256(path) if path else None,
        }
    return report

def _mean(values: Iterable[Any]) -> Optional[float]:
    numbers = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not numbers:
        return None
    return round(sum(numbers) / len(numbers), 3)

def summarize_group(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """一组输出行的聚合：各轴离散分布 / unparsed 率 / 耗时（不计算均值）。"""
    total = len(rows)
    parsed_rows = [row for row in rows if not row.get("unparsed")]
    parsed = len(parsed_rows)
    axes: Dict[str, Dict[str, int]] = {}
    for axis in AXES:
        counts = Counter(str(row.get(axis) or "missing") for row in parsed_rows)
        axes[axis] = {value: counts.get(value, 0) for value in AXIS_VALUES[axis]}
        axes[axis]["missing"] = counts.get("missing", 0)
    elapsed = round(
        sum(float(row.get("elapsed_ms") or 0.0) for row in rows) / 1000.0, 1
    )
    return {
        "n": total,
        "parsed": parsed,
        "unparsed": total - parsed,
        "unparsed_rate": round((total - parsed) / total, 4) if total else 0.0,
        # finish_reason=length：思考/输出被预算截断（判官上下文或 max_tokens 不够）。
        # 这不是"模型不会判"，而是运行预算问题；大于 0 就要调 AUD_MAX_LEN / 降 max_chars。
        "truncated": sum(
            1 for row in rows if str(row.get("finish_reason") or "") == "length"
        ),
        "axes": axes,
        "elapsed_seconds": elapsed,
    }

def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """整体 + by_graph（内含 by_kind）+ by_kind + by_graph_kind 的聚合。"""
    summary = summarize_group(rows)

    by_graph: Dict[str, Any] = {}
    by_kind: Dict[str, Any] = {}
    by_graph_kind: Dict[str, Any] = {}
    for graph in GRAPHS:
        graph_rows = [row for row in rows if row.get("graph") == graph]
        if not graph_rows:
            continue
        graph_summary = summarize_group(graph_rows)
        graph_summary["by_kind"] = {}
        for kind in KINDS:
            kind_rows = [row for row in graph_rows if row.get("kind") == kind]
            if not kind_rows:
                continue
            kind_summary = summarize_group(kind_rows)
            graph_summary["by_kind"][kind] = kind_summary
            by_graph_kind[f"{graph}/{kind}"] = kind_summary
        by_graph[graph] = graph_summary

    for kind in KINDS:
        kind_rows = [row for row in rows if row.get("kind") == kind]
        if kind_rows:
            by_kind[kind] = summarize_group(kind_rows)

    summary["by_graph"] = by_graph
    summary["by_kind"] = by_kind
    summary["by_graph_kind"] = by_graph_kind
    return summary

def summary_path_for(out: Path) -> Path:
    return out.with_suffix(".summary.json")

# ------------------------------------------------------------------ row

def _unit_row(
    unit: EvalUnit,
    judge: JudgeResult,
    *,
    label: str,
    model: str,
    base_url: str,
    seed: int,
    fingerprint: str,
    elapsed_ms: float,
    prompt_chars: int,
    truncated: bool,
    truncation_notes: Sequence[str],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "key": unit.key,
        "resume_key": resume_key(unit.key, fingerprint),
        "graph": unit.graph,
        "kind": unit.kind,
        "unit_id": unit.unit_id,
        "head": unit.head,
        "tail": unit.tail,
        "relation": unit.relation,
        "evidence_origin": unit.evidence_origin,
        "context_level": unit.context_level,
        "n_entities": len(unit.entities),
        "n_source_chunks": len(unit.source_chunks),
        "raw_ids": list(unit.raw_ids),
        "papers": list(unit.papers),
        "prompt_signature": judge.prompt_signature or PROMPT_SIGNATURE,
        "prompt_chars": prompt_chars,
        "truncated": bool(truncated),
        "truncation_notes": list(truncation_notes),
        "elapsed_ms": round(elapsed_ms, 1),
        "label": label,
        "model": model,
        "base_url": base_url,
        "seed": int(seed),
        "fingerprint": fingerprint,
        "created_at": time.strftime("%F %T"),
    }
    row.update(judge.to_row_fields())
    return row

# ------------------------------------------------------------------ dry run

def _print_plan(
    config: RunConfig,
    batches: Sequence[Batch],
    plan: Dict[str, Dict[str, int]],
) -> None:
    print("[plan] 抽样计划（默认每类 300；--plan 可改）")
    header = f"  {'graph':<14}{'kind':<10}{'pool':>8}{'sample':>8}"
    print(header)
    total_pool = 0
    total_sample = 0
    for batch in batches:
        total_pool += batch.pool_size
        total_sample += batch.requested
        print(
            f"  {batch.graph:<14}{batch.kind:<10}"
            f"{batch.pool_size:>8}{batch.requested:>8}"
        )
    print(f"  {'TOTAL':<24}{total_pool:>8}{total_sample:>8}")
    missing = [graph for graph in plan if graph not in {b.graph for b in batches}]
    if missing:
        print(f"[plan] 跳过的图: {', '.join(missing)}")
    print(
        f"[plan] 合计 {total_sample} 条；seed={config.seed} "
        f"stratify_paper={config.stratify_paper} max_chars={config.max_chars}"
    )

def preview(config: RunConfig, adapters: Optional[Dict[str, Any]] = None) -> int:
    """dry-run：不调 LLM，打印抽样计划 + 每图若干条完整 prompt。"""
    adapters = adapters or build_all_adapters(
        config.graph_paths,
        config.graphs,
        chunk_dir=config.chunk_dir,
        max_chunks=config.max_chunks,
        allow_missing_summary=True,  # dry-run 只做材料体检，不因缺 summary 中断
    )
    plan = resolve_plan(config.graphs)
    # 把 config.plan（已合并）覆盖到 plan 上
    for graph, kinds in (config.plan or {}).items():
        if graph in plan:
            plan[graph].update({kind: int(number) for kind, number in kinds.items()})
    batches = build_batches(
        adapters, plan, seed=config.seed, stratify_paper=config.stratify_paper
    )

    print("[dry-run] 不调 LLM、不发请求；只检查抽样与材料渲染。")
    for graph in config.graphs:
        adapter = adapters.get(graph)
        if adapter is None:
            continue
        for warning in adapter.warnings:
            print(f"[warn] {warning}")
    _print_plan(config, batches, plan)

    preview_n = max(1, int(config.preview_units)) if config.preview_units else 2
    shown = 0
    for graph in config.graphs:
        graph_batches = [batch for batch in batches if batch.graph == graph]
        # 多类型轮转取样，保证 binary 与 hyperedge 的 prompt 都能被检查到
        pools = [list(batch.picked) for batch in graph_batches if batch.picked]
        picked: List[EvalUnit] = []
        index = 0
        while len(picked) < preview_n and any(pools):
            for pool in pools:
                if index < len(pool) and len(picked) < preview_n:
                    picked.append(pool[index])
            index += 1
        if not picked:
            print(f"\n[dry-run] {graph}: 该图没有抽到单元")
            continue
        for unit in picked:
            bundle = build_prompt(
                unit, max_chars=config.max_chars
            )
            shown += 1
            print("\n" + "=" * 78)
            print(
                f"[dry-run] {graph} ({GRAPH_LABELS.get(graph, graph)}) / {unit.kind} / "
                f"{unit.unit_id} | context_level={unit.context_level} | "
                f"evidence_origin={unit.evidence_origin} | "
                f"prompt_signature={bundle.prompt_signature} | "
                f"prompt_chars={len(bundle.prompt)} | truncated={bundle.rendered.truncated}"
            )
            if bundle.rendered.notes:
                print("[dry-run] 截断说明: " + "; ".join(bundle.rendered.notes))
            print("-" * 78)
            print(bundle.prompt)
    print(
        f"\n[dry-run] 抽样 {sum(b.requested for b in batches)} 条；"
        f"展示了 {shown} 条完整 prompt（每图最多 {preview_n} 条）。"
    )
    return 0

# ------------------------------------------------------------------ run

async def _judge_one(
    unit: EvalUnit,
    client: Any,
    config: RunConfig,
    semaphore: asyncio.Semaphore,
    *,
    model: str,
    base_url: str,
    fingerprint: str,
) -> Dict[str, Any]:
    bundle = build_prompt(unit, max_chars=config.max_chars)
    signature = bundle.prompt_signature
    started = time.perf_counter()
    async with semaphore:
        try:
            judge = await client.judge(
                bundle.messages(), prompt_signature=signature
            )
        except Exception as exc:  # 客户端异常不丢条目，记 unparsed
            judge = JudgeResult(
                parsed=None,
                error=f"{type(exc).__name__}: {exc}"[:300],
                attempts=0,
                prompt_signature=signature,
            )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return _unit_row(
        unit,
        judge,
        label=config.label,
        model=model,
        base_url=base_url,
        seed=config.seed,
        fingerprint=fingerprint,
        elapsed_ms=elapsed_ms,
        prompt_chars=len(bundle.prompt),
        truncated=bundle.rendered.truncated,
        truncation_notes=bundle.rendered.notes,
    )

async def run(
    config: RunConfig,
    client: Any = None,
    adapters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """抽样 → 逐条判定 → 增量落盘 → 去重 → summary。"""
    started = time.perf_counter()
    adapters = adapters or build_all_adapters(
        config.graph_paths,
        config.graphs,
        chunk_dir=config.chunk_dir,
        max_chunks=config.max_chunks,
        allow_missing_summary=config.allow_missing_summary,
    )
    for graph in config.graphs:
        adapter = adapters.get(graph)
        if adapter is None:
            continue
        for warning in adapter.warnings:
            print(f"[warn] {warning}")

    plan = resolve_plan(config.graphs)
    for graph, kinds in (config.plan or {}).items():
        if graph in plan:
            plan[graph].update({kind: int(number) for kind, number in kinds.items()})
    batches = build_batches(
        adapters, plan, seed=config.seed, stratify_paper=config.stratify_paper
    )
    for batch in batches:
        note = ""
        if batch.pool_size == 0:
            note = "（该图没有这种单元）"
        elif batch.requested >= batch.pool_size:
            note = "（全量）"
        print(
            f"[sample] {batch.graph:<14}{batch.kind:<10}"
            f"池 {batch.pool_size:>7} → 抽 {batch.requested:>4}{note}"
        )
    picked = selected_units(batches)
    print(f"[sample] 计划 {len(picked)} 条（plan total {plan_total(plan)}）")

    # 续跑指纹：model / prompt_signature / seed / 抽样计划；不一致就不复用旧行。
    base_url, model = effective_endpoint(config, client)
    fingerprint = run_fingerprint(config, plan, model)

    out_path = Path(config.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen, stale = inspect_resume(out_path, fingerprint)
    if stale:
        sample = stale[0]
        raise ResumeFingerprintMismatch(
            f"输出文件 {out_path} 里有 {len(stale)} 条与本次运行指纹不一致的旧行，"
            f"已停止以避免混算。旧行: model={sample.get('model')!r} "
            f"seed={sample.get('seed')!r} "
            f"fingerprint={str(sample.get('fingerprint') or '旧版本无指纹')[:8]}；"
            f"本次: model={model!r} seed={config.seed} "
            f"prompt_signature={PROMPT_SIGNATURE} fingerprint={fingerprint}。"
            f"请换一个 --out（或先手动归档旧文件）；--no-resume 也不会覆盖旧行。"
        )
    if not config.resume:
        seen = set()
    todo = [unit for unit in picked if resume_key(unit.key, fingerprint) not in seen]
    if config.limit:
        todo = todo[: max(0, int(config.limit))]
    reused = sum(1 for unit in picked if resume_key(unit.key, fingerprint) in seen)
    print(
        f"[resume] 文件已有 {len(seen)} 条（本次计划复用 {reused} 条），"
        f"本次待判 {len(todo)} 条 → {out_path}"
    )
    if not todo:
        print("[ok] 全部已完成，无需重跑（summary 仍按本次指纹重写）")

    own_client = client is None
    if own_client and todo:
        client = RubricClient(
            base_url=config.base_url,
            model=config.model,
            api_key=config.api_key,
            timeout=config.timeout,
            retries=config.retries,
            reasoning_effort=config.reasoning_effort,
        )
    if client is not None:
        print(
            f"[run] base={getattr(client, 'base_url', base_url)} "
            f"model={getattr(client, 'model', model)} "
            f"concurrency={config.concurrency} "
            f"prompt_signature={PROMPT_SIGNATURE} "
            f"fingerprint={fingerprint}"
        )

    _ensure_trailing_newline(out_path)
    semaphore = asyncio.Semaphore(max(1, int(config.concurrency)))
    counter = {"n": 0}
    this_run_rows: List[Dict[str, Any]] = []
    try:
        if todo and client is not None:
            handle = out_path.open("a", encoding="utf-8")
            try:
                for coro in asyncio.as_completed(
                    [
                        _judge_one(
                            unit,
                            client,
                            config,
                            semaphore,
                            model=model,
                            base_url=base_url,
                            fingerprint=fingerprint,
                        )
                        for unit in todo
                    ]
                ):
                    row = await coro
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    this_run_rows.append(row)
                    counter["n"] += 1
                    if (
                        counter["n"] % max(1, config.progress_every) == 0
                        or counter["n"] == len(todo)
                    ):
                        elapsed = time.perf_counter() - started
                        rate = counter["n"] / elapsed if elapsed > 0 else 0.0
                        eta = (len(todo) - counter["n"]) / rate / 60 if rate > 0 else 0.0
                        good = sum(1 for r in this_run_rows if not r.get("unparsed"))
                        print(
                            f"[run] {counter['n']}/{len(todo)}  解析 {good}  "
                            f"{rate:.2f} 条/s  预计还需 {eta:.1f} min"
                        )
            finally:
                handle.close()
    finally:
        if own_client and client is not None and hasattr(client, "aclose"):
            try:
                await client.aclose()
            except Exception:
                pass

    all_rows = read_rows(out_path)
    unique_rows, duplicates = dedupe_rows(all_rows)
    if duplicates:
        write_rows(out_path, unique_rows)
        print(f"[dedupe] 输出里有 {duplicates} 条重复 key，已按 key 去重（保留最后一次）")

    # summary 只统计「本次抽样计划内 + 指纹一致」的行；n 不会超过 planned_total。
    current_keys = {unit.key for unit in picked}
    current_rows = [
        row
        for row in unique_rows
        if _row_fingerprint(row) == fingerprint
        and str(row.get("key") or "") in current_keys
    ]
    ignored_rows = len(unique_rows) - len(current_rows)
    if ignored_rows:
        print(
            f"[resume] 输出里有 {ignored_rows} 条不属于本次计划/指纹，未计入 summary"
        )

    summary = summarize_rows(current_rows)
    summary.update(
        {
            "label": config.label,
            "model": model,
            "base_url": base_url,
            "prompt_signature": PROMPT_SIGNATURE,

            "seed": int(config.seed),

            "fingerprint": fingerprint,
            "plan_fingerprint": plan_fingerprint(plan),
            "stratify_paper": config.stratify_paper,
            "max_chars": config.max_chars,
            "allow_missing_summary": bool(config.allow_missing_summary),
            "plan": plan,
            "planned_total": plan_total(plan),
            "requested_this_run": len(todo),
            "rows_written_this_run": len(this_run_rows),
            "rows_in_plan": len(current_rows),
            "total_rows": len(unique_rows),
            "ignored_rows": ignored_rows,
            "duplicate_rows": duplicates,
            "graph_paths": graph_source_report(adapters, config),
            "out": str(out_path),
            "elapsed_seconds": round(time.perf_counter() - started, 1),
            "generated_at": time.strftime("%F %T"),
        }
    )
    summary_path = Path(config.summary_path or summary_path_for(out_path))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("")
    print(f"[summary] {summary_path}")
    print(f"[summary] 总行数 {summary['n']}，unparsed {summary['unparsed']}"
          f"（{summary['unparsed_rate']:.1%}）")
    for graph in GRAPHS:
        group = summary["by_graph"].get(graph)
        if not group:
            continue
        parts = []
        for axis in AXES:
            dist = group["axes"].get(axis, {})
            shown = ",".join(f"{v}={c}" for v, c in dist.items() if c)
            parts.append(f"{axis}(" + (shown or "all=0") + ")")
        print(f"[summary] {graph:<14} n={group['n']:<5} " + " ".join(parts))
    return summary

__all__ = [
    "Batch",
    "DEFAULT_PLAN",
    "ResumeFingerprintMismatch",
    "RunConfig",
    "build_batches",
    "dedupe_rows",
    "done_keys",
    "effective_endpoint",
    "file_sha256",
    "graph_source_report",
    "inspect_resume",
    "parse_plan",
    "plan_fingerprint",
    "plan_total",
    "preview",
    "read_rows",
    "resolve_plan",
    "resume_key",
    "run",
    "run_fingerprint",
    "sample_units",
    "selected_units",
    "summarize_group",
    "summarize_rows",
    "summary_path_for",
    "write_rows",
]
