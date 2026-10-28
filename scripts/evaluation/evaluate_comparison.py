#!/usr/bin/env python
"""多方法对比评测（论文表 6）。

表 6 的指标行：断言支持率（轨迹审计逐条判定，各方法同口径）、断言支持率 95% CI、
达标率（断言支持率不低于阈值且结论可由断言推出的问题占比）、依据来源（内部图谱 /
外部检索 / 无依据）、贝叶斯惊奇度、锚点覆盖率。其中「依据来源」与「锚点覆盖率」只对
知识图谱方法（binary / hyper）有意义，其余方法填 N/A。

方法：none（闭卷）/ web（联网）/ rag（稠密向量检索）/ lightrag（LightRAG 强基线，
图谱+向量）/ binary（纯二元关系）/ hyper（完整超图）。

lightrag 走 ``agent.lightrag_adapter``：索引由 ``scripts/data_prep/build_lightrag_index.py``
预先建好（本脚本只查询），LightRAG 本身不进本项目的依赖。

用法: python scripts/evaluation/evaluate_comparison.py --queries queries.txt --kg data/final/kg_global_Q8.db
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from agent.logging_utils import print_header, print_info, setup_logging  # noqa: E402
from agent.llm_factory import add_llm_cli_args, endpoint_from_args  # noqa: E402
from agent.analysis import kg_stats  # noqa: E402
from agent.lightrag_adapter import DEFAULT_WORKING_DIR  # noqa: E402
from agent.hypergraphrag_adapter import (  # noqa: E402
    DEFAULT_WORKING_DIR as DEFAULT_HYPERGRAPHRAG_WORKING_DIR,
)
from agent.reasoning.trajectory_audit import material_is_external_only  # noqa: E402

METHOD_LABELS = {
    "none": "无检索（闭卷）",
    "web": "联网检索",
    "rag": "向量检索",
    "lightrag": "LightRAG 图检索",
    "hypergraphrag": "HyperGraphRAG 超图检索",
    "binary": "纯二元关系",
    "hyper": "完整超图",
}
#: 表格与统计的列顺序，与论文表 6 的表头逐列对应：
#: 无检索 / 本地向量检索 / LightRAG / HyperGraphRAG / 纯二元关系 / 完整超图 / 联网检索。
#: 改这里就会改表 6 的列序，改动前先核对论文表头。
METHOD_ORDER = ("none", "rag", "lightrag", "hypergraphrag", "binary", "hyper", "web")
KG_METHODS = {"binary", "hyper"}

#: 每条检索式记录必须齐备的键。``structural_stats`` / ``build_statistics`` 只读
#: ``audit``，其余键供人工核对与论文补充材料使用；新增采集方法必须逐个具备，
#: 否则表 6 的逐问题配对会静默缺位。
RAG_RECORD_KEYS = (
    "query",
    "answer",
    "entities",
    "assertions",
    "n_contexts",
    "top_score",
    "error",
    "audit",
    "material",
)


def load_queries(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_kg(path: Path) -> Dict[str, Any]:
    """读 KG 并裁剪成三类条目数组。

    读取本身复用 ``agent.analysis.kg_stats.load_kg``（唯一实现）；裁剪是本脚本特有的
    （后面的 collect_kg 会把它写成临时 KG），不是统计口径。
    """
    data = kg_stats.load_kg(path)
    return {key: data.get(key, []) for key in kg_stats.ITEM_TYPES.values()}


# ---------------------------------------------------------------------
# 并发采集与增量落盘
# ---------------------------------------------------------------------


def partial_path(output_path: Path) -> Path:
    """增量检查点路径：与最终产物同目录，崩溃后据此续跑。"""
    return output_path.with_name(output_path.stem + "_partial.json")


def load_partial(path: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """读检查点，返回 ``{方法: {题号: 记录}}``；文件缺失或损坏都当作没有。"""
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            blob = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for method, entry in (blob.get("methods") or {}).items():
        records = (entry or {}).get("records") or {}
        out[method] = {int(k): v for k, v in records.items()}
    return out


def save_partial(path: Path, collected: Dict[str, Dict[int, Dict[str, Any]]], n_total: int) -> None:
    """原子写检查点：先写临时文件再改名，崩溃时不会留下半截 JSON。

    逐题调用会反复重写整个文件（含已完成的其它方法），但每题本身要跑几十分钟，
    这点写盘开销可以忽略；换来的是任何时刻崩溃都只丢正在跑的那几题。
    """
    blob = {
        "n_total": n_total,
        "methods": {
            m: {"n": len(recs), "records": {str(k): v for k, v in sorted(recs.items())}}
            for m, recs in collected.items()
        },
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False)
    os.replace(tmp, path)


async def concurrent_map(
    queries: List[str], worker, concurrency: int, label: str, on_done=None
) -> List[Dict[str, Any]]:
    """并发跑 ``worker(index, query)``，结果按输入下标落位。

    ``worker`` 必须是可重入的：每个并发槽会同时调用它。并发数 ≤1 时退化成串行。
    ``on_done`` 在每题完成后调用（持锁串行执行），用于写检查点。
    """
    total = len(queries)
    results: List[Any] = [None] * total
    if concurrency <= 1:
        for i, q in enumerate(queries):
            print(f"  [{label} {i + 1}/{total}] {q}")
            results[i] = await worker(i, q)
            if on_done:
                on_done(results)
        return results

    sem = asyncio.Semaphore(concurrency)
    done = 0
    lock = asyncio.Lock()

    async def one(i: int, q: str) -> None:
        nonlocal done
        async with sem:
            try:
                record = await worker(i, q)
            except Exception as e:  # noqa: BLE001 - 单题失败不该中断整轮评测
                # 兜底成一条空记录：键集与 RAG_RECORD_KEYS 一致，下游统计不会
                # 因缺键崩溃；同时避免"某题必然抛错"把 --resume 拖进死循环。
                print(f"  [WARN] {label} 第 {i + 1} 题失败：{type(e).__name__}: {e}")
                record = _failed_record(q, e)
        results[i] = record
        async with lock:
            done += 1
            print(f"  [{label} {done}/{total} 并发{concurrency}] {q}")
            if on_done:
                on_done(results)

    await asyncio.gather(*(one(i, q) for i, q in enumerate(queries)))
    return results


def _failed_record(query: str, err: Exception) -> Dict[str, Any]:
    """单题失败时的占位记录，键集与 ``RAG_RECORD_KEYS`` 对齐。"""
    return {
        "query": query,
        "answer": "",
        "entities": [],
        "assertions": [],
        "n_contexts": 0,
        "top_score": 0.0,
        "error": f"{type(err).__name__}: {err}",
        "audit": {
            "n_total": 0,
            "n_supported": 0,
            "support_rate": None,
            "source_counts": {},
            "items": [],
        },
        "material": "",
        "_failed": True,
    }


async def collect_web(queries: List[str], args, on_done=None) -> List[Dict[str, Any]]:
    from agent.baselines import WebSearchAgent
    from agent.llm_factory import LLMFactory
    from agent.reasoning.trajectory_audit import TrajectoryAuditor, format_material
    from agent.validation.assertion import normalize_sequence

    factory = LLMFactory(endpoint=getattr(args, "endpoint", None))
    auditor = TrajectoryAuditor(factory)

    async def one(_i: int, q: str) -> Dict[str, Any]:
        # 智能体内部惰性构建 ReAct 图（self._graph），所以每题单独建一个实例，
        # 避免并发共享同一实例时的初始化竞态。
        agent = WebSearchAgent(llm_factory=factory, max_iterations=args.web_iterations)
        r = await agent.answer(q)
        assertions = normalize_sequence(r.assertions)
        # 只给工具轨迹：把 r.answer 也塞进来会变成循环论证 —— 断言本来就出现在
        # 智能体自己的答案里，审计据此判「有依据」不成立。
        material = format_material(tool_steps=getattr(r, "steps", None))
        audit = await auditor.audit(q, [a.to_text() for a in assertions], material)
        return {
            "query": q,
            "answer": r.answer,
            "entities": r.entities,
            "assertions": r.assertions,
            "n_tool_calls": r.n_tool_calls,
            "elapsed_seconds": r.elapsed_seconds,
            "error": r.error,
            "audit": audit,
            "material": material,
        }

    return await concurrent_map(queries, one, args.concurrency, "联网检索", on_done)


async def collect_rag(queries: List[str], args, on_done=None) -> List[Dict[str, Any]]:
    from reasoning_cli import SimpleRAG
    from agent.llm_factory import LLMFactory
    from agent.reasoning.trajectory_audit import TrajectoryAuditor, format_material
    from agent.validation.assertion import normalize_sequence

    factory = LLMFactory(endpoint=getattr(args, "endpoint", None))
    rag = SimpleRAG(factory, top_k=args.top_k, source=args.rag_source)
    rag._build_index()
    auditor = TrajectoryAuditor(factory)

    async def one(_i: int, q: str) -> Dict[str, Any]:
        # SimpleRAG 建完索引后 answer() 只读 self，实例可安全共享。
        res = await rag.answer(q)
        contexts = res.get("contexts") or []
        passages = "\n\n".join(
            f"[{c.get('source_file', '')}] {str(c.get('text') or '')[:1200]}" for c in contexts[:8]
        )
        assertions = normalize_sequence(res.get("assertions") or [])
        material = format_material(passages=passages)
        audit = await auditor.audit(q, [a.to_text() for a in assertions], material)
        return {
            "query": q,
            "answer": res.get("answer", ""),
            "entities": [],
            "assertions": res.get("assertions") or [],
            "n_contexts": len(contexts),
            "top_score": max((c.get("score", 0.0) for c in contexts), default=0.0),
            "error": res.get("error"),
            "audit": audit,
            "material": material,
        }

    return await concurrent_map(queries, one, args.concurrency, "向量检索", on_done)


# ---------------------------------------------------------------------
# LightRAG 强基线（外部框架；索引预先建好，这里只查询）
# ---------------------------------------------------------------------


def make_lightrag_record(
    query: str,
    gen: Dict[str, Any],
    retrieval: Dict[str, Any],
    audit: Dict[str, Any],
    material: str,
    elapsed_seconds: float = 0.0,
) -> Dict[str, Any]:
    """拼一条与 ``collect_rag`` 同构的记录（纯函数，便于静态验证）。

    ``gen`` 与 ``_generate`` 的返回同构（``{answer, entities, assertions, error}``）；
    ``retrieval`` 带 ``{mode, n_contexts, top_score, retrieved, source_counts, stats}``。
    """
    audit = dict(audit or {})
    # 依据来源换成检索分块的通路分类：LightRAG 的每个分块都能说清走的是图谱通路
    # 还是向量通路（见 agent/lightrag_adapter 的模块文档），比审计器的逐条判定更
    # 贴近「检索通路」这一事实。审计器自己的逐条判定原样留在
    # trajectory_source_counts 里备查，口径没有被丢掉。
    audit["trajectory_source_counts"] = dict(audit.get("source_counts") or {})
    audit["source_counts"] = dict(retrieval.get("source_counts") or {})
    audit["source_counts_unit"] = "retrieved_chunk"
    return {
        "query": query,
        "answer": gen.get("answer", ""),
        "entities": list(gen.get("entities") or []),
        "assertions": list(gen.get("assertions") or []),
        "n_contexts": int(retrieval.get("n_contexts") or 0),
        # LightRAG 不返回分块相似度，留 0 让这个键与 collect_rag 同形。
        "top_score": float(retrieval.get("top_score") or 0.0),
        "error": gen.get("error"),
        "audit": audit,
        "material": material,
        # 以下键与 _collect_offline 的 retrieval/retrieved 同形，是 lightrag 特有。
        "retrieval": "lightrag",
        "lightrag_mode": retrieval.get("mode"),
        "retrieved": list(retrieval.get("retrieved") or []),
        "lightrag": dict(retrieval.get("stats") or {}),
        "elapsed_seconds": round(float(elapsed_seconds), 3),
    }


async def collect_lightrag(queries: List[str], args, on_done=None) -> List[Dict[str, Any]]:
    """LightRAG（图谱 + 向量，默认 ``mix``）作为强基线。

    一次 ``aquery_llm`` 同时拿到答案与结构化检索结果：它内部就是
    「kg_query 检索 → 生成」，与分开调 ``aquery_data`` + ``aquery`` 相比只跑一遍检索。
    ``aquery_data``（只取检索结果）留作需要单独取通路时使用。
    """
    from agent.lightrag_adapter import (
        LightRAGConfig,
        build_user_prompt,
        classify_chunks,
        configure_env,
        create_lightrag,
        import_lightrag,
        index_status,
        raw_data_summary,
        source_counts_from_chunks,
        to_entity_text,
        to_graph_matches,
        to_passages,
    )
    from agent.llm_factory import LLMFactory
    from agent.reasoning.json_utils import extract_json_object
    from agent.reasoning.trajectory_audit import TrajectoryAuditor, format_material
    from agent.validation.assertion import normalize_sequence, parse_assertions

    # 相对路径锚在项目根（与 build_lightrag_index.py / make_subset.py 一致），
    # 否则从别的目录起脚本的时候会读到另一个同名目录。
    work_path = Path(str(getattr(args, "lightrag_working_dir", DEFAULT_WORKING_DIR)))
    working_dir = str(work_path if work_path.is_absolute() else ROOT_DIR / work_path)
    status = index_status(working_dir)
    if not status["ok"]:
        raise RuntimeError(
            f"LightRAG 索引不可用：{working_dir}（{status['reason']}）。"
            "先跑 scripts/data_prep/build_lightrag_index.py 建索引，或用 --lightrag-working-dir 指向它。"
        )
    if not status["found"]:
        print_info(f"  [WARN] {working_dir}: {status['reason']}")

    cfg = LightRAGConfig.from_env(
        working_dir=working_dir,
        endpoint=getattr(args, "endpoint", None),
    )
    cfg.user_prompt = build_user_prompt(_ANSWER_REQUIREMENTS)
    print_info(f"  LightRAG 接入点: {cfg.resolved()}")

    # 环境变量必须在 import 之前落定（LightRAG 的 dataclass 默认值是导入时求值的）。
    configure_env(cfg)
    runtime = import_lightrag()
    rag = create_lightrag(cfg, runtime=runtime)
    await rag.initialize_storages()

    factory = LLMFactory(endpoint=getattr(args, "endpoint", None))
    auditor = TrajectoryAuditor(factory)
    label = METHOD_LABELS["lightrag"]
    empty_counts = source_counts_from_chunks([])

    async def one(_i: int, q: str) -> Dict[str, Any]:
        started = time.monotonic()
        try:
            # 检索预算用 LightRAG 自己的默认值（TOP_K / CHUNK_TOP_K），不套用
            # 其它方法的 --top-k：把对手削到和自己同预算不是公平，是自证。
            param = runtime.QueryParam(
                mode=str(getattr(args, "lightrag_mode", "mix")),
                stream=False,
                user_prompt=cfg.user_prompt,
                enable_rerank=False,
            )
            result = await rag.aquery_llm(q, param=param)
            answer = str((result.get("llm_response") or {}).get("content") or "")
            payload = extract_json_object(answer) or {}
            chunks = classify_chunks(result)
            gen = {
                "answer": answer,
                "entities": payload.get("entities") or [],
                "assertions": [a.to_dict() for a in parse_assertions(payload)],
                "error": (
                    None
                    if result.get("status") == "success"
                    else str(result.get("message") or "LightRAG 查询失败")
                ),
            }
            retrieval = {
                "mode": param.mode,
                "n_contexts": len(chunks),
                "top_score": 0.0,
                "retrieved": [
                    {
                        "source_file": c["file_path"],
                        "chunk_id": c["chunk_id"],
                        "source_type": c["source_type"],
                        "source": c["source"],
                    }
                    for c in chunks
                ],
                "source_counts": source_counts_from_chunks(chunks),
                "stats": raw_data_summary(result),
            }
            material = format_material(
                graph_matches=to_graph_matches(result),
                retrieved_text=to_entity_text(result),
                passages=to_passages(result),
            )
        except Exception as e:  # noqa: BLE001 - 单题失败不该中断整轮评测
            gen = {
                "answer": f"LightRAG 调用失败: {e}",
                "entities": [],
                "assertions": [],
                "error": str(e),
            }
            retrieval = {
                "mode": str(getattr(args, "lightrag_mode", "mix")),
                "n_contexts": 0,
                "top_score": 0.0,
                "retrieved": [],
                "source_counts": dict(empty_counts),
                "stats": {},
            }
            material = ""

        assertions = normalize_sequence(gen["assertions"])
        audit = await auditor.audit(q, [a.to_text() for a in assertions], material)
        return make_lightrag_record(
            q,
            gen,
            retrieval,
            audit,
            material,
            elapsed_seconds=time.monotonic() - started,
        )

    try:
        # LightRAG 的查询接口本身是 async 原生的，共享实例并发查询即可。
        return await concurrent_map(queries, one, args.concurrency, label, on_done)
    finally:
        # 少了 finalize，KV/向量库不落盘（JsonKVStorage 只在这里 flush）。
        await rag.finalize_storages()


# ---------------------------------------------------------------------
# HyperGraphRAG 强基线（NeurIPS 2025；索引预先建好，这里只查询）
# ---------------------------------------------------------------------


def make_hypergraphrag_record(
    query: str,
    gen: Dict[str, Any],
    retrieval: Dict[str, Any],
    audit: Dict[str, Any],
    material: str,
    elapsed_seconds: float = 0.0,
) -> Dict[str, Any]:
    """与 ``make_lightrag_record`` 同构，只把 retrieval 家族名换成 hypergraphrag。"""
    rec = make_lightrag_record(query, gen, retrieval, audit, material, elapsed_seconds)
    rec["retrieval"] = "hypergraphrag"
    rec.pop("lightrag_mode", None)
    rec.pop("lightrag", None)
    rec["hypergraphrag_mode"] = retrieval.get("mode")
    rec["hypergraphrag"] = dict(retrieval.get("stats") or {})
    return rec


async def collect_hypergraphrag(
    queries: List[str], args, on_done=None
) -> List[Dict[str, Any]]:
    """HyperGraphRAG 作为超图检索基线。

    与 LightRAG 臂的唯一差别是**检索器**：``only_need_context=True`` 只取上下文
    （实体 / 关系与超边 / 原文分块三节），生成与审计走本项目统一口径
    （``_generate`` + ``TrajectoryAuditor``），因此方法之间的差异只来自检索结构。
    """
    from agent.hypergraphrag_adapter import (
        HyperGraphRAGConfig,
        create_hypergraphrag,
        import_hypergraphrag,
        index_status,
        parse_context,
        source_counts_from_sections,
        to_material,
    )
    from agent.llm_factory import LLMFactory
    from agent.reasoning.trajectory_audit import TrajectoryAuditor
    from agent.validation.assertion import normalize_sequence

    work_path = Path(
        str(getattr(args, "hypergraphrag_working_dir", DEFAULT_HYPERGRAPHRAG_WORKING_DIR))
    )
    working_dir = str(work_path if work_path.is_absolute() else ROOT_DIR / work_path)
    status = index_status(working_dir)
    if not status["ok"]:
        raise RuntimeError(
            f"HyperGraphRAG 索引不可用：{working_dir}（{status['reason']}）。"
            "先跑 scripts/data_prep/build_hypergraphrag_index.py 建索引，"
            "或用 --hypergraphrag-working-dir 指向它。"
        )

    cfg = HyperGraphRAGConfig.from_env(
        working_dir=working_dir,
        endpoint=getattr(args, "endpoint", None),
        mode=str(getattr(args, "hypergraphrag_mode", "hybrid")),
        top_k=int(getattr(args, "hypergraphrag_top_k", 60)),
    )
    cfg.llm_max_async = int(getattr(args, "concurrency", 3))
    print_info(f"  HyperGraphRAG 接入点: {cfg.resolved()}")

    rag = create_hypergraphrag(cfg)
    _, QueryParam = import_hypergraphrag()

    factory = LLMFactory(endpoint=getattr(args, "endpoint", None))
    auditor = TrajectoryAuditor(factory)
    label = METHOD_LABELS["hypergraphrag"]

    async def one(_i: int, q: str) -> Dict[str, Any]:
        started = time.monotonic()
        try:
            param = QueryParam(
                mode=cfg.mode,
                only_need_context=True,
                top_k=cfg.top_k,
                stream=False,
            )
            context = await rag.aquery(q, param=param)
            sections = parse_context(context)
            material = to_material(sections)
            gen = await _generate(factory, q, material)
            retrieval = {
                "mode": cfg.mode,
                "n_contexts": len(
                    [ln for ln in (sections.get("Sources") or "").splitlines() if ln.strip()]
                ),
                "top_score": 0.0,
                "retrieved": [
                    {"section": name, "rows": len([ln for ln in body.splitlines() if ln.strip()])}
                    for name, body in sections.items()
                ],
                "source_counts": source_counts_from_sections(sections),
                "stats": {
                    "entities": len([ln for ln in sections.get("Entities", "").splitlines() if ln.strip()]),
                    "relations": len(
                        [ln for ln in sections.get("Relationships", "").splitlines() if ln.strip()]
                    ),
                    "sources": len([ln for ln in sections.get("Sources", "").splitlines() if ln.strip()]),
                },
            }
        except Exception as e:  # noqa: BLE001 - 单题失败不该中断整轮评测
            gen = {
                "answer": f"HyperGraphRAG 调用失败: {e}",
                "entities": [],
                "assertions": [],
                "error": str(e),
            }
            retrieval = {
                "mode": cfg.mode,
                "n_contexts": 0,
                "top_score": 0.0,
                "retrieved": [],
                "source_counts": {"internal": 0, "external": 0, "unsupported": 0},
                "stats": {},
            }
            material = ""

        assertions = normalize_sequence(gen["assertions"])
        audit = await auditor.audit(q, [a.to_text() for a in assertions], material)
        return make_hypergraphrag_record(
            q,
            gen,
            retrieval,
            audit,
            material,
            elapsed_seconds=time.monotonic() - started,
        )

    return await concurrent_map(queries, one, args.concurrency, label, on_done)


# ---------------------------------------------------------------------
# 离线基线：提示词、生成、语料加载
# ---------------------------------------------------------------------

#: 与 collect_rag 的提示词逐字一致的输出契约（断言格式由下游 parse_assertions 解析）。
_ANSWER_REQUIREMENTS = """Answer requirements:
1. Answer in Chinese, concisely and accurately.
2. List the key entities.
3. Output structured assertions, in the same format the knowledge graph methods use:
   - binary: {"kind": "binary", "head": "head entity", "relation": "relation", "tail": "tail entity"}
   - hyperedge: {"kind": "hyperedge", "entities": ["entity 1", "entity 2", "entity 3"], "description": "higher-order relation"}
    A hyperedge covers three or more entities taking part in one process and is always one
    assertion, never a set of entity pairs.
4. End with one JSON line, not inside a code block:
   {"answer": "...", "entities": ["..."], "assertions": [{"kind": "binary", "head": "A", "relation": "inhibits", "tail": "B"}]}
"""


def build_prompt(query: str, context_text: str) -> str:
    """检索式提示词；``context_text`` 为空即闭卷（none）。"""
    if context_text:
        head = (
            "Answer the question from the literature passages below.\n"
            "Say so when the passages hold nothing relevant.\n\n"
            f"Passages:\n{context_text}\n\n"
        )
    else:
        head = (
            "Answer the question from your own knowledge; no passage is retrieved "
            "for you.\nSay so when you do not know.\n\n"
        )
    return f"{head}Question:\n{query}\n\n{_ANSWER_REQUIREMENTS}"


async def _generate(factory, query: str, context_text: str) -> Dict[str, Any]:
    """一次生成调用，返回 ``{answer, entities, assertions, error}``（与 rag 同构）。"""
    from agent.reasoning.json_utils import extract_json_object
    from agent.validation.assertion import parse_assertions

    try:
        llm = factory.create(temperature=0.0)
        response = await llm.ainvoke(build_prompt(query, context_text))
        answer = response.content
        payload = extract_json_object(answer) or {}
        return {
            "answer": answer,
            "entities": payload.get("entities") or [],
            "assertions": [a.to_dict() for a in parse_assertions(payload)],
            "error": None,
        }
    except Exception as e:  # noqa: BLE001 - 单题失败不该中断整轮评测
        return {"answer": f"LLM 调用失败: {e}", "entities": [], "assertions": [], "error": str(e)}


async def _collect_offline(
    queries: List[str], args, mode: str, on_done=None
) -> List[Dict[str, Any]]:
    """闭卷直答（``mode="none"``）：不给任何材料，作为"检索是否带来增益"的下界。

    记录结构与 ``collect_rag`` / ``collect_kg`` 同形（同样的 ``audit`` / ``material``
    字段），这样下游统计与轨迹审计可以一视同仁。检索臂各自在自己的 ``collect_*``
    里做检索，本函数不持有语料，``n_contexts`` / ``retrieved`` 恒为空。
    """
    from agent.llm_factory import LLMFactory
    from agent.reasoning.trajectory_audit import TrajectoryAuditor, format_material
    from agent.validation.assertion import normalize_sequence

    factory = LLMFactory(endpoint=getattr(args, "endpoint", None))
    auditor = TrajectoryAuditor(factory)

    label = METHOD_LABELS[mode]

    async def one(_i: int, q: str) -> Dict[str, Any]:
        gen = await _generate(factory, q, "")
        assertions = normalize_sequence(gen["assertions"])
        material = format_material(passages="")
        audit = await auditor.audit(q, [a.to_text() for a in assertions], material)
        return {
            "query": q,
            "answer": gen["answer"],
            "entities": gen["entities"],
            "assertions": gen["assertions"],
            "n_contexts": 0,
            "top_score": 0.0,
            "retrieval": mode,
            "retrieved": [],
            "error": gen["error"],
            "audit": audit,
            "material": material,
        }

    return await concurrent_map(queries, one, args.concurrency, label, on_done)


async def collect_none(queries: List[str], args, on_done=None) -> List[Dict[str, Any]]:
    """无检索闭卷直答：不给任何材料，作为"检索是否带来增益"的下界。"""
    return await _collect_offline(queries, args, "none", on_done)


async def collect_kg(
    queries: List[str], args, use_hyperedge: bool, on_done=None
) -> List[Dict[str, Any]]:
    from agent.validation.assertion import assertions_from_hypothesis
    from reasoning_cli import ReasoningExperiment

    kg_data = load_kg(Path(args.kg))
    if not use_hyperedge:
        kg_data = dict(kg_data, hyperedges=[])

    out_dir = Path(args.output).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # 临时文件名唯一化，避免 binary 与 hyper 两条通路互相覆盖，
    # 也避免中途异常留下残留文件。
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_dir),
        prefix="_tmp_kg_eval_",
        suffix=".json",
    )
    tmp_path = Path(tmp_name)
    label = "完整超图" if use_hyperedge else "纯二元关系"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(kg_data, f, ensure_ascii=False)

        def make_exp() -> ReasoningExperiment:
            return ReasoningExperiment(
                kg_path=tmp_path,
                max_iterations=args.iterations,
                assertion_threshold=args.threshold,
                endpoint=getattr(args, "endpoint", None),
                mechanism_retrieval=args.mechanism_retrieval,
                mechanism_retrieval_tool_calls=args.mechanism_retrieval_tool_calls,
                mechanism_retrieval_web_search=(
                    None if args.no_mechanism_web is None else not args.no_mechanism_web
                ),
                mechanism_retrieval_external=(
                    None if args.no_mechanism_external is None else not args.no_mechanism_external
                ),
            )

        def make_record(q: str, r: Dict[str, Any]) -> Dict[str, Any]:
            hypothesis = r.get("hypothesis") or {}
            return {
                "query": q,
                "answer": r.get("nl_summary", ""),
                "entities": r.get("matched_entities", []),
                "assertions": [a.to_dict() for a in assertions_from_hypothesis(hypothesis)],
                # 断言支持率与依据来源：由生成侧的轨迹审计给出（与基线同一评估器）
                "audit": {
                    "n_total": r.get("n_assertions", 0),
                    "n_supported": r.get("n_supported", 0),
                    "support_rate": r.get("assertion_support_rate"),
                    # 与基线四法同键：达标率按「支持率达标 且 结论可由断言推出」判定
                    "conclusion_established": r.get("argument_established"),
                    "source_counts": r.get("source_counts") or {},
                    "items": r.get("audit_items") or [],
                },
                "anchor_coverage_rate": r.get("anchor_coverage_rate"),
                "mechanism_retrieval": r.get("mechanism_retrieval") or {"enabled": False},
                "material": ((r.get("mechanism_retrieval") or {}).get("evidence_text") or ""),
                "generation_external_access": bool(r.get("generation_external_access")),
                "iterations": r.get("iterations"),
                "elapsed_seconds": r.get("elapsed_seconds"),
                "hypothesis": hypothesis,
                "nl_summary": r.get("nl_summary"),
                "error": r.get("error"),
            }

        # 每题一次完整推理会话（实测 15~35 分钟），串行跑 125 题要一天多，
        # 所以按 --concurrency 开若干并发槽。每个槽独占一个 ReasoningExperiment
        # 实例：该类在第一次查询时会惰性建向量索引，共享实例会在并发下竞态。
        n_slots = max(1, min(int(getattr(args, "concurrency", 1) or 1), len(queries)))
        # 队列保证各槽取到的题不重复；结果按原下标回填，保证逐题配对顺序不变。
        queue: "asyncio.Queue[Any]" = asyncio.Queue()
        for i, q in enumerate(queries):
            queue.put_nowait((i, q))
        results: List[Any] = [None] * len(queries)
        lock = asyncio.Lock()
        state = {"done": 0}

        async def consume(exp: ReasoningExperiment) -> None:
            while True:
                try:
                    i, q = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    r = await exp.run_single(q, use_hyperedge=use_hyperedge)
                except Exception as e:  # noqa: BLE001 - 单题失败不该中断整轮评测
                    r = {
                        "hypothesis": {},
                        "nl_summary": f"推理失败: {e}",
                        "matched_entities": [],
                        "audit_items": [],
                        "error": str(e),
                    }
                results[i] = make_record(q, r)
                async with lock:
                    state["done"] += 1
                    print(f"  [{label} {state['done']}/{len(queries)} 并发{n_slots}] {q}")
                    if on_done:
                        on_done(results)

        if n_slots == 1:
            # 并发 1 时不必建队列，保持与旧版逐题串行完全一致的执行路径。
            exp = make_exp()
            for i, q in enumerate(queries):
                print(f"  [{label} {i + 1}/{len(queries)}] {q}")
                try:
                    r = await exp.run_single(q, use_hyperedge=use_hyperedge)
                except Exception as e:  # noqa: BLE001
                    r = {
                        "hypothesis": {},
                        "nl_summary": f"推理失败: {e}",
                        "matched_entities": [],
                        "audit_items": [],
                        "error": str(e),
                    }
                results[i] = make_record(q, r)
                if on_done:
                    on_done(results)
        else:
            await asyncio.gather(*(consume(make_exp()) for _ in range(n_slots)))
        return results
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def _passes_threshold(rate: float, established: Optional[bool], threshold: float) -> bool:
    """单题是否达标：断言支持率过线 **且** 结论可由断言推出。

    ``established`` 为 ``None`` 表示审计没给出这项判定（例如整轮审计失败）；
    与本研究迭代终止规则一致，只有明确的 ``False`` 才算不达标。
    """
    return rate >= threshold and established is not False


def structural_stats(records: List[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    """断言支持率与达标率：均值/标准差 + 逐问题取值（供分布图与配对检验使用）。

    取值来自轨迹审计（``record["audit"]``）：各方法用同一个评估器，逐问题序列
    逐位对齐。另外统计依据来源（内部图谱 / 外部检索 / 无依据）与生成侧开卷度；
    来源分类只对知识图谱方法有意义。

    ``assertion_support_rate`` 是逐题支持率的均值（一条断言有没有依据）；
    ``threshold_rate`` 是逐题是否达标的比例（一道题有没有算成功，见
    ``_passes_threshold``）。两者是不同量纲，表 6 分列报告。
    """
    per_query: List[Dict[str, Any]] = []
    src_total = {"internal": 0, "external": 0, "none": 0}
    n_assertions = 0
    n_supported = 0
    for r in records:
        audit = r.get("audit") or {}
        rate = audit.get("support_rate")
        rate = 0.0 if rate is None else float(rate)
        established = audit.get("conclusion_established")
        per_query.append(
            {
                "query": r.get("query", ""),
                "n": int(audit.get("n_total") or 0),
                "n_supported": int(audit.get("n_supported") or 0),
                "rate": round(rate, 4),
                "established": established,
                "passed": _passes_threshold(rate, established, threshold),
                "items": audit.get("items") or [],
            }
        )
        n_assertions += int(audit.get("n_total") or 0)
        n_supported += int(audit.get("n_supported") or 0)
        # 来源护栏：材料里只有外部工具（联网检索的 web_search / web_fetch）时，
        # 裁判仍可能把断言标成 internal。同一道判定在生成时就已加进 TrajectoryAuditor，
        # 这里再应用一次，好让**护栏之前采集的存档记录**也按同一口径入表，
        # 不必重跑（表 6 的「依据来源」行只读这里的累加值）。
        sc = dict(audit.get("source_counts") or {})
        if sc.get("internal") and material_is_external_only(r.get("material") or ""):
            sc["external"] = int(sc.get("external") or 0) + int(sc["internal"])
            sc["internal"] = 0
        for k in src_total:
            src_total[k] += int(sc.get(k) or 0)

    rates = [p["rate"] for p in per_query]
    anchor_rates = [
        float(r["anchor_coverage_rate"])
        for r in records
        if r.get("anchor_coverage_rate") is not None
    ]
    n_open = sum(1 for r in records if r.get("generation_external_access"))
    out: Dict[str, Any] = {
        "n_questions": len(rates),
        "n_questions_with_assertions": sum(1 for p in per_query if p["n"]),
        "n_assertions": n_assertions,
        "n_supported": n_supported,
        "support_rate_pooled": round(n_supported / n_assertions, 4) if n_assertions else None,
        "source_counts": src_total,
        "per_query": per_query,
        "values": [round(v, 6) for v in rates],
        "anchor_values": [round(v, 6) for v in anchor_rates],
        "n_generation_open_access": n_open,
        "generation_access_rate": round(n_open / len(records), 4) if records else None,
    }
    if not rates:
        out.update(
            {
                "assertion_support_rate": None,
                "assertion_support_rate_std": None,
                "threshold_rate": None,
                "threshold_successes": 0,
            }
        )
        return out
    n_passed = sum(1 for p in per_query if p["passed"])
    out.update(
        {
            "assertion_support_rate": round(mean(rates), 4),
            "assertion_support_rate_std": round(pstdev(rates), 4) if len(rates) > 1 else 0.0,
            "threshold_rate": round(n_passed / len(rates), 4),
            "threshold_successes": n_passed,
        }
    )
    return out


def _surprise_factory(args, default_factory):
    """惊奇度可用独立端点：它是**评估者**而非生成器，换模型不影响生成口径。

    而且它是逐条断言的 2n 次短采样，量极大（见 --surprise-base-url 的说明），
    默认与推理共端点会在本地 GPU 上跑出几十小时。给了独立端点就走那边。
    """
    if not (getattr(args, "surprise_base_url", None) or getattr(args, "surprise_model", None)):
        return default_factory
    from agent.llm_factory import LLMEndpoint, LLMFactory

    ep = LLMEndpoint(
        base_url=getattr(args, "surprise_base_url", None),
        api_key=getattr(args, "surprise_api_key", None),
        model=getattr(args, "surprise_model", None),
    )
    print_info(
        f"  惊奇度走独立端点: {ep.describe()['model'] or '(默认)'} @ "
        f"{ep.describe()['base_url'] or '(默认)'}"
    )
    return LLMFactory(endpoint=ep)


async def surprise_stats(
    records: List[Dict[str, Any]],
    factory,
    samples: int = 30,
    concurrency: int = 2,
    max_assertions_per_query: int = 6,
) -> Dict[str, Any]:
    """单一贝叶斯惊奇度：先验只看最终断言，后验看生成时的完整上下文。

    主指标为按理论上界归一化的均值变化 Δμ，KL 作为 v1.0 对照字段。观测单位是
    每问题一个值（该问题各断言的平均），与断言支持率一致，配对检验的前提才成立。
    """
    from agent.validation.bayesian_surprise import (
        BayesianSurpriseScorer,
        compute_context_surprise,
    )

    # batch=False：逐轮采样。批处理（一次要 n 个判断）会把 k/n 压成 0 或 1，
    # 先验/后验的均值与浓度都会被篡改，详见 BayesianSurpriseScorer 的文档。
    scorer = BayesianSurpriseScorer(llm_factory=factory, samples=samples, batch=False)

    per_query: List[Optional[float]] = [None] * len(records)
    items: List[Dict[str, Any]] = []
    for qi, rec in enumerate(records):
        statements = [
            it.get("statement")
            for it in ((rec.get("audit") or {}).get("items") or [])
            if it.get("statement")
        ]
        if not statements:
            continue
        report = await compute_context_surprise(
            scorer,
            statements,
            rec.get("material") or "",
            question=rec.get("query", ""),
            concurrency=concurrency,
            max_assertions=max_assertions_per_query,
        )
        got = report.get("items") or []
        items.extend(got)
        vals = [
            it.get("normalized_surprise") for it in got if it.get("normalized_surprise") is not None
        ]
        if vals:
            per_query[qi] = round(sum(vals) / len(vals), 6)

    out: Dict[str, Any] = {"samples": samples, "per_query": per_query}
    ns = [
        it.get("normalized_surprise") for it in items if it.get("normalized_surprise") is not None
    ]
    if ns:
        out["surprise"] = {
            "n": len(ns),
            "mean_normalized_surprise": round(sum(ns) / len(ns), 4),
            "distribution": ns,
        }
    else:
        out["surprise"] = {
            "n": 0,
            "mean_normalized_surprise": None,
            "note": "没有可用于惊奇度计算的断言",
        }
    return out


def build_statistics(
    summary: Dict[str, Any], threshold: float, bootstrap: int = 2000
) -> Dict[str, Any]:
    """把各方法的逐问题取值汇总成带置信区间与配对检验的统计结果。"""
    from agent.analysis import summarize_metric, summarize_proportion

    methods = [m for m in METHOD_ORDER if m in summary]

    # 逐问题取值必须**逐位对齐**（配对检验按同一个问题配对）：各方法由同一个
    # 轨迹审计器给出，序列等长；缺值的按 0 计，不能过滤掉。
    support_values = {
        m: (summary[m].get("structural") or {}).get("values") or []
        for m in methods
        if (summary[m].get("structural") or {}).get("values")
    }

    stats: Dict[str, Any] = {
        "threshold": threshold,
        "assertion_support_rate": summarize_metric(support_values, bootstrap=bootstrap),
        "method_order": methods,
    }
    if support_values:
        stats["threshold_rate"] = {
            m: summarize_proportion(
                int(summary[m]["structural"].get("threshold_successes") or 0),
                int(summary[m]["structural"].get("n_questions") or 0),
            )
            for m in support_values
        }
    # 依据来源构成（内部 / 外部 / 无依据）：论文表 6 的那一行
    sources = {
        m: (summary[m].get("structural") or {}).get("source_counts")
        for m in methods
        if (summary[m].get("structural") or {}).get("source_counts")
    }
    if sources:
        stats["source_counts"] = sources

    # 锚点覆盖率（仅 KG 方法有）：逐题记录已带 anchor_coverage_rate
    anchor_values = {
        m: (summary[m].get("structural") or {}).get("anchor_values") or []
        for m in methods
        if (summary[m].get("structural") or {}).get("anchor_values")
    }
    if anchor_values:
        stats["anchor_coverage_rate"] = summarize_metric(anchor_values, bootstrap=bootstrap)

    # 贝叶斯惊奇度（单一指标）。观测单位取"每个问题一个值"，与上面几个指标一致。
    values = {}
    for m in methods:
        vals = [
            v for v in ((summary[m].get("surprise") or {}).get("per_query") or []) if v is not None
        ]
        if vals:
            values[m] = vals
    if values:
        stats["surprise"] = summarize_metric(values, bootstrap=bootstrap)
    return stats


def write_figures(
    summary: Dict[str, Any],
    stats: Dict[str, Any],
    out_dir: Path,
    threshold: float,
    prefix: str = "table6",
) -> Dict[str, Dict[str, str]]:
    """生成论文级图（SVG/PDF/PNG）。"""
    from agent.analysis import (
        bar_with_ci,
        metrics_grid,
        source_stacked_bar,
        surprise_distribution,
    )

    out_dir = Path(out_dir)
    figures: Dict[str, Dict[str, str]] = {}
    methods = [m for m in METHOD_ORDER if m in summary]

    # 图 1：断言支持率分布（各方法同一审计器）
    values = {
        m: (summary[m].get("structural") or {}).get("values") or []
        for m in methods
        if (summary[m].get("structural") or {}).get("values")
    }
    figures["support_rate_distribution"] = metrics_grid(
        [
            {
                "title": "Assertion support rate",
                "ylabel": "rate",
                "values": values,
                "ylim": (0, 1.05),
            }
        ],
        out_dir,
        f"{prefix}_support_rate",
        ncols=1,
    )

    # 图 2：达标率 + Wilson CI
    if stats.get("threshold_rate"):
        by_method = {
            m: {
                "rate": s.get("rate"),
                "ci_low": s.get("ci_low"),
                "ci_high": s.get("ci_high"),
                "n": s.get("n"),
            }
            for m, s in stats["threshold_rate"].items()
        }
        figures["threshold_rate"] = bar_with_ci(
            by_method,
            f"Attainment rate (support ≥ {threshold})",
            "Threshold attainment",
            out_dir,
            f"{prefix}_threshold_rate",
        )

    # 图 3：依据来源构成
    if stats.get("source_counts"):
        figures["source_share"] = source_stacked_bar(
            stats["source_counts"],
            "Source of the evidence behind each assertion",
            out_dir,
            f"{prefix}_source_share",
        )

    # 图 4：惊奇度分布（如启用）
    surprise_values: Dict[str, List[float]] = {}
    for m in methods:
        dist = ((summary[m].get("surprise") or {}).get("surprise") or {}).get("distribution")
        if dist:
            surprise_values[m] = dist
    if surprise_values:
        figures["surprise_distribution"] = surprise_distribution(
            surprise_values,
            "Bayesian surprise",
            out_dir,
            f"{prefix}_surprise",
        )
    return figures


def write_table6(
    summary: Dict[str, Any],
    md_path: Path,
    csv_path: Path,
    threshold: float = 0.6,
    stats: Optional[Dict[str, Any]] = None,
) -> None:
    order = list(METHOD_ORDER)
    methods = [m for m in order if m in summary]

    rows: List[List[str]] = []
    header = ["指标"] + [METHOD_LABELS.get(m, m) for m in methods]

    def row(label, fn, fmt="{:.3f}"):
        vals = []
        for m in methods:
            v = fn(summary[m])
            vals.append(
                "N/A" if v is None else (fmt.format(v) if isinstance(v, (int, float)) else str(v))
            )
        return [label] + vals

    def row_stat(label, stats_key, attr, fmt="{:.3f}"):
        """从统计结果里取 mean±std 或 95% CI。"""
        out = [label]
        dists = ((stats or {}).get(stats_key) or {}).get("distributions") or {}
        for m in methods:
            d = dists.get(m)
            if not d or d.get("mean") is None:
                out.append("N/A")
                continue
            mean_v = fmt.format(d["mean"])
            if attr == "mean_std" and d.get("std") is not None:
                out.append(f"{mean_v} ± {fmt.format(d['std'])}")
            elif attr == "mean_ci" and d.get("ci_low") is not None:
                out.append(f"{mean_v} [{fmt.format(d['ci_low'])}, {fmt.format(d['ci_high'])}]")
            else:
                out.append(mean_v)
        return out

    if stats:
        rows.append(row_stat("断言支持率 (mean ± SD)", "assertion_support_rate", "mean_std"))
        rows.append(row_stat("　断言支持率 95% CI", "assertion_support_rate", "mean_ci"))
        thr = stats.get("threshold_rate") or {}
        out = [f"达标率(断言支持率≥{threshold} 且结论可由断言推出) [Wilson 95% CI]"]
        for m in methods:
            s = thr.get(m)
            out.append(
                "N/A"
                if not s or s.get("rate") is None
                else f"{s['rate']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]"
            )
        rows.append(out)

        # 依据来源（内部 / 外部）：分类只对知识图谱方法有意义
        src = stats.get("source_counts") or {}
        out = ["依据来源（内部·外部）"]
        for m in methods:
            c = src.get(m)
            total = sum(c.values()) if c else 0
            if not c or not total:
                out.append("N/A")
            else:
                out.append(
                    f"内部 {c.get('internal', 0)} ({c.get('internal', 0) / total:.1%})"
                    f" · 外部 {c.get('external', 0)} ({c.get('external', 0) / total:.1%})"
                    f" · 无依据 {c.get('none', 0)} ({c.get('none', 0) / total:.1%})"
                )
        rows.append(out)

        # 以下两行是论文表 6 的第 5、6 行，次序与论文表头一致（惊奇度在前、锚点覆盖在后）。
        # 贝叶斯惊奇度：单一指标（先验只看断言，后验看完整生成上下文）
        if stats.get("surprise"):
            rows.append(row_stat("贝叶斯惊奇度 (mean ± SD)", "surprise", "mean_std"))
        # 锚点覆盖率（仅 KG 方法有意义）：逐题记录里的 anchor_coverage_rate
        if stats.get("anchor_coverage_rate"):
            rows.append(row_stat("锚点覆盖率 (mean ± SD)", "anchor_coverage_rate", "mean_std"))

        # 论文表 6 不含这两个区间，单独附在后面，避免插在正文行之间造成照抄错位。
        extra: List[List[str]] = []
        if stats.get("surprise"):
            extra.append(row_stat("　贝叶斯惊奇度 95% CI", "surprise", "mean_ci"))
        if stats.get("anchor_coverage_rate"):
            extra.append(row_stat("　锚点覆盖率 95% CI", "anchor_coverage_rate", "mean_ci"))
        if extra:
            rows.append([""] * len(header))
            rows.append(["补充区间（论文表 6 不含）"] + [""] * (len(header) - 1))
            rows.extend(extra)

        comparisons = (stats.get("assertion_support_rate") or {}).get("comparisons") or []
        if comparisons:
            rows.append([""] * len(header))
            rows.append(["方法间配对检验（Wilcoxon，Holm 校正）"] + [""] * (len(header) - 1))
            for c in comparisons:
                a = METHOD_LABELS.get(c["method_a"], c["method_a"])
                b = METHOD_LABELS.get(c["method_b"], c["method_b"])
                p = c.get("p_value_holm")
                mark = "显著" if c.get("significant_after_holm") else "不显著"
                rows.append(
                    [
                        f"　{a} vs {b}",
                        f"Δ={c.get('mean_diff')}",
                        f"p_holm={p if p is not None else 'NA'} ({mark})",
                        f"Cliff's δ={c.get('cliffs_delta')}",
                    ]
                    + [""] * max(0, len(header) - 4)
                )
    else:
        rows.append(
            row("断言支持率", lambda s: (s.get("structural") or {}).get("assertion_support_rate"))
        )
        rows.append(
            row(
                f"达标率(≥{threshold})", lambda s: (s.get("structural") or {}).get("threshold_rate")
            )
        )

    md = ["# Table 6. 机制解释生成性能对比", ""]
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md.append("| " + " | ".join(r) + " |")
    md.append("")
    md.append(
        "说明：断言支持率由轨迹审计给出 —— 一个评估智能体读生成阶段的材料与工具"
        "调用轨迹，判断每条断言是否有据，并标出依据来自内部知识图谱还是外部检索；"
        "各方法用同一个评估器，超边整体作为一条断言，不拆成实体对。"
    )
    md.append(
        "断言支持率是逐题取值（被支持断言的占比）的均值；达标率是逐题是否达标的比例，"
        "单题达标要求支持率过线 **且** 审计判定结论可由这些断言推出 —— 两者量纲不同，"
        "不可互相替代。"
    )
    md.append("依据来源分类只对知识图谱方法有意义：其余方法没有「本研究图谱」这一侧。")
    md.append(
        "锚点覆盖率仅对知识图谱方法（纯二元关系 / 完整超图）有意义，表示生成答案时"
        "从本研究图谱直接命中的断言占全部断言的比例；其余方法无此字段，填 N/A。"
    )
    md.append(
        "± 为标准差；方括号为 95% 置信区间（均值用 bootstrap，达标率用 Wilson 区间）；"
        "方法间比较为同一问题集上的配对 Wilcoxon 符号秩检验，p 值经 Holm–Bonferroni 校正，"
        "效应量为 Cliff's δ。"
    )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    print("\n" + "\n".join(md))


async def main_async(args) -> int:
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.from_results:
        print_info(f"从已有结果加载: {args.from_results}")
        with open(args.from_results, "r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        if not args.queries:
            print("[ERR] 需要 --queries，或使用 --from-results 加载已有结果")
            return 1
        queries = load_queries(Path(args.queries))
        print_info(f"问题数: {len(queries)}；方法: {args.methods}；并发: {args.concurrency}")
        ckpt = partial_path(output_path)
        collected: Dict[str, Dict[int, Dict[str, Any]]] = load_partial(ckpt) if args.resume else {}
        if args.resume and collected:
            print_info(
                "从检查点续跑: "
                + ckpt.name
                + "（已完成 "
                + "、".join(f"{m}={len(r)}" for m, r in sorted(collected.items()))
                + "）"
            )

        raw: Dict[str, List[Dict[str, Any]]] = {}
        collectors = {
            "web": collect_web,
            "rag": collect_rag,
            "lightrag": collect_lightrag,
            "hypergraphrag": collect_hypergraphrag,
            "none": lambda q, a, on_done=None: _collect_offline(q, a, "none", on_done),
            "binary": lambda q, a, on_done=None: collect_kg(q, a, False, on_done),
            "hyper": lambda q, a, on_done=None: collect_kg(q, a, True, on_done),
        }

        def make_on_done(method: str, indices: List[int]):
            def on_done(results) -> None:
                for j, rec in enumerate(results):
                    if rec is not None:
                        collected[method][indices[j]] = rec
                save_partial(ckpt, collected, len(queries))

            return on_done

        for m in args.methods:
            if m not in collectors:
                print(f"  [WARN] 未知方法 {m}，跳过")
                continue
            bucket = collected.setdefault(m, {})
            todo = [i for i in range(len(queries)) if i not in bucket]
            if not todo:
                print_header(f"采集方法：{METHOD_LABELS.get(m, m)}（检查点已完整，跳过）")
            else:
                print_header(
                    f"采集方法：{METHOD_LABELS.get(m, m)}"
                    + (
                        f"（续跑 {len(todo)}/{len(queries)} 题）"
                        if len(todo) < len(queries)
                        else ""
                    )
                )
                sub = await collectors[m](
                    [queries[i] for i in todo], args, on_done=make_on_done(m, todo)
                )
                for j, i in enumerate(todo):
                    if sub[j] is not None:
                        bucket[i] = sub[j]
                save_partial(ckpt, collected, len(queries))
            missing = [i for i in range(len(queries)) if i not in bucket]
            if missing:
                raise RuntimeError(
                    f"{m}: 只收到 {len(bucket)}/{len(queries)} 条，缺题号 {missing[:10]}"
                )
            raw[m] = [bucket[i] for i in range(len(queries))]

        raw_path = output_path.with_name(output_path.stem + "_raw.json")
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
        print_info(f"原始输出已保存: {raw_path}")

    from agent.llm_factory import LLMFactory

    factory = LLMFactory(endpoint=getattr(args, "endpoint", None))

    summary: Dict[str, Any] = {}
    for method, records in raw.items():
        print_header(f"评估方法：{METHOD_LABELS.get(method, method)}（{len(records)} 条）")
        entry: Dict[str, Any] = {"n": len(records)}

        n_assertions = sum(len(r.get("assertions") or []) for r in records)
        entry["n_assertions"] = n_assertions

        print_info("  轨迹审计（断言支持率与依据来源）…")
        entry["structural"] = structural_stats(records, args.threshold)
        print_info(
            f"    断言支持率: {entry['structural']['assertion_support_rate']}，"
            f"达标率: {entry['structural']['threshold_rate']}，"
            f"来源: {entry['structural']['source_counts']}"
        )

        if args.surprise:
            print_info("  贝叶斯惊奇度（只看断言 vs 看完整上下文）…")
            entry["surprise"] = await surprise_stats(
                records,
                _surprise_factory(args, factory),
                samples=args.surprise_samples,
                concurrency=args.surprise_concurrency,
            )
        elif (args.reuse_surprise or {}).get(method, {}).get("surprise"):
            print_info("  贝叶斯惊奇度：复用已有采样结果，不重新调用端点")
            entry["surprise"] = args.reuse_surprise[method]["surprise"]

        summary[method] = entry
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                {"summary": summary, "config": vars(args)},
                f,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

    print_header("分布统计与显著性检验")
    stats = build_statistics(summary, args.threshold, bootstrap=args.bootstrap)
    stats_path = output_path.with_name(output_path.stem + "_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
    print_info(f"统计结果: {stats_path}")

    md_path = output_path.with_name(output_path.stem + "_table6.md")
    csv_path = output_path.with_name(output_path.stem + "_table6.csv")
    write_table6(summary, md_path, csv_path, threshold=args.threshold, stats=stats)

    figures: Dict[str, Dict[str, str]] = {}
    if not args.no_figures:
        print_header("生成论文级图（SVG / PDF / PNG）")
        figures = write_figures(
            summary, stats, output_path.parent, args.threshold, prefix=output_path.stem + "_fig"
        )
        for name, paths in figures.items():
            if paths:
                print_info(f"  {name}: {', '.join(Path(p).name for p in paths.values())}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"summary": summary, "config": vars(args), "statistics": stats, "figures": figures},
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    print_info(f"对比结果: {output_path}")
    print_info(f"论文表格(MD): {md_path}")
    print_info(f"论文表格(CSV): {csv_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="多方法对比评测（论文表 6）")
    p.add_argument("--queries", "-Q", help="问题文件（每行一个）")
    p.add_argument("--kg", "-k", default="data/final/kg_global_Q8.db", help="知识图谱路径")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["web", "rag", "binary", "hyper"],
        choices=list(METHOD_ORDER),
        help="要评测的方法（默认现有四种；none 为闭卷基线，"
        "不查图、不联网；lightrag 需要预先建好的索引）",
    )
    p.add_argument("--from-results", help="从已有的 *_raw.json 加载，跳过采集")
    p.add_argument("--output", "-o", default="output/table6_comparison.json", help="输出路径")
    add_llm_cli_args(p)
    p.add_argument("--iterations", "-i", type=int, default=3, help="KG 推理最大迭代轮次")
    p.add_argument(
        "--threshold", "-t", type=float, default=0.6, help="断言支持率达标阈值（默认 0.6）"
    )
    p.add_argument("--top-k", type=int, default=5, help="RAG 检索条数")
    p.add_argument(
        "--rag-source", choices=["auto", "summary", "chunk"], default="auto", help="RAG 语料来源"
    )
    p.add_argument("--web-iterations", type=int, default=8, help="ReAct 最大迭代轮次")
    p.add_argument(
        "--lightrag-working-dir",
        default=DEFAULT_WORKING_DIR,
        help="LightRAG 索引目录（由 scripts/data_prep/build_lightrag_index.py 产出；"
        "本脚本只查询，不建索引；相对路径锚在项目根）",
    )
    p.add_argument(
        "--lightrag-mode",
        default="mix",
        choices=["local", "global", "hybrid", "naive", "mix", "bypass"],
        help="LightRAG 检索模式，默认 mix（图谱 + 向量）",
    )
    p.add_argument(
        "--hypergraphrag-working-dir",
        default=DEFAULT_HYPERGRAPHRAG_WORKING_DIR,
        help="HyperGraphRAG 索引目录（由 scripts/data_prep/build_hypergraphrag_index.py 产出；"
        "相对路径锚在项目根）",
    )
    p.add_argument(
        "--hypergraphrag-mode",
        default="hybrid",
        choices=["hybrid", "local", "global"],
        help="HyperGraphRAG 检索模式：hybrid（实体+超边两路）/ local / global",
    )
    p.add_argument(
        "--hypergraphrag-top-k",
        type=int,
        default=60,
        help="HyperGraphRAG 检索预算（上游默认 60，不套用 --top-k）",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="采集阶段的并发槽数（每题一个槽）。KG 两法每题一次完整推理"
        "（实测 15~35 分钟），串行跑 125 题要一天多；并发 3 是本地"
        "双 ollama 实例下的稳妥值，调大只会互相排队。1 即纯串行。",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="从 <输出名>_partial.json 检查点续跑：已完整采到的方法直接跳过，"
        "只补缺失的题。采集阶段每题完成即写检查点，崩溃最多丢正在跑的几题。",
    )
    p.add_argument(
        "--surprise",
        action="store_true",
        help="额外计算贝叶斯惊奇度（只看断言 vs 看完整生成上下文）",
    )
    p.add_argument(
        "--reuse-surprise-from",
        default=None,
        metavar="JSON",
        help="从既有的输出 JSON 里复用 summary[*].surprise，跳过后端采样。"
        "配合 --from-results 重算聚合（改列序/达标率口径后）时用，"
        "避免把外部端点上每题 2n 次采样再打一遍；传了 --surprise 则以重算为准",
    )
    p.add_argument(
        "--surprise-samples",
        type=int,
        default=30,
        help="惊奇度先验/后验**各**采样次数 n（AutoDiscovery 主实验用 30）。"
        "真实成本是每个断言 2n 次 LLM 调用（采样必须逐轮发起，不能合并成一次调用）",
    )
    p.add_argument(
        "--surprise-base-url",
        default=None,
        help="惊奇度采样用的**独立**端点（默认与推理同一个）。"
        "成本提示：125 题 × 6 方法 × 每题最多 6 条断言 × 2n 次调用，"
        "n=30 时约 27 万次短调用，本地 9B 串行跑要几十小时；"
        "改走外部 API 可以高并发且不占 GPU。",
    )
    p.add_argument("--surprise-model", default=None, help="惊奇度采样用的模型名")
    p.add_argument("--surprise-api-key", default=None, help="惊奇度采样用的密钥")
    p.add_argument(
        "--surprise-concurrency",
        type=int,
        default=8,
        help="惊奇度采样并发（默认 8；外部 API 可再调高）",
    )
    p.add_argument(
        "--bootstrap", type=int, default=2000, help="bootstrap 置信区间重采样次数（默认 2000）"
    )
    p.add_argument(
        "--no-figures", action="store_true", help="不生成论文级图（默认生成 SVG/PDF/PNG）"
    )
    p.add_argument(
        "--mechanism-retrieval",
        dest="mechanism_retrieval",
        action="store_true",
        default=None,
        help="KG 推理作答前先做一轮机制证据检索（用的是核验者那套工具），"
        "把材料注入生成提示词并留下可审计轨迹。不传时取 config/pipeline.yaml",
    )
    p.add_argument(
        "--no-mechanism-retrieval",
        dest="mechanism_retrieval",
        action="store_false",
        default=None,
        help="关闭机制证据检索（闭合口径对照臂）",
    )
    p.add_argument(
        "--mechanism-retrieval-tool-calls",
        type=int,
        default=None,
        help="机制检索工具调用次数上限（默认取配置，8）",
    )
    p.add_argument(
        "--no-mechanism-web",
        action="store_true",
        default=None,
        help="机制检索禁用通用联网检索（只用图谱与文献）",
    )
    p.add_argument(
        "--no-mechanism-external",
        action="store_true",
        default=None,
        help="机制检索不用任何外部工具（只用本研究图谱），用于对照外部知识对推理的影响",
    )
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    args.endpoint = endpoint_from_args(args)
    setup_logging(verbose=args.verbose)
    # 聚合阶段重算表格时，惊奇度采样结果可以从上一次的输出 JSON 里原样拿回来：
    # 它是外部端点上每题 2n 次调用的结果，重跑一遍只是白烧外部配额。
    args.reuse_surprise = {}
    if getattr(args, "reuse_surprise_from", None):
        with open(args.reuse_surprise_from, "r", encoding="utf-8") as f:
            args.reuse_surprise = json.load(f).get("summary") or {}
        print_info(
            f"复用惊奇度采样结果: {args.reuse_surprise_from}（{len(args.reuse_surprise)} 个方法）"
        )
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("\n中断")
        return 1


if __name__ == "__main__":
    sys.exit(main())
