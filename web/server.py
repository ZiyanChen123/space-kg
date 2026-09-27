"""web/server.py — FastAPI 后端。

长任务走 web.jobs 队列，HTTP 立即返回 job_id。
知识图谱以进程级单例缓存。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.logging_utils import setup_logging  # noqa: E402
from web.jobs import JobContext, get_job_manager  # noqa: E402
from web.kg_service import get_kg_service  # noqa: E402
from web.schemas import (  # noqa: E402
    BaselineCompareRequest,
    BatchHypothesisRequest,
    ComparisonRequest,
    ConflictDedupRequest,
    JobAccepted,
    LlmVerifyRequest,
    QualityStatsRequest,
    QuerySetRequest,
    ReasoningBatchRequest,
    ReasoningRequest,
    ValidationRequest,
    WebBaselineRequest,
)

logger = logging.getLogger(__name__)

STATIC_DIR = ROOT_DIR / "web" / "static"
OUTPUT_DIR = ROOT_DIR / "output"

app = FastAPI(
    title="空间生物学知识超图平台",
    description="多智能体知识超图构建 · 假说生成与外部断言核验 · 对比评测",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # `allow_credentials=True` together with a wildcard origin is rejected by
    # browsers and serves no purpose here (the API uses no cookies/session), while
    # it did allow any web page to drive the local API cross-origin. The wildcard
    # is intentional so the UI also works when published to a LAN address.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================================
# 共享组件
# ======================================================================

_llm_factories: Dict[str, Any] = {}


def get_llm_factory(provider: Optional[str] = None):
    key = (provider or "__default__").strip().lower() or "__default__"
    if key in _llm_factories:
        return _llm_factories[key]
    try:
        from agent.llm_factory import LLMFactory
        factory = LLMFactory(provider=provider) if provider else LLMFactory()
    except Exception as exc:
        logger.warning("[Web] LLMFactory 初始化失败 (provider=%s): %s", provider, exc)
        return None
    _llm_factories[key] = factory
    return factory


_provider_cache: Dict[str, Any] = {"t": 0.0, "v": {}}


def _provider_info(refresh: bool = False) -> Dict[str, Any]:
    if not refresh and time.time() - _provider_cache["t"] < 30:
        return _provider_cache["v"]

    info: Dict[str, Any] = {
        "llm_available": False,
        "provider": os.getenv("LLM_PROVIDER", "local"),
        "model": "",
        "embedding_available": False,
        "tavily_available": bool(os.getenv("TAVILY_API_KEY", "").strip()),
        "bioportal_available": bool(os.getenv("BIOPORTAL_API_KEY", "").strip()),
        "providers": {},
    }
    for name in ("local", "icompify", "siliconflow"):
        try:
            f = get_llm_factory(name)
            if f is None:
                info["providers"][name] = {"configured": False}
                continue
            info["providers"][name] = {
                "configured": bool(getattr(f, "llm_api_keys", [])),
                "model": getattr(f, "llm_model", ""),
                "base_url": getattr(f, "llm_base_url", ""),
            }
        except Exception:
            info["providers"][name] = {"configured": False}

    factory = get_llm_factory()
    if factory is not None:
        info["llm_available"] = bool(getattr(factory, "llm_api_keys", []))
        info["model"] = getattr(factory, "llm_model", "")
        info["embedding_available"] = bool(getattr(factory, "embedding_api_keys", []))

    _provider_cache.update(t=time.time(), v=info)
    return info


def _job_accept(job) -> Dict[str, Any]:
    return {
        "job_id": job.job_id,
        "kind": job.kind,
        "status": job.status.value,
        "message": "任务已提交，请轮询 /api/jobs/{job_id} 获取结果",
    }


def _progress_bridge(ctx: JobContext):
    def _cb(frac: float, msg: str) -> None:
        try:
            ctx.set_progress(frac, msg)
        except Exception:
            pass
    return _cb


# ======================================================================
# 基础端点
# ======================================================================

@app.get("/api/health")
async def health(refresh: bool = False) -> Dict[str, Any]:
    service = get_kg_service()
    return {
        "status": "ok",
        "time": time.time(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "root": str(ROOT_DIR),
        "kgs": service.list_available(),
        **_provider_info(refresh=refresh),
    }


# ======================================================================
# 知识图谱端点
# ======================================================================

@app.get("/api/kgs")
async def list_kgs(include_per_document: bool = False) -> Dict[str, Any]:
    service = get_kg_service()
    return {
        "items": service.list_available(include_per_document=include_per_document),
        "default": service.default_name(),
    }


@app.post("/api/kg/load")
async def load_kg(
    name: str = Query("", description="知识图谱名称"),
    force: bool = Query(False, description="忽略 mtime 检查，强制重新读取"),
) -> Dict[str, Any]:
    service = get_kg_service()
    try:
        loaded = await asyncio.to_thread(service.load, name, force)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"加载失败: {exc}")
    return {
        "name": loaded.name,
        "n_entities": loaded.n_entities,
        "n_binary_relations": loaded.n_binary,
        "n_hyperedges": loaded.n_hyperedges,
        "stats": loaded.stats,
    }


@app.get("/api/kg/stats")
async def kg_stats(kg: str = Query("", description="知识图谱名称")) -> Dict[str, Any]:
    service = get_kg_service()
    try:
        loaded = await asyncio.to_thread(service.load, kg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {
        "name": loaded.name,
        "n_entities": loaded.n_entities,
        "n_binary_relations": loaded.n_binary,
        "n_hyperedges": loaded.n_hyperedges,
        "stats": loaded.stats,
    }


@app.get("/api/kg/entities")
async def kg_entities(
    kg: str = "",
    q: str = "",
    type: str = "",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    sort: str = Query("degree", description="degree | name | confidence | relevance"),
) -> Dict[str, Any]:
    service = get_kg_service()
    try:
        return await asyncio.to_thread(
            service.search_entities, kg, q, type, limit, offset, sort
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/kg/entity")
async def kg_entity(kg: str = "", name: str = Query(..., min_length=1)) -> Dict[str, Any]:
    service = get_kg_service()
    try:
        return await asyncio.to_thread(service.get_entity_detail, kg, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/kg/chunks")
async def kg_chunks(
    kg: str = "",
    kind: str = Query("entity", description="entity | binary | hyperedge"),
    name: str = Query("", description="kind=entity 时按实体名定位"),
    head: str = "",
    relation: str = "",
    tail: str = "",
    entities: str = Query("", description="kind=hyperedge 时用 | 分隔的成员"),
    description: str = "",
    limit: int = Query(6, ge=1, le=20),
) -> Dict[str, Any]:
    """把一条知识单元回溯到原始文本分块（前端「查看原始分块」用）。

    只按 KG 里的字段定位，不信任前端传入的任意路径，避免变成任意文件读取。
    """
    service = get_kg_service()
    try:
        item = await asyncio.to_thread(
            service.locate_item, kg, kind, name, head, relation, tail, entities, description
        )
        if item is None:
            raise HTTPException(status_code=404, detail="KG 中未找到该知识单元")
        loaded = await asyncio.to_thread(service.load, kg)
        return await asyncio.to_thread(service.resolve_chunks, loaded, item, limit)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/kg/graph")
async def kg_graph(
    kg: str = "",
    limit: int = Query(150, ge=5, le=400),
    focus: str = "",
) -> Dict[str, Any]:
    service = get_kg_service()
    try:
        return await asyncio.to_thread(service.graph_sample, kg, limit, focus)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/kg/types")
async def kg_types(kg: str = "") -> Dict[str, Any]:
    service = get_kg_service()
    try:
        loaded = await asyncio.to_thread(service.load, kg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    st = loaded.stats
    return {
        "name": loaded.name,
        "entity_types": st.get("entity_types", {}),
        "relation_types": st.get("relation_types", {}),
    }


@app.post("/api/query-set")
async def api_query_set(req: QuerySetRequest) -> Dict[str, Any]:
    service = get_kg_service()
    try:
        loaded = await asyncio.to_thread(service.load, req.kg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return await asyncio.to_thread(
        _build_query_set, loaded, req.count, req.seed, req.min_degree
    )


def _build_query_set(loaded, count: int, seed: int, min_degree: int) -> Dict[str, Any]:
    import random

    rng = random.Random(seed)
    kg = loaded.interface

    templates = {
        "DISEASE": "What mechanisms link spaceflight exposure to {name}?",
        "PHENOTYPE": "How does microgravity contribute to {name}?",
        "BIOLOGICAL_PROCESS": "Does microgravity alter {name}, and through which pathways?",
        "ANATOMY": "What are the effects of spaceflight on {name}?",
        "PROTEIN": "What role does {name} play in microgravity-induced physiological changes?",
        "GENE": "How is {name} regulated under microgravity conditions?",
        "CELL": "How does simulated microgravity affect {name}?",
        "CHEMICAL_OR_DRUG": "What is the evidence for using {name} to counter spaceflight-induced damage?",
    }

    candidates = []
    for ent in loaded.data.get("knowledge_nodes", []):
        name = (ent.get("name") or "").strip()
        etype = (ent.get("type") or "").upper()
        if not name or etype not in templates:
            continue
        deg = (len(kg.get_relations_from(name)) + len(kg.get_relations_to(name))
               + len(kg.get_hyperedges_with_entity(name)))
        if deg < min_degree:
            continue
        candidates.append({
            "entity": name,
            "type": etype,
            "degree": deg,
            "quality": (ent.get("quality") or {}).get("confidence"),
            "query": templates[etype].format(name=name),
        })

    candidates.sort(key=lambda c: c["degree"], reverse=True)
    head = candidates[: max(count * 4, count)]
    rng.shuffle(head)
    picked = head[:count]

    return {
        "kg": loaded.name,
        "n": len(picked),
        "count_requested": count,
        "min_degree": min_degree,
        "seed": seed,
        "note": "自动生成的是候选问题，建议人工筛选后再用于正式评测。",
        "items": picked,
        "queries": [c["query"] for c in picked],
    }


# ======================================================================
# 假说生成与推理
# ======================================================================

def _make_orchestrator(loaded, req, use_hyperedge: bool = True):
    from agent.reasoning import ReasoningOrchestrator

    factory = get_llm_factory(req.provider)
    if factory is None:
        raise RuntimeError("LLM 不可用：请检查 config/.env 中的 LLM_PROVIDER 与服务地址")

    kg_data = loaded.data
    if not use_hyperedge:
        kg_data = dict(kg_data, hyperedges=[])

    # 机制检索三元组：客户端**没显式传**时传 None，让 config/pipeline.yaml 的
    # reasoning.mechanism_retrieval.* 生效；界面/API 显式传值时以调用方为准。
    _given = getattr(req, "model_fields_set", None) or set()
    mech = getattr(req, "mechanism_retrieval", False)
    mech_calls = getattr(req, "mechanism_retrieval_tool_calls", 8)
    mech_web = getattr(req, "mechanism_retrieval_web_search", True)
    if "mechanism_retrieval" not in _given:
        mech = None
    if "mechanism_retrieval_tool_calls" not in _given:
        mech_calls = None
    if "mechanism_retrieval_web_search" not in _given:
        mech_web = None

    return ReasoningOrchestrator(
        llm_factory=factory,
        kg_data=kg_data,
        max_iterations=req.max_iterations,
        assertion_threshold=req.assertion_threshold,
        external_validation=req.cross_validate,
        internal_verification=getattr(req, "internal_verify", False),
        surprise=getattr(req, "surprise", False),
        surprise_samples=getattr(req, "surprise_samples", 30),
        mechanism_retrieval=mech,
        mechanism_retrieval_tool_calls=mech_calls,
        mechanism_retrieval_web_search=mech_web,
    )


def _summarize_reason_result(loaded, query: str, result: Dict[str, Any]) -> Dict[str, Any]:
    ex = result.get("execution_result", {}) or {}
    cv = result.get("external_validation") or {}
    internal = ex.get("internal_verification") or {}
    return {
        "kg": loaded.name,
        "query": query,
        "result": result,
        "assertion_support_rate": ex.get("assertion_support_rate", 0.0),
        "n_assertions": ex.get("n_assertions", 0),
        "n_supported": ex.get("n_supported", 0),
        "internal_verification": internal,
        "diagnoses": ex.get("diagnoses", []),
        "surprise": result.get("surprise") or {"enabled": False},
        "confidence": ex.get("confidence", 0.0),
        "iterations": (result.get("stats") or {}).get("iterations", 0),
        "elapsed_seconds": (result.get("stats") or {}).get("elapsed_seconds", 0.0),
        "n_binary": len((result.get("hypothesis") or {}).get("binary_relations", [])),
        "n_hyperedge": len((result.get("hypothesis") or {}).get("hyperedges", [])),
        "nl_summary": result.get("summary") or result.get("nl", ""),
        "external_validation": cv,
        "mechanism_retrieval": result.get("mechanism_retrieval") or {"enabled": False},
        # 生成侧开卷度（生成时是否看到过外部证据）——决定外部支持率能否当作独立检验
        "generation_external_access": bool(result.get("generation_external_access")),
        "external_assertion_support_rate": cv.get("external_assertion_support_rate"),
        "external_n_supported": cv.get("n_supported"),
        "external_n_assertions": cv.get("n_assertions"),
    }


@app.post("/api/reason", response_model=JobAccepted)
async def api_reason(req: ReasoningRequest) -> Dict[str, Any]:
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        ctx.set_progress(0.02, "正在加载知识图谱…")
        loaded = await asyncio.to_thread(service.load, req.kg)
        ctx.log(f"知识图谱 {loaded.name}：实体 {loaded.n_entities}，"
                f"二元关系 {loaded.n_binary}，超边 {loaded.n_hyperedges}")

        orch = _make_orchestrator(loaded, req)
        if req.cross_validate:
            # 让请求里的 max_validate_items 真正生效
            orch.validation_agent.max_items = req.max_validate_items
            ctx.log(f"外部断言核验：已启用（每条假说最多核验 "
                    f"{req.max_validate_items} 条断言）")

        ctx.set_progress(0.15, "意图识别 → 假说生成 → 图谱执行 → 迭代…")
        # 直接 await。不要包 asyncio.to_thread(lambda: asyncio.run(...))：
        # 那会在新线程里新建事件循环，破坏 LLMFactory 单例里 asyncio.Lock 的
        # 循环绑定，后续请求会抛 "bound to a different event loop"。
        result = await orch.reason(req.query)
        ctx.set_progress(0.95, "整理结果…")

        payload = _summarize_reason_result(loaded, req.query, result)
        internal = payload.get("internal_verification") or {}
        ctx.log(f"内部断言支持率 {payload['assertion_support_rate']:.1%}"
                f"（{payload['n_supported']}/{payload['n_assertions']}），"
                f"迭代 {payload['iterations']} 轮"
                + (f"；内部核验智能体复核 {internal.get('n_checked_by_agent', 0)} 条"
                   f"（精确命中自动支持 {internal.get('n_auto_exact', 0)} 条）"
                   if internal.get("enabled") else ""))
        if req.cross_validate and payload["external_assertion_support_rate"] is not None:
            ctx.log(f"外部断言核验：支持率={payload['external_assertion_support_rate']:.1%}"
                    f"（{payload['external_n_supported']}/{payload['external_n_assertions']}）")
        return payload

    job = manager.submit("reason", _work, params=req.model_dump())
    return _job_accept(job)


@app.post("/api/reason-batch", response_model=JobAccepted)
async def api_reason_batch(req: ReasoningBatchRequest) -> Dict[str, Any]:
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        loaded = await asyncio.to_thread(service.load, req.kg)
        total = len(req.queries)
        configs = [True, False] if req.compare_hyperedge else [req.use_hyperedge]
        ctx.log(f"共 {total} 个问题；"
                f"{'含/不含超边对比' if req.compare_hyperedge else ('含超边' if req.use_hyperedge else '纯二元关系')}")

        records: List[Dict[str, Any]] = []
        step = 0
        steps_total = total * len(configs)

        for qi, query in enumerate(req.queries):
            for use_hyper in configs:
                step += 1
                label = "含超边" if use_hyper else "不含超边"
                ctx.set_progress(0.02 + 0.94 * (step - 1) / max(1, steps_total),
                                 f"[{step}/{steps_total}] {label}：{query[:50]}")
                try:
                    orch = _make_orchestrator(loaded, req, use_hyperedge=use_hyper)
                    # 同上：直接 await，不要 asyncio.run
                    result = await orch.reason(query)
                    rec = _summarize_reason_result(loaded, query, result)
                except Exception as exc:
                    logger.warning("[Web] 问题失败 %s: %s", query, exc)
                    rec = {
                        "kg": loaded.name, "query": query,
                        "error": f"{type(exc).__name__}: {exc}",
                        "assertion_support_rate": None,
                        "confidence": None, "iterations": None,
                        "external_assertion_support_rate": None,
                    }
                rec["use_hyperedge"] = use_hyper
                rec["query_index"] = qi
                records.append(rec)

        def agg(rows, key):
            vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            return round(sum(vals) / len(vals), 4) if vals else None

        summary: Dict[str, Any] = {"n_queries": total, "n_records": len(records)}
        for name, flag in (("with_hyperedge", True), ("without_hyperedge", False)):
            rows = [r for r in records if r.get("use_hyperedge") is flag]
            if not rows:
                continue
            scored = [r for r in rows if r.get("assertion_support_rate") is not None]
            summary[name] = {
                "n": len(rows),
                "n_succeeded": len(scored),
                "assertion_support_rate_mean": agg(rows, "assertion_support_rate"),
                "confidence_mean": agg(rows, "confidence"),
                "threshold_rate": (
                    round(sum(1 for r in scored
                              if (r.get("assertion_support_rate") or 0) >= req.assertion_threshold)
                          / len(scored), 4) if scored else None
                ),
                "external_assertion_support_rate_mean": agg(
                    rows, "external_assertion_support_rate"
                ),
            }

        out_dir = OUTPUT_DIR / "reason_batches" / ctx.job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "reason_batch.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "records": records}, f,
                      ensure_ascii=False, indent=2)
        ctx.set_progress(1.0, "完成")
        return {"summary": summary, "records": records, "result_file": str(out_path)}

    job = manager.submit("reason_batch", _work, params=req.model_dump())
    return _job_accept(job)


# ======================================================================
# 外部断言核验
# ======================================================================

@app.post("/api/validate")
async def api_validate(req: ValidationRequest) -> Dict[str, Any]:
    """用 ReAct 外部核验智能体核验一条断言能否获得外部知识库支持。"""
    try:
        from agent.validation import ExternalAssertionVerifier
        from agent.validation.assertion import Assertion
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"外部核验模块不可用: {exc}")

    if req.entities:
        assertion = Assertion(
            kind="hyperedge", entities=list(req.entities), description=req.description
        )
    else:
        if not (req.head and req.tail):
            raise HTTPException(
                status_code=400, detail="需要同时提供 head 与 tail，或提供 entities 做超边核验"
            )
        assertion = Assertion(
            kind="binary", head=req.head, relation=req.relation, tail=req.tail
        )

    if not assertion.is_valid:
        raise HTTPException(status_code=400, detail="断言结构不完整（超边至少需要 3 个成员实体）")

    factory = get_llm_factory(None)
    if factory is None:
        raise HTTPException(status_code=500, detail="LLM 不可用：外部核验需要 LLM 骨干")

    try:
        verifier = ExternalAssertionVerifier(
            llm_factory=factory,
            max_iterations=req.max_iterations,
            enable_web_search=req.enable_web_search,
        )
        result = await verifier.verify(assertion)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"核验失败: {exc}")

    return {
        "result": result.to_dict(),
        "sources": [s.name for s in verifier._tools_owner.sources if s.available()],
    }


@app.post("/api/batch-hypotheses", response_model=JobAccepted)
async def api_batch_hypotheses(req: BatchHypothesisRequest) -> Dict[str, Any]:
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        ctx.set_progress(0.01, "正在加载知识图谱…")
        loaded = await asyncio.to_thread(service.load, req.kg)

        from agent.hypothesis_batch import BatchHypothesisPipeline

        # 外部断言核验需要 LLM 骨干；include_llm 只控制开放式假说生成通路
        need_llm = req.include_llm or req.validate_external
        factory = get_llm_factory(req.provider) if need_llm else None
        if req.validate_external and factory is None:
            ctx.log("警告：LLM 不可用，外部断言核验将跳过（排序分中该项按 0 计）")
        out_dir = OUTPUT_DIR / "web_batches" / ctx.job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        pipeline = BatchHypothesisPipeline(
            kg=loaded.interface,
            llm_factory=factory,
        )
        ctx.log(f"范围：关键词={req.keywords}，配额={req.quotas}，描述='{req.scope_text}'")

        result = await pipeline.run(
            target_count=req.count,
            quotas=req.quotas or None,
            keywords=req.keywords or None,
            scope_text=req.scope_text,
            include_llm=req.include_llm,
            llm_count=req.llm_count,
            validate_external=req.validate_external,
            max_validate=req.max_validate,
            out_dir=out_dir,
            prefix=req.prefix,
            title=req.title,
            progress=False,
            progress_cb=_progress_bridge(ctx),
        )
        ctx.log(f"共生成 {result.get('n', 0)} 条假说")
        result["out_dir"] = str(out_dir)
        result["kg"] = loaded.name

        rel = {}
        for k, v in (result.get("files") or {}).items():
            try:
                rel[k] = str(Path(v).relative_to(OUTPUT_DIR)).replace("\\", "/")
            except Exception:
                rel[k] = str(v)
        result["file_links"] = rel
        return result

    job = manager.submit("batch_hypotheses", _work, params=req.model_dump())
    return _job_accept(job)


# ======================================================================
# 联网检索基线
# ======================================================================

@app.post("/api/baseline/web", response_model=JobAccepted)
async def api_baseline_web(req: WebBaselineRequest) -> Dict[str, Any]:
    manager = get_job_manager()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        from agent.baselines import WebSearchAgent

        factory = get_llm_factory(req.provider)
        if factory is None:
            raise RuntimeError("LLM 不可用：联网检索基线需要 LLM 骨干")

        agent = WebSearchAgent(
            llm_factory=factory,
            model=req.model,
            max_iterations=req.max_iterations,
        )
        results = []
        total = len(req.queries)
        for i, q in enumerate(req.queries):
            ctx.set_progress(0.02 + 0.95 * i / max(1, total),
                             f"联网检索 {i + 1}/{total}：{q[:60]}")
            r = await agent.answer(q)
            results.append(r.to_dict())
            ctx.log(f"[{i+1}/{total}] 工具调用 {r.n_tool_calls} 次，"
                    f"耗时 {r.elapsed_seconds}s" + (f"，错误：{r.error}" if r.error else ""))
        ctx.set_progress(1.0, "完成")

        out_dir = OUTPUT_DIR / "web_baseline" / ctx.job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "web_react.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        return {
            "n": len(results),
            "results": results,
            "mean_tool_calls": round(
                sum(r["n_tool_calls"] for r in results) / max(1, len(results)), 2
            ),
            "result_file": str(out_path),
        }

    job = manager.submit("web_baseline", _work, params=req.model_dump())
    return _job_accept(job)


# ======================================================================
# 四方法对比（论文表 6）
# ======================================================================

@app.post("/api/comparison", response_model=JobAccepted)
async def api_comparison(req: ComparisonRequest) -> Dict[str, Any]:
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        import argparse

        import scripts.evaluate_comparison as ec  # type: ignore

        loaded = await asyncio.to_thread(service.load, req.kg)
        out_dir = OUTPUT_DIR / "comparison" / ctx.job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        methods = [m for m in req.methods if m in ("web", "rag", "binary", "hyper")]
        if not methods:
            raise RuntimeError("至少需要选择一种评测方法")

        args = argparse.Namespace(
            queries=None, kg=str(loaded.path),
            methods=methods,
            from_results=None, output=str(out_dir / "comparison.json"),
            provider=req.provider, iterations=req.iterations, threshold=req.threshold,
            top_k=req.top_k, rag_source=req.rag_source,
            web_iterations=req.web_iterations,
            concurrency=req.concurrency,
            verify_iterations=req.verify_iterations,
            no_verify_web=not req.verify_web,
            no_internal_verify=not req.internal_verify,
            mechanism_retrieval=req.mechanism_retrieval,
            mechanism_retrieval_tool_calls=req.mechanism_retrieval_tool_calls,
            no_mechanism_web=not req.mechanism_retrieval_web_search,
            surprise=req.surprise,
            surprise_samples=req.surprise_samples,
            bootstrap=req.bootstrap,
            no_figures=not req.figures,
            verbose=False,
        )

        queries = req.queries
        raw: Dict[str, List[Dict[str, Any]]] = {}
        for i, m in enumerate(methods):
            ctx.set_progress(0.02 + 0.60 * i / len(methods),
                             f"采集方法：{ec.METHOD_LABELS.get(m, m)}")
            if m == "web":
                raw[m] = await ec.collect_web(queries, args)
            elif m == "rag":
                raw[m] = await ec.collect_rag(queries, args)
            elif m == "binary":
                raw[m] = await ec.collect_kg(queries, args, use_hyperedge=False)
            elif m == "hyper":
                raw[m] = await ec.collect_kg(queries, args, use_hyperedge=True)
            ctx.log(f"  {m}: 采集 {len(raw[m])} 条")

        ctx.set_progress(0.68, "正在进行外部断言核验…")
        summary: Dict[str, Any] = {}
        from agent.llm_factory import LLMFactory

        factory = LLMFactory(provider=req.provider) if req.provider else LLMFactory()

        for m, records in raw.items():
            entry: Dict[str, Any] = {"n": len(records)}
            entry["n_assertions"] = sum(len(r.get("assertions") or []) for r in records)
            entry["external"] = await ec.external_support_stats(
                records, factory,
                concurrency=req.concurrency,
                max_iterations=req.verify_iterations,
                enable_web_search=req.verify_web,
            )
            if m in ec.KG_METHODS:
                entry["structural"] = ec.structural_stats(records, req.threshold)
            if req.surprise:
                entry["surprise"] = await ec.surprise_stats(
                    records, factory,
                    samples=req.surprise_samples,
                    concurrency=req.concurrency,
                )
            summary[m] = entry

        # 逐断言的新颖性象限（内部支持 ∧ 外部不支持 = 潜在新发现）
        for m in ec.KG_METHODS:
            if m in summary and summary[m].get("external"):
                summary[m]["novelty_quadrant"] = ec.novelty_quadrant_counts(raw.get(m, []))

        ctx.set_progress(0.85, "正在做分布统计与显著性检验…")
        stats = ec.build_statistics(summary, req.threshold, bootstrap=req.bootstrap)
        stats_path = out_dir / "table6_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2, default=str)

        figures: Dict[str, Dict[str, str]] = {}
        if req.figures:
            ctx.set_progress(0.92, "正在生成论文级图…")
            figures = ec.write_figures(summary, stats, out_dir, req.threshold,
                                      prefix="table6_fig")

        md_path = out_dir / "table6.md"
        csv_path = out_dir / "table6.csv"
        ec.write_table6(summary, md_path, csv_path, threshold=req.threshold, stats=stats)

        with open(out_dir / "comparison.json", "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "raw": raw, "statistics": stats,
                       "figures": figures, "config": req.model_dump()},
                      f, ensure_ascii=False, indent=2, default=str)

        ctx.set_progress(1.0, "完成")
        ctx.log(f"已生成论文表 6（{len(figures)} 组图）")

        # 前端可直接内嵌的相对路径
        figure_links = {
            name: {
                fmt: str(Path(p).relative_to(OUTPUT_DIR)).replace("\\", "/")
                for fmt, p in paths.items()
            }
            for name, paths in figures.items() if paths
        }
        return {
            "kg": loaded.name,
            "n_queries": len(queries),
            "methods": list(raw.keys()),
            "summary": summary,
            "statistics": stats,
            "figures": figure_links,
            "table_md": md_path.read_text(encoding="utf-8"),
            "files": {
                "json": str(out_dir / "comparison.json"),
                "markdown": str(md_path),
                "csv": str(csv_path),
                "stats": str(stats_path),
            },
        }

    job = manager.submit("comparison", _work, params=req.model_dump())
    return _job_accept(job)


# ======================================================================
# 统计与质检（质量分布 / 冲突与重复 / LLM 抽样验证）
#
# 这三块后端能力（scripts/stats_quality.py、stats_conflict.py、stats_dedup.py、
# stats_llm_verify.py）本来就有，只是 web 层一直没接。这里只做**薄包装**：
# 统一走 job、统一把产物落到 output/stats/<job_id>/、统一返回相对路径给前端下载，
# 统计口径一律取 agent.analysis.kg_stats，不在 web 层重算一份。
# ======================================================================

def _rel_to_output(path) -> str:
    """把绝对路径转成前端可直接传给 /api/files/* 的相对路径。"""
    try:
        return str(Path(path).relative_to(OUTPUT_DIR)).replace("\\", "/")
    except Exception:
        return str(path)


def _figure_links(figures: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {
        name: {fmt: _rel_to_output(p) for fmt, p in paths.items()}
        for name, paths in (figures or {}).items() if paths
    }


@app.post("/api/stats/quality", response_model=JobAccepted)
async def api_stats_quality(req: QualityStatsRequest) -> Dict[str, Any]:
    """置信度 / 清晰度 / 相关性 的分布统计 + 小提琴图。"""
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        from agent.analysis import figures as fig_mod
        from agent.analysis import kg_stats

        loaded = await asyncio.to_thread(service.load, req.kg)
        kg = loaded.data
        ctx.log(f"已加载 {loaded.name}："
                f"{len(kg.get('knowledge_nodes') or [])} 实体 / "
                f"{len(kg.get('binary_relations') or [])} 二元关系 / "
                f"{len(kg.get('hyperedges') or [])} 超边")

        ctx.set_progress(0.25, "正在统计三维度指标…")
        counts = kg_stats.structural_counts(kg)
        summary = kg_stats.quality_summary(kg)
        distributions = kg_stats.quality_distributions(kg, bins=req.bins)

        out_dir = OUTPUT_DIR / "stats" / ctx.job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # 明细 CSV（每个指标 × 条目类型一行），方便直接进论文附录
        csv_path = out_dir / "quality_summary.csv"
        csv_lines = ["item_type,metric,n,mean,std,min,median,p25,p75,max"]
        for item_type in kg_stats.ITEM_TYPES:
            for metric in kg_stats.QUALITY_METRICS:
                d = summary[item_type][metric]
                csv_lines.append(",".join([
                    item_type, metric, str(d["n"]),
                    "" if d["mean"] is None else f"{d['mean']:.4f}",
                    "" if d["std"] is None else f"{d['std']:.4f}",
                    "" if d["min"] is None else f"{d['min']:.4f}",
                    "" if d["median"] is None else f"{d['median']:.4f}",
                    "" if d["p25"] is None else f"{d['p25']:.4f}",
                    "" if d["p75"] is None else f"{d['p75']:.4f}",
                    "" if d["max"] is None else f"{d['max']:.4f}",
                ]))
        csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

        figures: Dict[str, Dict[str, str]] = {}
        if req.figures:
            ctx.set_progress(0.6, "正在生成小提琴图…")
            data = kg_stats.quality_figure_input(kg)
            for i, metric in enumerate(kg_stats.QUALITY_METRICS):
                if not any(data[metric].values()):
                    ctx.log(f"{metric}: 无数据，跳过")
                    continue
                ctx.set_progress(0.6 + 0.35 * i / len(kg_stats.QUALITY_METRICS),
                                 f"正在画 {metric}…")
                paths = await asyncio.to_thread(
                    fig_mod.violin_by_method,
                    data[metric],
                    kg_stats.METRIC_LABELS_EN[metric],
                    f"{kg_stats.METRIC_LABELS_EN[metric]} by item type — {loaded.name}",
                    out_dir,
                    f"quality_{metric}",
                    # 用关键字传参：位置参数一多，加减一个就会静默错位。
                    label_map=kg_stats.ITEM_LABELS_EN,
                    show_points=False,   # 观测上千条，散点只会糊成一片
                )
                if paths:
                    figures[metric] = paths

        json_path = out_dir / "quality_stats.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"kg": loaded.name, "counts": counts, "summary": summary,
                       "distributions": distributions, "figures": figures,
                       "config": req.model_dump()},
                      f, ensure_ascii=False, indent=2, default=str)

        ctx.set_progress(1.0, "完成")
        ctx.log(f"已生成 {len(figures)} 张小提琴图")
        return {
            "kg": loaded.name,
            "counts": counts,
            "summary": summary,
            "distributions": distributions,
            "figures": _figure_links(figures),
            "files": {"json": _rel_to_output(json_path), "csv": _rel_to_output(csv_path)},
        }

    job = manager.submit("stats_quality", _work, params=req.model_dump())
    return _job_accept(job)


@app.post("/api/stats/conflict", response_model=JobAccepted)
async def api_stats_conflict(req: ConflictDedupRequest) -> Dict[str, Any]:
    """事后冲突检测 + 重复性检测（跑在同一份 KG 上）。"""
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        import scripts.stats_dedup as sd  # type: ignore
        from agent.analysis import kg_stats

        loaded = await asyncio.to_thread(service.load, req.kg)
        kg = loaded.data
        out_dir = OUTPUT_DIR / "stats" / ctx.job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        counts = kg_stats.structural_counts(kg)
        ctx.log(f"已加载 {loaded.name}：{counts['entity']} 实体 / "
                f"{counts['binary']} 二元关系 / {counts['hyperedge']} 超边")

        # ---- 1. 运行期拦截率（来自 metadata.conflict_stats，无需 LLM）----
        ctx.set_progress(0.1, "读取运行期冲突拦截统计…")
        conflict_stats = (kg.get("metadata") or {}).get("conflict_stats") or {}
        runtime = {
            "binary_candidates": conflict_stats.get("binary_candidates"),
            "binary_discarded": conflict_stats.get("binary_discarded"),
            "binary_interception_rate": conflict_stats.get("binary_interception_rate"),
            "hyperedge_candidates": conflict_stats.get("hyperedge_candidates"),
            "hyperedge_discarded": conflict_stats.get("hyperedge_discarded"),
            "hyperedge_interception_rate": conflict_stats.get("hyperedge_interception_rate"),
        }

        # ---- 2. 重复性检测（去重映射，无需 LLM）----
        ctx.set_progress(0.3, "正在做重复性检测…")
        dedup = await asyncio.to_thread(sd.stats_dedup, kg, None, loaded.path)

        # ---- 3. 事后冲突扫描（可选 LLM 判定）----
        ctx.set_progress(0.5, "正在扫描候选冲突组…")
        conflict: Dict[str, Any] = {}
        try:
            import scripts.stats_conflict as sc  # type: ignore

            # run_analysis 本身是 async（内部要调 LLM 判定），必须 await，
            # 不能丢进 to_thread —— 那样只会拿到一个协程对象。
            conflict = await sc.run_analysis(
                kg,
                loaded.path,
                out_dir,
                bool(req.use_llm),
                None,
                not req.use_llm,
                req.hyperedge_threshold,
            )
            cand = (conflict.get("candidate_groups") or {})
            ctx.log(f"候选组：二元 {cand.get('binary_groups', '—')} / "
                    f"超边 {cand.get('hyperedge_groups', '—')}"
                    f"（LLM 判定：{'开' if req.use_llm else '关'}）")
            # 运行期拦截率优先取 KG metadata；缺失时回退到冲突脚本里算出来的那份
            t4r = conflict.get("runtime_conflict_interception") or {}
            for key, alt in (("binary_interception_rate", "binary_rcr"),
                             ("hyperedge_interception_rate", "hyperedge_rcr")):
                if runtime.get(key) is None and t4r.get(alt) is not None:
                    runtime[key] = t4r[alt]
        except Exception as exc:  # 冲突扫描失败不应让整页崩掉
            logger.exception("conflict analysis failed")
            ctx.log(f"事后冲突扫描失败：{type(exc).__name__}: {exc}")

        payload = {
            "kg": loaded.name,
            "counts": counts,
            "runtime_interception": runtime,
            "dedup": dedup,
            "conflict": conflict,
            "config": req.model_dump(),
        }
        json_path = out_dir / "conflict_dedup.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

        ctx.set_progress(1.0, "完成")
        return {
            **payload,
            "files": {"json": _rel_to_output(json_path)},
        }

    job = manager.submit("stats_conflict", _work, params=req.model_dump())
    return _job_accept(job)


@app.post("/api/stats/verify", response_model=JobAccepted)
async def api_stats_verify(req: LlmVerifyRequest) -> Dict[str, Any]:
    """LLM 抽样验证抽取准确性（论文表 5）。

    判定链路与"内部/外部断言支持率"共用同一个 :class:`ExternalAssertionVerifier`：
    抽样验证与外部支持率都是"在外部证据上判一条断言是否成立"，
    只是输入来自随机抽样而不是推理生成的断言。
    """
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        import scripts.stats_llm_verify as sv  # type: ignore

        loaded = await asyncio.to_thread(service.load, req.kg)
        types = [t for t in req.types if t in ("entity", "binary", "hyperedge")]
        if not types:
            raise RuntimeError("至少要选一种条目类型")
        ctx.log(f"已加载 {loaded.name}；抽验类型：{', '.join(types)}，"
                f"每类 {req.sample} 条，种子 {req.seed}")

        out_dir = OUTPUT_DIR / "stats" / ctx.job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "llm_verify.json"

        ctx.set_progress(0.1, "正在抽样并核验…")
        stats = await sv.stats_llm_verify(
            loaded.data,
            sample_size=req.sample,
            seed=req.seed,
            types=types,
            verbose=False,
            provider=req.provider,
            concurrency=req.concurrency,
            max_iterations=req.max_iterations,
            enable_web_search=req.web_search,
        )

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2, default=str)

        for t in types:
            d = stats.get(t) or {}
            ctx.log(f"[{t}] n={d.get('sample_size')} 正确={d.get('correct')} "
                    f"部分={d.get('partial')} 错误={d.get('incorrect')} "
                    f"未知={d.get('unknown')} 加权正确率={d.get('weighted_correctness')}")

        ctx.set_progress(1.0, "完成")
        return {
            "kg": loaded.name,
            "stats": {t: stats.get(t) for t in types},
            "details": stats.get("detailed_results") or {},
            "files": {"json": _rel_to_output(json_path)},
        }

    job = manager.submit("stats_verify", _work, params=req.model_dump())
    return _job_accept(job)


# ======================================================================
# 基线对比（论文 Table 7：单智能体基线 / KARMA / 本系统）
# ======================================================================

@app.post("/api/baseline/compare", response_model=JobAccepted)
async def api_baseline_compare(req: BaselineCompareRequest) -> Dict[str, Any]:
    """把三种方法的产物汇成一张基线对比表。

    三种产物的字段布局并不统一（实体质量分有的平铺、有的嵌套；KARMA 没有超边、
    且实体质量分是硬编码的占位 0.5），统一处理放在
    ``scripts/baseline_comparison.py``；这里只负责解析路径、跑任务、
    把产物落到 output/ 并把相对路径回给前端。
    """
    manager = get_job_manager()
    service = get_kg_service()

    async def _work(ctx: JobContext) -> Dict[str, Any]:
        import argparse

        import scripts.baseline_comparison as bc  # type: ignore
        from agent.analysis.kg_stats import load_kg

        out_dir = OUTPUT_DIR / "baseline_compare" / ctx.job.job_id

        async def _resolve(label: str, raw: str) -> Path:
            """本系统那一列允许直接填 KG 名；基线产物按仓库根解析路径。"""
            if label == "本系统":
                try:
                    loaded = await asyncio.to_thread(service.load, raw)
                    return Path(loaded.path)
                except Exception:
                    pass
            p = Path(raw)
            return p if p.is_absolute() else (ROOT_DIR / p)

        blocks = []
        for label, raw in (("单智能体基线", req.single_agent),
                           ("KARMA", req.karma),
                           ("本系统", req.ours)):
            if not raw:
                continue
            p = await _resolve(label, raw)
            if not p.exists():
                raise RuntimeError(f"找不到 {label} 的产物：{p}")
            ctx.log(f"{label} ← {p}")
            blocks.append(await asyncio.to_thread(
                bc.summarize_method, label, str(p), load_kg(p)))

        if not blocks:
            raise RuntimeError("至少要给一个方法的产物（单智能体基线 / KARMA / 本系统）")

        if req.verify:
            verify_args = argparse.Namespace(
                sample=req.sample, seed=req.seed, provider=req.provider,
                concurrency=req.concurrency, max_iterations=req.max_iterations,
                web_search=req.web_search,
            )
            for b in blocks:
                ctx.log(f"正在抽样验证 {b['label']}（每类 {req.sample} 条）…")
                await bc.add_accuracy(b, verify_args)

        files = await asyncio.to_thread(
            bc.write_table, blocks, out_dir, "Table 7. 与基线方法的抽取质量对比")
        ctx.set_progress(1.0, "完成")
        ctx.log("基线对比表已生成")

        return {
            "rows": bc.build_rows(blocks),
            "methods": [b["label"] for b in blocks],
            "blocks": blocks,
            "markdown": Path(files["markdown"]).read_text(encoding="utf-8"),
            "files": {k: _rel_to_output(v) for k, v in files.items()},
        }

    job = manager.submit("baseline_compare", _work, params=req.model_dump())
    return _job_accept(job)


# ======================================================================
# 任务管理
# ======================================================================

@app.get("/api/jobs")
async def api_jobs(limit: int = Query(40, ge=1, le=200)) -> Dict[str, Any]:
    return {"items": get_job_manager().list_jobs(limit=limit)}


@app.post("/api/jobs/clear")
async def api_jobs_clear() -> Dict[str, Any]:
    """清空**已结束**的任务记录。

    刻意不做"取消全部正在运行的任务"：那个按钮一旦误点会连带杀掉正在跑的抽取，
    而且和清空列表是两件事，混在一起很容易点错。
    """
    return get_job_manager().clear_finished()


@app.get("/api/jobs/{job_id}")
async def api_job(job_id: str) -> Dict[str, Any]:
    job = get_job_manager().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
async def api_job_cancel(job_id: str) -> Dict[str, Any]:
    ok = get_job_manager().cancel(job_id)
    if not ok:
        raise HTTPException(status_code=400, detail="任务不存在或已结束")
    return {"cancelled": True}


@app.get("/api/jobs/{job_id}/stream")
async def api_job_stream(job_id: str, request: Request) -> StreamingResponse:
    manager = get_job_manager()
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    async def _gen():
        last = None
        while True:
            if await request.is_disconnected():
                break
            payload = {
                "status": job.status.value,
                "progress": round(job.progress, 4),
                "message": job.message,
                "error": job.error,
            }
            blob = json.dumps(payload, ensure_ascii=False)
            if blob != last:
                last = blob
                yield f"data: {blob}\n\n"
            if job.status.value in ("succeeded", "failed", "cancelled"):
                yield ("event: done\ndata: "
                       + json.dumps({"status": job.status.value}, ensure_ascii=False)
                       + "\n\n")
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(_gen(), media_type="text/event-stream")


# ======================================================================
# 产物文件
# ======================================================================

def _safe_resolve(rel: str) -> Path:
    """把相对路径解析到 OUTPUT_DIR 内，阻止路径穿越。

    用 Path.relative_to 而非 str.startswith：后者会把
    OUTPUT_DIR=/x/output 与 rel='../output_evil' 当成"前缀相同"而放行。
    """
    output_root = OUTPUT_DIR.resolve()
    target = (OUTPUT_DIR / rel).resolve()
    try:
        target.relative_to(output_root)
    except ValueError:
        raise HTTPException(status_code=400, detail="非法路径")
    return target


def _mtime_desc(p: Path) -> float:
    """用于目录列表排序；用负的 mtime 实现按时间降序。"""
    try:
        return -p.stat().st_mtime
    except OSError:
        return 0.0


@app.get("/api/files")
async def api_files(rel: str = Query("", description="output/ 下的相对目录")) -> Dict[str, Any]:
    base = _safe_resolve(rel) if rel else OUTPUT_DIR
    if not base.exists():
        raise HTTPException(status_code=404, detail="目录不存在")
    if base.is_file():
        return {"items": [], "path": str(base.relative_to(OUTPUT_DIR))}

    items = []
    for p in sorted(base.iterdir(), key=_mtime_desc):
        try:
            st = p.stat()
        except OSError:
            continue
        items.append({
            "name": p.name,
            "rel": str(p.relative_to(OUTPUT_DIR)).replace("\\", "/"),
            "is_dir": p.is_dir(),
            "size_kb": round(st.st_size / 1024, 1) if p.is_file() else 0,
            "mtime": st.st_mtime,
        })
    return {
        "items": items,
        "path": str(base.relative_to(OUTPUT_DIR)) if base != OUTPUT_DIR else "",
    }


@app.get("/api/files/image")
async def api_image(rel: str = Query(..., description="output/ 下的相对图片路径")):
    """以内联方式返回图片（供 <img> 直接引用；download 端点强制 octet-stream）。"""
    path = _safe_resolve(rel)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="图片不存在")
    suffix = path.suffix.lower()
    media = {
        ".png": "image/png",
        ".svg": "image/svg+xml",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".pdf": "application/pdf",
    }.get(suffix)
    if media is None:
        raise HTTPException(status_code=400, detail=f"不支持的图片类型: {suffix}")
    return FileResponse(path, media_type=media)


@app.get("/api/files/download")
async def api_download(rel: str = Query(..., description="output/ 下的相对文件路径")):
    path = _safe_resolve(rel)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(path, filename=path.name,
                        media_type="application/octet-stream")


@app.get("/api/files/preview")
async def api_preview(
    rel: str = Query(..., description="output/ 下的相对文件路径"),
    max_chars: int = Query(200000, ge=100, le=2_000_000),
):
    path = _safe_resolve(rel)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    suffix = path.suffix.lower()
    if suffix not in (".json", ".csv", ".md", ".txt", ".jsonl"):
        raise HTTPException(status_code=400, detail=f"不支持预览的类型: {suffix}")
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    truncated = len(text) > max_chars
    return {
        "name": path.name,
        "suffix": suffix,
        "size_kb": round(path.stat().st_size / 1024, 1),
        "truncated": truncated,
        "content": text[:max_chars],
    }


@app.get("/api/config")
async def api_config() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    try:
        from agent.validation.external_verifier import (
            EXTRACTION_SYSTEM_PROMPT,
            SUPPORT_SYSTEM_PROMPT,
        )
        out["external_verification"] = {
            "method": "ReAct agent + external knowledge-base tools",
            "metric": "external_assertion_support_rate",
            "judgments": ["supported", "unsupported"],
            "extraction_judgments": ["correct", "partial", "incorrect"],
            "hyperedge_policy": "整体核验，不拆成实体对",
            "support_prompt": SUPPORT_SYSTEM_PROMPT,
            "extraction_prompt": EXTRACTION_SYSTEM_PROMPT,
        }
    except Exception as exc:
        out["external_verification"] = {"error": str(exc)}

    try:
        from agent.validation.sources import build_default_sources
        _KIND_ZH = {
            "ontology": "本体映射",
            "interactions": "结构化相互作用",
            "literature": "文献层",
            "external_kg": "外部知识图谱",
        }
        _SCOPE = {
            "spoke": "基因 / 蛋白 / 药物 / 疾病 / 解剖 / 症状 / 通路",
            "hetionet": "药物–疾病 / 基因–疾病（Hetionet 元边）",
            "monarch": "基因–疾病–表型（Biolink Model）",
            "opentargets": "药物–靶点–疾病",
            "dgidb": "药物–基因相互作用",
            "string": "蛋白–蛋白功能关联",
            "europepmc": "文献共现",
            "bioportal": "本体标识符",
        }
        out["external_sources"] = [
            {
                "name": s.name,
                "kind": s.kind,
                "kind_zh": _KIND_ZH.get(s.kind, s.kind),
                "scope": _SCOPE.get(s.name, ""),
                "available": bool(s.available()),
            }
            for s in build_default_sources()
        ]
    except Exception as exc:
        out["external_sources"] = {"error": str(exc)}

    try:
        from agent.hypothesis_batch.pipeline import RANK_WEIGHTS
        out["batch_rank_weights"] = RANK_WEIGHTS
    except Exception as exc:
        out["batch_rank_weights"] = {"error": str(exc)}

    try:
        from agent.config import PipelineConfig
        cfg = PipelineConfig()
        out["pipeline"] = {
            "high_threshold": cfg.get_nested("agent.chain.evaluator.high_threshold"),
            "medium_threshold": cfg.get_nested("agent.chain.evaluator.medium_threshold"),
            "quality_threshold": cfg.get_nested("quality_scoring.quality_threshold"),
            "chunk_size": cfg.get_nested("chunking.chunk_size"),
            "min_chunk_size": cfg.get_nested("chunking.min_chunk_size"),
            "max_concurrent_chunks": cfg.get_nested("entity_extraction.max_concurrent_chunks"),
            "unmapped_confidence_penalty": cfg.get_nested("normalization.unmapped_confidence_penalty"),
        }
    except Exception as exc:
        out["pipeline"] = {"error": str(exc)}

    return out

@app.get("/api/query-set/generate")
async def api_query_set_get(kg: str = "", count: int = 30, seed: int = 42,
                            min_degree: int = 2) -> Dict[str, Any]:
    return await api_query_set(
        QuerySetRequest(kg=kg, count=count, seed=seed, min_degree=min_degree)
    )


# ======================================================================
# 前端静态资源
# ======================================================================

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _asset_version(path) -> str:
    """按 mtime+size 生成内容版本号，用于静态资源的 cache-busting。"""
    try:
        st = path.stat()
        return f"{int(st.st_mtime):x}{st.st_size:x}"
    except OSError:
        return "0"


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>前端未安装</h1><p>缺少 web/static/index.html</p>",
                            status_code=500)
    html = index_file.read_text(encoding="utf-8")

    # 给 /static/xxx 加上 ?v=<内容版本>。
    # 动机（踩过的坑）：HTML 与 app.js / style.css 是各自独立的 URL，各自缓存。
    # 只靠 etag/last-modified 时，浏览器会按"启发式新鲜度"直接用本地旧副本 ——
    # 结果就是"页面结构是新的，但 app.js / style.css 还是旧的"：按钮存在却不响应、
    # 新加的 CSS 不生效、新加的 pretty() 从来没被调用。带上内容版本号后，
    # 只要文件变了 URL 就变，任何缓存层都拦不住。
    def _bump(m) -> str:
        rel = m.group(1)
        return f'{m.group(0)[:-1]}?v={_asset_version(STATIC_DIR / rel)}"'

    import re as _re
    html = _re.sub(r'/static/([A-Za-z0-9_.\-]+)"', _bump, html)

    return HTMLResponse(html, headers={"Cache-Control": "no-store, must-revalidate"})


@app.middleware("http")
async def _no_store_for_shell(request: Request, call_next):
    """整个控制台都别缓存：它是本地运维用的，不是 CDN 内容。

    没有这个头时，静态资源只有 etag/last-modified，浏览器可以在一段时间内
    完全不问服务器就用旧副本 —— 改完前端刷新看不到变化就是这么来的。
    """
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# ======================================================================
# 全局异常兜底
# ======================================================================

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("[Web] 未处理异常 %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"服务器内部错误: {type(exc).__name__}: {exc}"},
    )


def create_app() -> FastAPI:
    return app


def run(host: str = "127.0.0.1", port: int = 8000, log_level: str = "info") -> None:
    import uvicorn

    setup_logging(verbose=False)
    uvicorn.run(app, host=host, port=port, log_level=log_level)


__all__ = ["app", "create_app", "run"]