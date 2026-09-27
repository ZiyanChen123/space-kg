#!/usr/bin/env python
"""四方法对比评测（论文表 6）。

表 6 的行只有三项：

- **外部断言支持率**：该方法产出的全部断言中，能被外部知识库证据支持的条数占比。
  由独立的 ReAct 外部核验智能体调用外部知识库工具逐条判定（四种方法同口径）。
- **内部断言支持率**：假说自身断言中被本研究构建的知识超图支持的比例。
  仅适用于两种知识图谱方法（联网检索与向量检索不查图）。
- **达标率（内部）**：内部断言支持率不低于阈值的问题占比。同样仅适用于图谱方法。

联网检索与向量检索按要求输出**结构化断言**（与图谱方法对齐），
因此外部断言支持率四方法可比。

    python scripts/evaluate_comparison.py \
        --queries queries.txt --kg data/final/kg_global_Q8.json \
        --methods web rag binary hyper \
        --provider local --output output/table6_comparison.json
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from agent.logging_utils import print_header, print_info, setup_logging  # noqa: E402
from agent.analysis import kg_stats  # noqa: E402
from agent.validation.protocol import (  # noqa: E402
    DEFAULT_ENABLE_WEB_SEARCH,
    DEFAULT_VERIFY_ITERATIONS,
)

METHOD_LABELS = {
    "web": "联网检索",
    "rag": "向量检索",
    "binary": "纯二元关系",
    "hyper": "完整超图",
}
KG_METHODS = {"binary", "hyper"}


def load_queries(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_kg(path: Path) -> Dict[str, Any]:
    """读 KG 并**裁剪**成三类条目数组。

    读取本身复用 ``agent.analysis.kg_stats.load_kg``（唯一实现）；
    这里的裁剪是本脚本特有的（后面的 collect_kg 会把它写成临时 KG），不是统计口径。
    """
    data = kg_stats.load_kg(path)
    return {key: data.get(key, []) for key in kg_stats.ITEM_TYPES.values()}


async def collect_web(queries: List[str], args) -> List[Dict[str, Any]]:
    from agent.baselines import WebSearchAgent
    from agent.llm_factory import LLMFactory

    factory = LLMFactory(provider=args.provider) if args.provider else LLMFactory()
    agent = WebSearchAgent(llm_factory=factory, max_iterations=args.web_iterations)

    out = []
    for i, q in enumerate(queries):
        print(f"  [联网检索 {i+1}/{len(queries)}] {q}")
        r = await agent.answer(q)
        out.append({
            "query": q,
            "answer": r.answer,
            "entities": r.entities,
            "assertions": r.assertions,
            "n_tool_calls": r.n_tool_calls,
            "elapsed_seconds": r.elapsed_seconds,
            "error": r.error,
        })
    return out


async def collect_rag(queries: List[str], args) -> List[Dict[str, Any]]:
    from reasoning_cli import SimpleRAG
    from agent.llm_factory import LLMFactory

    factory = LLMFactory(provider=args.provider) if args.provider else LLMFactory()
    rag = SimpleRAG(factory, top_k=args.top_k, source=args.rag_source)
    rag._build_index()

    out = []
    for i, q in enumerate(queries):
        print(f"  [向量检索 {i+1}/{len(queries)}] {q}")
        res = await rag.answer(q)
        contexts = res.get("contexts") or []
        out.append({
            "query": q,
            "answer": res.get("answer", ""),
            "entities": [],
            "assertions": res.get("assertions") or [],
            "n_contexts": len(contexts),
            "top_score": max((c.get("score", 0.0) for c in contexts), default=0.0),
            "error": res.get("error"),
        })
    return out


async def collect_kg(queries: List[str], args, use_hyperedge: bool) -> List[Dict[str, Any]]:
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
        dir=str(out_dir), prefix="_tmp_kg_eval_", suffix=".json",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(kg_data, f, ensure_ascii=False)

        exp = ReasoningExperiment(
            kg_path=tmp_path,
            max_iterations=args.iterations,
            assertion_threshold=args.threshold,
            cross_validate=False,
            provider=args.provider,
            internal_verify=not args.no_internal_verify,
            internal_concurrency=args.concurrency,
            mechanism_retrieval=args.mechanism_retrieval,
            mechanism_retrieval_tool_calls=args.mechanism_retrieval_tool_calls,
            mechanism_retrieval_web_search=(
                None if args.no_mechanism_web is None else not args.no_mechanism_web
            ),
        )

        label = "完整超图" if use_hyperedge else "纯二元关系"
        out = []
        for i, q in enumerate(queries):
            print(f"  [{label} {i+1}/{len(queries)}] {q}")
            r = await exp.run_single(q, use_hyperedge=use_hyperedge)
            hypothesis = r.get("hypothesis") or {}
            exec_like = {
                "supported_assertions": r.get("supported_assertions") or [],
                "unsupported_assertions": r.get("unsupported_assertions") or [],
            }
            out.append({
                "query": q,
                "answer": r.get("nl_summary", ""),
                "entities": r.get("matched_entities", []),
                "assertions": [a.to_dict() for a in assertions_from_hypothesis(hypothesis)],
                "assertion_support_rate": r.get("assertion_support_rate"),
                "n_assertions": r.get("n_assertions"),
                "n_supported": r.get("n_supported"),
                "internal_verification": r.get("internal_verification") or {},
                "mechanism_retrieval": r.get("mechanism_retrieval") or {"enabled": False},
                # 生成侧开卷度（逐问题记录）：开了机制检索时，外部断言支持率
                # 不再是独立检验，表 6 必须按这个标志分开报或明确注明
                "generation_external_access": bool(r.get("generation_external_access")),
                "diagnoses": r.get("diagnoses") or [],
                "supported_assertions": exec_like["supported_assertions"],
                "unsupported_assertions": exec_like["unsupported_assertions"],
                "confidence": r.get("confidence"),
                "iterations": r.get("iterations"),
                "elapsed_seconds": r.get("elapsed_seconds"),
                "hypothesis": hypothesis,
                "nl_summary": r.get("nl_summary"),
            })
        return out
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


# ======================================================================
# 外部断言支持率：ReAct 核验智能体
# ======================================================================

async def external_support_stats(
    records: List[Dict[str, Any]],
    factory,
    concurrency: int = 3,
    max_iterations: int = DEFAULT_VERIFY_ITERATIONS,
    enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH,
) -> Dict[str, Any]:
    """对某方法产出的全部断言做外部核验，返回外部断言支持率。

    口径：先算每个问题「被外部证据支持的断言数 / 该问题断言总数」，
    再对问题集取平均；同时给出合并口径（全部断言一起算）。
    """
    from agent.validation.assertion import normalize_sequence
    from agent.validation.external_verifier import ExternalAssertionVerifier

    verifier = ExternalAssertionVerifier(
        llm_factory=factory,
        max_iterations=max_iterations,
        enable_web_search=enable_web_search,
    )

    per_query: List[Dict[str, Any]] = []
    all_verifications = []
    for rec in records:
        assertions = normalize_sequence(rec.get("assertions") or [])
        if not assertions:
            per_query.append({"query": rec["query"], "n": 0, "rate": None})
            continue
        results = await verifier.verify_many(assertions, concurrency=concurrency, progress=False)
        all_verifications.extend(results)
        n_sup = sum(1 for v in results if v.supported)
        per_query.append({
            "query": rec["query"],
            "n": len(results),
            "n_supported": n_sup,
            "rate": round(n_sup / len(results), 4),
            "items": [v.to_dict() for v in results],
        })

    rates = [p["rate"] for p in per_query if p["rate"] is not None]
    n_total = len(all_verifications)
    n_sup_total = sum(1 for v in all_verifications if v.supported)

    return {
        "n_queries_with_assertions": len(rates),
        "n_assertions": n_total,
        "n_supported": n_sup_total,
        "external_assertion_support_rate": round(mean(rates), 4) if rates else None,
        "external_assertion_support_rate_std": round(pstdev(rates), 4) if len(rates) > 1 else None,
        "external_assertion_support_rate_pooled": (
            round(n_sup_total / n_total, 4) if n_total else None
        ),
        "per_query": per_query,
    }


# ======================================================================
# 内部指标
# ======================================================================

def structural_stats(records: List[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    """内部断言支持率：均值/标准差 + **逐问题取值**（供分布图与检验使用）。

    同时统计**生成侧开卷度**（有几个问题的生成阶段看到过外部证据）。
    这不是效果指标，而是**效度前提**：开卷生成之后，外部断言支持率就不再是对
    生成的独立检验，表 6 必须知道这一栏里有多少比例是开卷的。
    """
    rates = [r["assertion_support_rate"] for r in records
             if r.get("assertion_support_rate") is not None]
    n_open = sum(1 for r in records if r.get("generation_external_access"))
    open_access = {
        "n_questions_with_generation_access": n_open,
        "generation_access_rate": round(n_open / len(records), 4) if records else None,
        "note": ("生成阶段使用了外部检索：外部断言支持率**不是**对生成的独立检验，"
                 "报告时须按该标志分开统计或明确注明"),
    }
    if not rates:
        return {
            "internal_assertion_support_rate": None,
            "internal_assertion_support_rate_std": None,
            "threshold_rate": None,
            "values": [],
            "n_questions": 0,
            **open_access,
        }
    return {
        "internal_assertion_support_rate": round(mean(rates), 4),
        "internal_assertion_support_rate_std": round(pstdev(rates), 4) if len(rates) > 1 else 0.0,
        "threshold_rate": round(sum(1 for c in rates if c >= threshold) / len(rates), 4),
        "threshold_successes": sum(1 for c in rates if c >= threshold),
        "values": [round(v, 6) for v in rates],
        "n_questions": len(rates),
        **open_access,
        "n_agent_checked": sum(int((r.get("internal_verification") or {}).get("n_checked_by_agent") or 0)
                               for r in records),
        "n_auto_exact": sum(int((r.get("internal_verification") or {}).get("n_auto_exact") or 0)
                            for r in records),
    }


def novelty_quadrant_counts(
    records: List[Dict[str, Any]],
) -> Dict[str, int]:
    """按「内部支持 × 外部支持」把断言分到四个象限。

    这是对**新颖性**的直接刻画：内部支持而外部不支持 = 潜在新发现。
    只有同时拿到内部与外部判定时才有意义（因此仅适用于图谱方法）。
    """
    from agent.validation.bayesian_surprise import novelty_quadrant

    counts: Dict[str, int] = {
        "potential_novel": 0, "known": 0, "externally_only": 0, "unsupported": 0,
    }
    for rec in records:
        internal_ok = {
            (s.get("statement") or ""): True
            for s in (rec.get("supported_assertions") or [])
        }
        external = {
            (it.get("statement") or ""): bool(it.get("supported"))
            for it in ((rec.get("external") or {}).get("items") or [])
        }
        for item in ((rec.get("external") or {}).get("items") or []):
            stmt = item.get("statement") or ""
            if not stmt:
                continue
            counts[novelty_quadrant(bool(internal_ok.get(stmt)), external.get(stmt, False))] += 1
    return counts


# ======================================================================
# 贝叶斯惊奇度（可选）
# ======================================================================

async def surprise_stats(
    records: List[Dict[str, Any]],
    factory,
    samples: int = 30,
    concurrency: int = 2,
    max_assertions_per_query: int = 6,
) -> Dict[str, Any]:
    """对每条断言计算「内部证据」与「外部证据」各自的贝叶斯惊奇度。

    口径见 :mod:`agent.validation.bayesian_surprise`：先验 = 只看断言的 LLM 信念，
    后验 = 看到验证者证据后的信念；主指标为按理论上界归一化的均值变化 Δμ，
    KL 作为 v1.0 对照字段。

    返回里同时给两种粒度：

    - ``internal_surprise`` / ``external_surprise``：逐**断言**的聚合（均值、标准差、
      分布、方向构成），供画分布图用；
    - ``per_query``：逐**问题**的均值（同一问题下该侧所有断言的平均），供表 6 的
      配对检验用 —— 与外部/内部断言支持率保持同一观测单位，否则 Wilcoxon 的
      配对前提不成立（同一问题的断言不独立）。

    某一侧没有断言时（例如联网检索/向量检索没有内部核验），该问题记 ``None``，
    汇总时按 N/A 处理，而不是当成 0 —— 把"没测"算成 0 会系统性拉低均值。
    """
    from agent.validation.bayesian_surprise import (
        BayesianSurpriseScorer, build_surprise_items,
    )

    # batch=False：逐轮采样。批处理（一次要 n 个判断）会把分布压成一个点，
    # k/n 退化成 0 或 1，先验/后验的均值与浓度都会被篡改 —— 详见
    # BayesianSurpriseScorer 的文档。要省成本应调小 samples 或减少断言数。
    scorer = BayesianSurpriseScorer(llm_factory=factory, samples=samples, batch=False)

    tagged: List[Dict[str, Any]] = []          # {"q": 问题序号, "src": 侧, "r": 结果}
    per_query: Dict[str, List[Optional[float]]] = {"internal": [], "external": []}
    for key in ("internal", "external"):
        per_query[key] = [None] * len(records)

    for qi, rec in enumerate(records):
        built = build_surprise_items(
            supported_assertions=rec.get("supported_assertions") or [],
            unsupported_assertions=rec.get("unsupported_assertions") or [],
            external_items=(rec.get("external") or {}).get("items") or [],
            query=rec.get("query", ""),
            max_assertions=max_assertions_per_query,
        )
        for key in ("internal", "external"):
            group = built.get(key) or []
            if not group:
                continue
            results = await scorer.score_many(group, concurrency=concurrency)
            for r in results:
                tagged.append({"q": qi, "src": key, "r": r})
            vals = [r.normalized_surprise for r in results]
            if vals:
                per_query[key][qi] = round(sum(vals) / len(vals), 6)

    out: Dict[str, Any] = {"samples": samples, "per_query": per_query}
    for key in ("internal", "external"):
        label = f"{key}_surprise"
        group = [t["r"] for t in tagged if t["src"] == key]
        if not group:
            out[label] = {
                "n": 0,
                "mean_normalized_surprise": None,
                "note": f"没有可用的{key}核验结果（该侧核验未启用，或没有产生证据）",
            }
            continue
        agg = dict((BayesianSurpriseScorer.summarize(group).get("overall") or {}))
        agg["items"] = [r.to_dict() for r in group][:40]
        out[label] = agg
    return out



# ======================================================================
# 分布统计 + 论文级图
# ======================================================================

def build_statistics(summary: Dict[str, Any], threshold: float,
                     bootstrap: int = 2000) -> Dict[str, Any]:
    """把各方法的逐问题取值汇总成带置信区间与配对检验的统计结果。"""
    from agent.analysis import summarize_metric, summarize_proportion

    methods = [m for m in ("web", "rag", "binary", "hyper") if m in summary]

    external_values = {
        m: [p["rate"] for p in ((summary[m].get("external") or {}).get("per_query") or [])
            if p.get("rate") is not None]
        for m in methods
    }
    internal_values = {
        m: (summary[m].get("structural") or {}).get("values") or []
        for m in methods if (summary[m].get("structural") or {}).get("values")
    }

    stats: Dict[str, Any] = {
        "threshold": threshold,
        "external_assertion_support_rate": summarize_metric(external_values, bootstrap=bootstrap),
        "method_order": methods,
    }
    if internal_values:
        stats["internal_assertion_support_rate"] = summarize_metric(
            internal_values, bootstrap=bootstrap
        )
        stats["threshold_rate"] = {
            m: summarize_proportion(
                int(summary[m]["structural"].get("threshold_successes") or 0),
                int(summary[m]["structural"].get("n_questions") or 0),
            )
            for m in internal_values
        }
    quadrants = {m: summary[m].get("novelty_quadrant") for m in methods
                 if summary[m].get("novelty_quadrant")}
    if quadrants:
        stats["novelty_quadrant"] = quadrants

    # 贝叶斯惊奇度（内 / 外证据各一项）。观测单位取"每个问题一个值"，
    # 与上面几个指标一致；某方法某一侧没测（例如 web/rag 没有内部核验）的
    # 问题会被剔除，而不是当 0 计入。
    for key, stats_key in (("external", "external_surprise"),
                           ("internal", "internal_surprise")):
        values = {}
        for m in methods:
            s = (summary[m].get("surprise") or {}).get("per_query") or {}
            vals = [v for v in (s.get(key) or []) if v is not None]
            if vals:
                values[m] = vals
        if values:
            stats[stats_key] = summarize_metric(values, bootstrap=bootstrap)
            stats[stats_key]["evidence_source"] = key
    return stats


def write_figures(summary: Dict[str, Any], stats: Dict[str, Any],
                  out_dir: Path, threshold: float,
                  prefix: str = "table6") -> Dict[str, Dict[str, str]]:
    """生成论文级图（SVG/PDF/PNG）。"""
    from agent.analysis import (
        bar_with_ci, metrics_grid, quadrant_stacked_bar, surprise_by_source,
    )

    out_dir = Path(out_dir)
    figures: Dict[str, Dict[str, str]] = {}
    methods = [m for m in ("web", "rag", "binary", "hyper") if m in summary]

    # 图 1：外部 + 内部断言支持率分布
    ext_values = {
        m: [p["rate"] for p in ((summary[m].get("external") or {}).get("per_query") or [])
            if p.get("rate") is not None]
        for m in methods
    }
    int_values = {
        m: (summary[m].get("structural") or {}).get("values") or []
        for m in methods if (summary[m].get("structural") or {}).get("values")
    }
    panels = [{"title": "External assertion support rate", "ylabel": "rate",
               "values": ext_values, "ylim": (0, 1.05)}]
    if int_values:
        panels.append({"title": "Internal assertion support rate", "ylabel": "rate",
                       "values": int_values, "ylim": (0, 1.05)})
    figures["support_rate_distribution"] = metrics_grid(
        panels, out_dir, f"{prefix}_support_rate", ncols=len(panels)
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
            by_method, f"Attainment rate (internal ≥ {threshold})",
            "Threshold attainment", out_dir, f"{prefix}_threshold_rate",
        )

    # 图 3：新颖性象限
    if stats.get("novelty_quadrant"):
        figures["novelty_quadrant"] = quadrant_stacked_bar(
            stats["novelty_quadrant"], "Novelty quadrant of assertions",
            out_dir, f"{prefix}_novelty_quadrant",
        )

    # 图 4：惊奇度分布（如启用）
    surprise_values: Dict[str, List[float]] = {}
    for key, label in (("internal_surprise", "Internal evidence"),
                       ("external_surprise", "External evidence")):
        for m in methods:
            dist = ((summary[m].get("surprise") or {}).get(key) or {}).get("distribution")
            if dist:
                surprise_values[f"{m}:{label}"] = dist
    if surprise_values:
        figures["surprise_distribution"] = surprise_by_source(
            surprise_values, "Bayesian surprise by evidence source",
            out_dir, f"{prefix}_surprise",
        )
    return figures


# ======================================================================
# 表 6
# ======================================================================

def write_table6(summary: Dict[str, Any], md_path: Path, csv_path: Path,
                 threshold: float = 0.6,
                 stats: Optional[Dict[str, Any]] = None) -> None:
    order = ["web", "rag", "binary", "hyper"]
    methods = [m for m in order if m in summary]

    rows: List[List[str]] = []
    header = ["指标"] + [METHOD_LABELS.get(m, m) for m in methods]

    def row(label, fn, fmt="{:.3f}"):
        vals = []
        for m in methods:
            v = fn(summary[m])
            vals.append("N/A" if v is None else (fmt.format(v) if isinstance(v, (int, float)) else str(v)))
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
        rows.append(row_stat("外部断言支持率 (mean ± SD)",
                             "external_assertion_support_rate", "mean_std"))
        rows.append(row_stat("　外部断言支持率 95% CI",
                             "external_assertion_support_rate", "mean_ci"))
        rows.append(row_stat("内部断言支持率 (mean ± SD)",
                             "internal_assertion_support_rate", "mean_std"))
        rows.append(row_stat("　内部断言支持率 95% CI",
                             "internal_assertion_support_rate", "mean_ci"))
        thr = stats.get("threshold_rate") or {}
        out = [f"达标率(内部≥{threshold}) [Wilson 95% CI]"]
        for m in methods:
            s = thr.get(m)
            out.append("N/A" if not s or s.get("rate") is None
                       else f"{s['rate']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]")
        rows.append(out)

        # 贝叶斯惊奇度：内 / 外证据各一行。取值 0–1，越高表示证据把信念推得越远。
        # 没有该侧核验的方法（联网检索、向量检索没有内部核验）自然落成 N/A。
        if stats.get("external_surprise"):
            rows.append(row_stat("贝叶斯惊奇度（外部证据）(mean ± SD)",
                                 "external_surprise", "mean_std"))
            rows.append(row_stat("　贝叶斯惊奇度（外部证据）95% CI",
                                 "external_surprise", "mean_ci"))
        if stats.get("internal_surprise"):
            rows.append(row_stat("贝叶斯惊奇度（内部证据）(mean ± SD)",
                                 "internal_surprise", "mean_std"))
            rows.append(row_stat("　贝叶斯惊奇度（内部证据）95% CI",
                                 "internal_surprise", "mean_ci"))

        comparisons = (stats.get("external_assertion_support_rate") or {}).get("comparisons") or []
        if comparisons:
            rows.append([""] * len(header))
            rows.append(["方法间配对检验（Wilcoxon，Holm 校正）"] + [""] * (len(header) - 1))
            for c in comparisons:
                a = METHOD_LABELS.get(c["method_a"], c["method_a"])
                b = METHOD_LABELS.get(c["method_b"], c["method_b"])
                p = c.get("p_value_holm")
                mark = "显著" if c.get("significant_after_holm") else "不显著"
                rows.append([
                    f"　{a} vs {b}",
                    f"Δ={c.get('mean_diff')}",
                    f"p_holm={p if p is not None else 'NA'} ({mark})",
                    f"Cliff's δ={c.get('cliffs_delta')}",
                ] + [""] * max(0, len(header) - 4))
    else:
        rows.append(row("外部断言支持率",
                        lambda s: (s.get("external") or {}).get("external_assertion_support_rate")))
        rows.append(row("内部断言支持率",
                        lambda s: (s.get("structural") or {}).get("internal_assertion_support_rate")))
        rows.append(row(f"达标率(内部≥{threshold})",
                        lambda s: (s.get("structural") or {}).get("threshold_rate")))

    md = ["# Table 6. 假说推理性能对比", ""]
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md.append("| " + " | ".join(r) + " |")
    md.append("")
    md.append("说明：外部断言支持率由独立的 ReAct 核验智能体调用外部知识库工具"
              "（BioPortal / Open Targets / DGIdb / STRING / Europe PMC / 外部知识图谱 / 联网）"
              "逐条判定后计算，四种方法同口径；超边整体作为一条断言核验，不拆成实体对。")
    md.append("内部断言支持率由内部核验智能体（知识超图 + 原文分块）逐条判定："
              "精确命中的二元关系直接算支持，其余二元断言与全部超边由智能体复核。")
    md.append("内部指标依赖知识超图执行，仅适用于两种知识图谱方法，对联网检索与向量检索记为 N/A。")
    md.append("± 为标准差；方括号为 95% 置信区间（均值用 bootstrap，达标率用 Wilson 区间）；"
              "方法间比较为同一问题集上的配对 Wilcoxon 符号秩检验，p 值经 Holm–Bonferroni 校正，"
              "效应量为 Cliff's δ。")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    print("\n" + "\n".join(md))


# ======================================================================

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
        print_info(f"问题数: {len(queries)}；方法: {args.methods}")
        raw: Dict[str, List[Dict[str, Any]]] = {}
        for m in args.methods:
            print_header(f"采集方法：{METHOD_LABELS.get(m, m)}")
            if m == "web":
                raw[m] = await collect_web(queries, args)
            elif m == "rag":
                raw[m] = await collect_rag(queries, args)
            elif m == "binary":
                raw[m] = await collect_kg(queries, args, use_hyperedge=False)
            elif m == "hyper":
                raw[m] = await collect_kg(queries, args, use_hyperedge=True)
            else:
                print(f"  [WARN] 未知方法 {m}，跳过")
        raw_path = output_path.with_name(output_path.stem + "_raw.json")
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
        print_info(f"原始输出已保存: {raw_path}")

    from agent.llm_factory import LLMFactory
    factory = LLMFactory(provider=args.provider) if args.provider else LLMFactory()

    summary: Dict[str, Any] = {}
    for method, records in raw.items():
        print_header(f"评估方法：{METHOD_LABELS.get(method, method)}（{len(records)} 条）")
        entry: Dict[str, Any] = {"n": len(records)}

        n_assertions = sum(len(r.get("assertions") or []) for r in records)
        entry["n_assertions"] = n_assertions

        print_info("  外部断言核验（ReAct 智能体 + 外部知识库工具 + 联网检索）…")
        entry["external"] = await external_support_stats(
            records, factory,
            concurrency=args.concurrency,
            max_iterations=args.verify_iterations,
            enable_web_search=not args.no_verify_web,
        )
        print_info(f"    外部断言支持率: "
                   f"{entry['external']['external_assertion_support_rate']}")

        if method in KG_METHODS:
            entry["structural"] = structural_stats(records, args.threshold)
            print_info(f"    内部断言支持率: "
                       f"{entry['structural']['internal_assertion_support_rate']}，"
                       f"达标率: {entry['structural']['threshold_rate']}")

        if args.surprise:
            print_info("  贝叶斯惊奇度（内部/外部证据各算一个）…")
            entry["surprise"] = await surprise_stats(
                records, factory,
                samples=args.surprise_samples,
                concurrency=args.concurrency,
            )

        summary[method] = entry
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "config": vars(args)}, f,
                      ensure_ascii=False, indent=2, default=str)

    # 逐断言的新颖性象限（需要内部 + 外部判定同时存在）
    for method in KG_METHODS:
        if method in summary and summary[method].get("external"):
            summary[method]["novelty_quadrant"] = novelty_quadrant_counts(raw.get(method, []))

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
        figures = write_figures(summary, stats, output_path.parent,
                                args.threshold, prefix=output_path.stem + "_fig")
        for name, paths in figures.items():
            if paths:
                print_info(f"  {name}: {', '.join(Path(p).name for p in paths.values())}")

    if figures:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "config": vars(args), "statistics": stats,
                       "figures": figures}, f,
                      ensure_ascii=False, indent=2, default=str)

    print_info(f"对比结果: {output_path}")
    print_info(f"论文表格(MD): {md_path}")
    print_info(f"论文表格(CSV): {csv_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="四方法对比评测（论文表 6）")
    p.add_argument("--queries", "-Q", help="问题文件（每行一个）")
    p.add_argument("--kg", "-k", default="data/final/kg_global_Q8.json", help="知识图谱路径")
    p.add_argument("--methods", nargs="+", default=["web", "rag", "binary", "hyper"],
                   choices=["web", "rag", "binary", "hyper"], help="要评测的方法")
    p.add_argument("--from-results", help="从已有的 *_raw.json 加载，跳过采集")
    p.add_argument("--output", "-o", default="output/table6_comparison.json", help="输出路径")
    p.add_argument("--provider", default=None, help="LLM 提供商: local/icompify/siliconflow")
    p.add_argument("--iterations", "-i", type=int, default=3, help="KG 推理最大迭代轮次")
    p.add_argument("--threshold", "-t", type=float, default=0.6,
                   help="内部断言支持率达标阈值（默认 0.6）")
    p.add_argument("--top-k", type=int, default=5, help="RAG 检索条数")
    p.add_argument("--rag-source", choices=["auto", "summary", "chunk"], default="auto",
                   help="RAG 语料来源")
    p.add_argument("--web-iterations", type=int, default=8, help="ReAct 最大迭代轮次")
    p.add_argument("--concurrency", type=int, default=3, help="外部核验并发")
    p.add_argument("--no-internal-verify", action="store_true",
                   help="关闭内部核验智能体（退回旧的布尔匹配口径；默认启用）")
    p.add_argument("--surprise", action="store_true",
                   help="额外计算贝叶斯惊奇度（内部证据与外部证据各一个）")
    p.add_argument("--surprise-samples", type=int, default=30,
                   help="惊奇度先验/后验**各**采样次数 n。默认 5；AutoDiscovery 主实验用 30。"
                        "真实成本是每个断言 2n 次 LLM 调用（采样必须逐轮发起，不能合并成一次调用）")
    p.add_argument("--bootstrap", type=int, default=2000,
                   help="bootstrap 置信区间重采样次数（默认 2000）")
    p.add_argument("--no-figures", action="store_true",
                   help="不生成论文级图（默认生成 SVG/PDF/PNG）")
    p.add_argument("--verify-iterations", type=int, default=DEFAULT_VERIFY_ITERATIONS,
                   help="外部核验 ReAct 最大轮次（默认 20；轮次越多检索越充分，耗时也越长）")
    p.add_argument("--no-verify-web", action="store_true",
                   help="外部核验禁用通用联网检索；默认启用，用于补充数据库未收录的证据")
    p.add_argument("--mechanism-retrieval", dest="mechanism_retrieval",
                   action="store_true", default=None,
                   help="KG 推理生成假说前先做一轮机制证据检索（与外部核验同一套工具），"
                        "把分子机制材料注入生成提示词。不传时取 config/pipeline.yaml")
    p.add_argument("--no-mechanism-retrieval", dest="mechanism_retrieval",
                   action="store_false", default=None,
                   help="关闭机制证据检索（表 6 的历史闭合口径对照臂）")
    p.add_argument("--mechanism-retrieval-tool-calls", type=int, default=None,
                   help="机制检索工具调用次数上限（默认取配置，8）")
    p.add_argument("--no-mechanism-web", action="store_true", default=None,
                   help="机制检索禁用通用联网检索（只用图谱与文献）")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    setup_logging(verbose=args.verbose)
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("\n中断")
        return 1


if __name__ == "__main__":
    sys.exit(main())
