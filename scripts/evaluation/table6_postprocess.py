#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Table 6 后处理：外部审计 + 方法间 pairwise 四维度胜率。

对已采集的 Table 6 原始记录（``conc_check_raw.json``）做两类补充评测：

1. ``external-audit``：用外部 DeepSeek 端点重新执行 ``TrajectoryAuditor``，
   得到独立审计的断言支持率与依据来源分布，可与本地审计器结果对照。
2. ``pairwise``：在四个维度（Comprehensiveness / Diversity / Empowerment / Overall）
   上对所有方法两两比较，输出 pairwise 胜率矩阵。

用法::

    python scripts/evaluation/table6_postprocess.py external-audit \
        --input output/table6/conc_check_raw.json \
        --output output/table6/external_audit.json \
        --model deepseek-ai/DeepSeek-V4-Flash \
        --base-url https://api.siliconflow.cn/v1 \
        --api-key $SILICONFLOW_API_KEY \
        --concurrency 16

    python scripts/evaluation/table6_postprocess.py pairwise \
        --input output/table6/conc_check_raw.json \
        --output output/table6/pairwise_winrate.json \
        --model deepseek-ai/DeepSeek-V4-Flash \
        --base-url https://api.siliconflow.cn/v1 \
        --api-key $SILICONFLOW_API_KEY \
        --concurrency 16

环境：
- 默认从 ``config/.env`` 读取 ``SILICONFLOW_BASE_URL`` / ``SILICONFLOW_API_KEY`` / ``SILICONFLOW_MODEL``。
- 命令行参数优先级高于环境变量。
- 必须使用 ``langgraph_env`` 运行。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# 把项目根目录加入路径，方便 import agent.*
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.llm_factory import LLMFactory, LLMEndpoint
from agent.reasoning.json_utils import extract_json_object
from agent.reasoning.trajectory_audit import TrajectoryAuditor

METHOD_ORDER = ["none", "rag", "lightrag", "binary", "hyper", "web"]
METHOD_LABELS = {
    "none": "无检索",
    "rag": "本地向量检索",
    "lightrag": "LightRAG",
    "binary": "纯二元关系",
    "hyper": "完整超图",
    "web": "联网检索",
}

PAIRWISE_DIMENSIONS = [
    (
        "Comprehensiveness",
        "Thoroughness and completeness: does the answer cover all relevant aspects and details of the question?",
    ),
    (
        "Diversity",
        "Variety and richness: does the answer offer multiple mechanisms, entities, or perspectives?",
    ),
    (
        "Empowerment",
        "Usefulness for reasoning: does the answer help the reader understand the topic and draw informed conclusions?",
    ),
    ("Overall", "Cumulative quality across comprehensiveness, diversity, and empowerment."),
]


def _env_or_none(name: str) -> Optional[str]:
    v = os.getenv(name)
    return v.strip() if v else None


def _load_llm_factory(args: argparse.Namespace) -> LLMFactory:
    """按命令行/env构造 LLMFactory。"""
    base_url = args.base_url or _env_or_none("SILICONFLOW_BASE_URL") or _env_or_none("LLM_BASE_URL")
    api_key = args.api_key or _env_or_none("SILICONFLOW_API_KEY") or _env_or_none("LLM_API_KEY")
    model = args.model or _env_or_none("SILICONFLOW_MODEL") or _env_or_none("LLM_MODEL")
    if not base_url or not api_key or not model:
        raise SystemExit(
            "错误：缺少 DeepSeek/SiliconFlow 端点配置。\n"
            "请提供 --base-url / --api-key / --model，或在 config/.env 里设置\n"
            "SILICONFLOW_BASE_URL / SILICONFLOW_API_KEY / SILICONFLOW_MODEL。"
        )
    return LLMFactory(endpoint=LLMEndpoint(base_url=base_url, api_key=api_key, model=model))


def _load_raw(path: Path) -> Dict[str, Any]:
    """读取 evaluate_comparison.py 输出的 *_raw.json。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _iter_records(raw: Dict[str, Any]) -> Iterable[Tuple[str, int, Dict[str, Any]]]:
    """按方法/题号顺序迭代原始记录。

    evaluate_comparison.py 写入的 *_raw.json 格式为 ``{"method": [record, ...]}``。
    """
    for method in METHOD_ORDER:
        records = raw.get(method)
        if not records:
            continue
        for idx, rec in enumerate(records):
            yield method, idx, rec


def _common_question_indices(raw: Dict[str, Any]) -> List[int]:
    """返回所有方法都有的题号（按最短记录列表长度）。"""
    lens = []
    for method in METHOD_ORDER:
        records = raw.get(method)
        if records:
            lens.append(len(records))
    if not lens:
        return []
    return list(range(min(lens)))


def _mean_std(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    return mean, var**0.5


def _bootstrap_ci(
    values: List[float], n_boot: int = 2000, ci: float = 0.95
) -> Tuple[Optional[float], Optional[float]]:
    """返回均值的 bootstrap 置信区间。"""
    if not values:
        return None, None
    rng = random.Random(42)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1 - ci) / 2
    lo = int(alpha * n_boot)
    hi = int((1 - alpha) * n_boot) - 1
    return means[max(0, lo)], means[min(n_boot - 1, hi)]


# ---------------------------------------------------------------------------
# 子命令：external-audit
# ---------------------------------------------------------------------------


async def _audit_one(
    auditor: TrajectoryAuditor,
    method: str,
    qidx: int,
    record: Dict[str, Any],
    sem: asyncio.Semaphore,
) -> Dict[str, Any]:
    async with sem:
        query = record.get("query", "") or ""
        # KG 方法存的是自然语言摘要 key；web/rag/lightrag/none 用 answer
        answer = (record.get("nl_summary") or record.get("answer", "")) or ""
        material = record.get("material", "") or ""
        assertions = record.get("assertions") or []
        statements = [str(a.get("statement", "")).strip() for a in assertions if a.get("statement")]
        try:
            result = await auditor.audit(query, statements, material, conclusion=answer)
        except Exception as exc:
            result = {
                "n_total": len(statements),
                "n_supported": 0,
                "support_rate": None,
                "source_counts": {"internal": 0, "external": 0, "none": 0},
                "items": [],
                "conclusion_established": None,
                "missing": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
        return {
            "method": method,
            "question": qidx,
            "n_assertions": len(statements),
            "support_rate": result.get("support_rate"),
            "support_rate_all": result.get("support_rate_all"),
            "source_counts": result.get("source_counts", {"internal": 0, "external": 0, "none": 0}),
            "conclusion_established": result.get("conclusion_established"),
            "error": result.get("error"),
        }


async def cmd_external_audit(args: argparse.Namespace) -> int:
    raw = _load_raw(Path(args.input))
    factory = _load_llm_factory(args)
    auditor = TrajectoryAuditor(
        factory, model=factory.llm_model, temperature=0.0, max_assertions=40
    )
    sem = asyncio.Semaphore(args.concurrency)

    tasks = []
    for method, qidx, record in _iter_records(raw):
        tasks.append(asyncio.create_task(_audit_one(auditor, method, qidx, record, sem)))

    results = await asyncio.gather(*tasks)

    # 按方法聚合
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_method[r["method"]].append(r)

    summary: Dict[str, Any] = {"n_total": len(results), "methods": {}}
    for method in METHOD_ORDER:
        rs = by_method.get(method, [])
        if not rs:
            continue
        rates = [r["support_rate"] for r in rs if r["support_rate"] is not None]
        rates_all = [r["support_rate_all"] for r in rs if r["support_rate_all"] is not None]
        src_counts = {"internal": 0, "external": 0, "none": 0}
        for r in rs:
            sc = r.get("source_counts") or {}
            for k in src_counts:
                src_counts[k] += int(sc.get(k, 0))
        total_src = sum(src_counts.values())
        mean, std = _mean_std(rates)
        ci_lo, ci_hi = _bootstrap_ci(rates)
        established = [
            r["conclusion_established"] for r in rs if r["conclusion_established"] is not None
        ]
        summary["methods"][method] = {
            "n": len(rs),
            "assertion_support_rate": {
                "mean": round(mean, 4) if mean is not None else None,
                "std": round(std, 4) if std is not None else None,
                "ci_95": [round(ci_lo, 4), round(ci_hi, 4)] if ci_lo is not None else None,
            },
            "assertion_support_rate_all": {
                "mean": round(mean_all, 4)
                if (mean_all := _mean_std(rates_all)[0]) is not None
                else None,
                "std": round(_mean_std(rates_all)[1], 4)
                if _mean_std(rates_all)[1] is not None
                else None,
            },
            "source_counts": src_counts,
            "source_ratio": {
                k: (v / total_src if total_src else 0.0) for k, v in src_counts.items()
            },
            "conclusion_established_rate": sum(established) / len(established)
            if established
            else None,
            "n_failed": sum(1 for r in rs if r.get("error")),
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"config": factory.llm_model, "summary": summary, "records": results},
            f,
            ensure_ascii=False,
            indent=2,
        )

    md_path = out_path.with_suffix(".md")
    _write_external_audit_markdown(md_path, factory.llm_model, summary)
    print(f"已保存 {out_path}")
    print(f"已保存 {md_path}")
    return 0


def _write_external_audit_markdown(path: Path, model: str, summary: Dict[str, Any]) -> None:
    lines = [f"# Table 6 外部审计结果（{model}）", ""]
    lines.append(
        "| 方法 | N | 断言支持率 mean±SD | 95% CI | 支持率(严格) | 结论成立率 | 内部 | 外部 | 无依据 | 失败数 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for method in METHOD_ORDER:
        s = summary["methods"].get(method)
        if not s:
            continue
        rate = s["assertion_support_rate"]
        rate_all = s["assertion_support_rate_all"]
        ci = rate.get("ci_95")
        ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "N/A"
        rate_str = f"{rate['mean']:.3f}±{rate['std']:.3f}" if rate["mean"] is not None else "N/A"
        rate_all_str = (
            f"{rate_all['mean']:.3f}±{rate_all['std']:.3f}"
            if rate_all["mean"] is not None
            else "N/A"
        )
        ce = s["conclusion_established_rate"]
        ce_str = f"{ce:.3f}" if ce is not None else "N/A"
        sc = s["source_counts"]
        lines.append(
            f"| {METHOD_LABELS.get(method, method)} | {s['n']} | {rate_str} | {ci_str} | "
            f"{rate_all_str} | {ce_str} | {sc['internal']} | {sc['external']} | {sc['none']} | {s['n_failed']} |"
        )
    lines.append("")
    lines.append(
        "说明：此表使用外部 DeepSeek 端点重新审计各方法在 Table 6 题集上生成的断言，"
        "与本地审计器结果对照可发现模型/端点差异。"
    )
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 子命令：pairwise
# ---------------------------------------------------------------------------

PAIRWISE_SYSTEM_PROMPT = """You are an expert evaluator comparing two answers to a biomedical research question.
Judge only the given answers on the specified dimension. Do not use outside knowledge.

Dimension: {dimension}
Definition: {definition}

Question:
{query}

Answer A:
{answer_a}

Answer B:
{answer_b}

Which answer is better on the dimension "{dimension}"? Respond with a single JSON object and no explanation:
{{"winner": "A"}} or {{"winner": "B"}} or {{"winner": "tie"}}
"""


async def _pairwise_one(
    llm: Any,
    dimension: str,
    definition: str,
    query: str,
    answer_a: str,
    answer_b: str,
    sem: asyncio.Semaphore,
) -> str:
    """返回 ``"A"`` / ``"B"`` / ``"tie"`` / ``"error"``（大小写已归一，调用方按这四个值分支）。"""
    async with sem:
        prompt = PAIRWISE_SYSTEM_PROMPT.format(
            dimension=dimension,
            definition=definition,
            query=query,
            answer_a=answer_a,
            answer_b=answer_b,
        )
        try:
            resp = await llm.ainvoke(prompt)
            content = str(getattr(resp, "content", resp) or "")
            data = extract_json_object(content) or {}
            token = str(data.get("winner", "")).strip().lower()
        except Exception:
            token = ""
        if token in ("a", "b"):
            return token.upper()
        if token == "tie":
            return "tie"
        return "error"


async def cmd_pairwise(args: argparse.Namespace) -> int:
    raw = _load_raw(Path(args.input))
    factory = _load_llm_factory(args)
    llm = factory.create(temperature=0.0)
    sem = asyncio.Semaphore(args.concurrency)

    indices = _common_question_indices(raw)
    if not indices:
        print("错误：没有在所有方法中找到共同题号。", file=sys.stderr)
        return 1

    methods = [m for m in METHOD_ORDER if m in raw]
    pairs = [
        (methods[i], methods[j]) for i in range(len(methods)) for j in range(i + 1, len(methods))
    ]

    # 聚合结构：pair -> dimension -> {A, B, tie, error}
    aggregate: Dict[Tuple[str, str], Dict[str, Dict[str, int]]] = {}
    for ma, mb in pairs:
        aggregate[(ma, mb)] = {
            dim: {"A": 0, "B": 0, "tie": 0, "error": 0} for dim, _ in PAIRWISE_DIMENSIONS
        }

    # 先把全部比对摊平成任务，再并发跑：逐条 await 会让 --concurrency 形同虚设
    # （15 对 × 题数 × 4 维 = 数千次调用，串行要跑十几个小时）。
    rng = random.Random(args.seed)
    jobs: List[Tuple[Any, ...]] = []
    for qidx in indices:
        answers = {
            m: (raw[m][qidx].get("nl_summary") or raw[m][qidx].get("answer", "")) or ""
            for m in methods
        }
        query = raw[methods[0]][qidx].get("query", "")
        for ma, mb in pairs:
            for dim, definition in PAIRWISE_DIMENSIONS:
                # 随机化 A/B 顺序以抵消位置偏置（种子固定，结果可复现）
                flip = rng.random() < 0.5
                a_method, b_method = (mb, ma) if flip else (ma, mb)
                jobs.append(
                    (qidx, ma, mb, dim, definition, flip, a_method, b_method, query, answers)
                )

    async def run(job: Tuple[Any, ...]) -> Tuple[int, str, str, str, str]:
        (qidx, ma, mb, dim, definition, flip, a_method, b_method, query, answers) = job
        winner = await _pairwise_one(
            llm,
            dim,
            definition,
            query,
            answers[a_method][: args.max_answer_length],
            answers[b_method][: args.max_answer_length],
            sem,
        )
        # 还原成「这一对里谁赢」：键 A 表示 ma 赢、B 表示 mb 赢（不是方法名）
        if winner == "A":
            mapped = "B" if flip else "A"
        elif winner == "B":
            mapped = "A" if flip else "B"
        else:
            mapped = winner  # "tie" / "error"
        return qidx, ma, mb, dim, mapped

    details: List[Dict[str, Any]] = []
    total = len(jobs)
    tasks = [asyncio.create_task(run(j)) for j in jobs]
    for done, fut in enumerate(asyncio.as_completed(tasks), start=1):
        qidx, ma, mb, dim, mapped = await fut
        aggregate[(ma, mb)][dim][mapped] += 1
        details.append(
            {
                "question": qidx,
                "method_a": ma,
                "method_b": mb,
                "dimension": dim,
                "winner": mapped,
            }
        )
        if done % 100 == 0 or done == total:
            print(f"pairwise 进度：{done}/{total}")

    # 并发完成顺序不定，落盘前按 (题号, 方法对, 维度) 排序，保证结果可复现
    details.sort(key=lambda d: (d["question"], d["method_a"], d["method_b"], d["dimension"]))

    # 汇总胜率
    summary: Dict[str, Any] = {"model": factory.llm_model, "dimensions": {}}
    for dim, _ in PAIRWISE_DIMENSIONS:
        summary["dimensions"][dim] = {"matrix": {}}
        for ma, mb in pairs:
            counts = aggregate[(ma, mb)][dim]
            total_ab = counts["A"] + counts["B"] + counts["tie"]
            n = counts["A"] + counts["B"]
            summary["dimensions"][dim]["matrix"][f"{ma}_vs_{mb}"] = {
                "A_wins": counts["A"],
                "B_wins": counts["B"],
                "tie": counts["tie"],
                "error": counts["error"],
                "win_rate_A": round(counts["A"] / n, 4) if n else None,
                "win_rate_B": round(counts["B"] / n, 4) if n else None,
                "A_wins_or_tie": round((counts["A"] + counts["tie"]) / total_ab, 4)
                if total_ab
                else None,
            }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": details}, f, ensure_ascii=False, indent=2)

    md_path = out_path.with_suffix(".md")
    _write_pairwise_markdown(md_path, summary)
    print(f"已保存 {out_path}")
    print(f"已保存 {md_path}")
    return 0


def _write_pairwise_markdown(path: Path, summary: Dict[str, Any]) -> None:
    lines = [f"# Table 6 方法间 Pairwise 胜率矩阵（{summary['model']}）", ""]
    for dim, _ in PAIRWISE_DIMENSIONS:
        lines.append(f"## {dim}")
        lines.append("")
        lines.append("| 对比 | A 胜 | B 胜 | 平 | A 胜率 | B 胜率 | A 胜或平 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for key, val in summary["dimensions"][dim]["matrix"].items():
            ma, mb = key.split("_vs_", 1)
            label_a = METHOD_LABELS.get(ma, ma)
            label_b = METHOD_LABELS.get(mb, mb)
            wr_a = f"{val['win_rate_A']:.3f}" if val["win_rate_A"] is not None else "N/A"
            wr_b = f"{val['win_rate_B']:.3f}" if val["win_rate_B"] is not None else "N/A"
            wr_a_tie = f"{val['A_wins_or_tie']:.3f}" if val["A_wins_or_tie"] is not None else "N/A"
            lines.append(
                f"| {label_a} vs {label_b} | {val['A_wins']} | {val['B_wins']} | {val['tie']} | "
                f"{wr_a} | {wr_b} | {wr_a_tie} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Table 6 后处理：外部审计 + pairwise 四维度胜率",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    for name in ("external-audit", "pairwise"):
        sp = sub.add_parser(name, help=f"运行 {name} 后处理")
        sp.add_argument("--input", required=True, type=Path, help="输入的 *_raw.json 路径")
        sp.add_argument("--output", required=True, type=Path, help="输出 JSON 路径")
        sp.add_argument("--base-url", default=None, help="LLM base URL（默认读 config/.env）")
        sp.add_argument("--api-key", default=None, help="LLM API key（默认读 config/.env）")
        sp.add_argument("--model", default=None, help="模型名（默认读 config/.env）")
        sp.add_argument("--concurrency", type=int, default=16, help="并发数（默认 16）")

    # pairwise 专用
    sub.choices["pairwise"].add_argument(
        "--max-answer-length", type=int, default=8000, help="参与比较答案最大字符数（默认 8000）"
    )
    sub.choices["pairwise"].add_argument(
        "--seed", type=int, default=42, help="A/B 位置交换的随机种子（默认 42，保证可复现）"
    )

    return p


async def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "external-audit":
        return await cmd_external_audit(args)
    if args.command == "pairwise":
        return await cmd_pairwise(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
