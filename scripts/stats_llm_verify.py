#!/usr/bin/env python
"""
事后抽样验证知识单元（实体 / 二元关系 / 超边）的抽取质量（论文表 5）。

判定不再只依赖模型内部知识：本脚本复用 ``ExternalAssertionVerifier``
（ReAct 智能体 + 外部知识库工具），由它在**原文证据句 + 外部知识库证据**
两项依据上给出三档判定（correct / partial / incorrect），以提高判断准确率。

超边整体作为一条知识单元验证，不拆成两两实体对。

用法：
    python scripts/stats_llm_verify.py --kg data/final/kg_global_Q8.json \
        --sample 100 --provider siliconflow --output data/reports/verify_Q8.json
"""

import json
import sys
import random
import asyncio
import argparse
from pathlib import Path
from typing import Any, Dict, Optional, List, Sequence

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

ENV_PATH = ROOT_DIR / "config" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=True)

from agent.data_types import source_chunk_ids  # noqa: E402
from agent.analysis.kg_stats import iter_items, load_kg  # noqa: E402
from agent.validation.protocol import (  # noqa: E402
    DEFAULT_ENABLE_WEB_SEARCH,
    DEFAULT_VERIFY_ITERATIONS,
    is_valid_unit,
)


def build_verifier(provider: Optional[str] = None,
                   max_iterations: int = DEFAULT_VERIFY_ITERATIONS,
                   enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH):
    """构建外部核验智能体。

    Pass ``provider`` to use a model *different* from the extraction backbone.
    """
    from agent.llm_factory import LLMFactory
    from agent.validation import ExternalAssertionVerifier, MODE_EXTRACTION

    factory = LLMFactory(provider=provider) if provider else LLMFactory()
    print(f"[verify] verifier backbone: {factory.llm_model} (provider={factory._provider})")
    return ExternalAssertionVerifier(
        llm_factory=factory,
        mode=MODE_EXTRACTION,
        max_iterations=max_iterations,
        enable_web_search=enable_web_search,
    )


# ----------------------------------------------------------------------
# 知识单元 → 待核验文本
# ----------------------------------------------------------------------

#: 有效性口径（"什么样的知识单元才计入统计"）不在这里定义：
#: 统一放在 ``agent.validation.protocol``，与表 6 的断言集合、解析阶段、执行器共用。


def _entity_statement(entity: Dict) -> str:
    return (f"实体：{entity.get('name', 'Unknown')}\n"
            f"类型：{entity.get('type', 'Unknown')}\n"
            f"描述：{entity.get('description', '未提供')}")


def _binary_statement(binary: Dict) -> str:
    return (f"二元关系：({binary.get('head', '')}) --[{binary.get('relation', '')}]--> "
            f"({binary.get('tail', '')})")


def _hyperedge_statement(hyperedge: Dict) -> str:
    entities = hyperedge.get("entities", [])
    return (f"超边（{len(entities)} 元高阶关系）：({', '.join(entities)})\n"
            f"描述：{hyperedge.get('description', '未提供')}")


#: 每类知识单元的首选工具；工具名清单由工具表自动生成，脚本不再硬编码
_PRIMARY_TOOL = {
    "entity": "resolve_entity",
    "binary": "check_relation",
    "hyperedge": "check_hyperedge",
}


def _tool_hint(item_type: str, tools: Sequence[Any]) -> str:
    """按知识单元类型，从实际工具表生成「可使用工具」提示。"""
    from agent.validation.tool_protocol import build_tool_hint

    primary = _PRIMARY_TOOL.get(item_type, "")
    return build_tool_hint(tools, preferred=(primary,) if primary else ())


def _evidence(item: Dict) -> str:
    """取证据句。

    字段名在项目里并不统一：本系统的抽取器写 ``evidence_sentence``，
    而两个基线脚本（``single_agent_baseline.py`` / ``karma_baseline.py``）写的是
    ``evidence``。只读前者会让基线的证据句**静默丢失**，核验者只能凭名称硬猜，
    抽样验证的准确率因此不可比 —— 这里两个都读。
    """
    ev = item.get("evidence_sentence") or item.get("evidence")
    ids = source_chunk_ids(item)
    if ev:
        return f"{ev}\n（来源分块：{ids[0] if ids else -1}）"
    return ""


async def stats_llm_verify(
    kg: Dict,
    sample_size: int = 10,
    seed: Optional[int] = None,
    types: List[str] = None,
    verbose: bool = False,
    provider: Optional[str] = None,
    concurrency: int = 3,
    max_iterations: int = DEFAULT_VERIFY_ITERATIONS,
    enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH,
) -> Dict:
    """抽样核验抽取质量（论文表 5）：证据由核验智能体自己检索。"""
    if types is None:
        types = ["entity", "binary", "hyperedge"]

    pools = {
        "entity": [x for x in iter_items(kg, "entity") if is_valid_unit("entity", x)],
        "binary": [x for x in iter_items(kg, "binary") if is_valid_unit("binary", x)],
        "hyperedge": [x for x in iter_items(kg, "hyperedge")
                      if is_valid_unit("hyperedge", x)],
    }

    verifier = build_verifier(provider, max_iterations, enable_web_search)

    if seed is not None:
        random.seed(seed)

    detailed_results: Dict[str, List[Dict]] = {"entity": [], "binary": [], "hyperedge": []}

    total_tasks = 0
    plan: List[tuple] = []
    for t in types:
        pool = pools.get(t, [])
        if not pool:
            continue
        sample = random.sample(pool, min(sample_size, len(pool)))
        for item in sample:
            plan.append((t, item))
        total_tasks += len(sample)

    if total_tasks == 0:
        return {"error": "No items to verify"}

    print(f"准备验证 {total_tasks} 个样本（外部核验智能体，并发 {concurrency}）...")

    try:
        from tqdm import tqdm

        pbar = tqdm(total=total_tasks, desc="验证进度", disable=verbose)
    except ImportError:
        pbar = None

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _one(item_type: str, item: Dict) -> tuple:
        if item_type == "entity":
            statement = _entity_statement(item)
        elif item_type == "binary":
            statement = _binary_statement(item)
        else:
            statement = _hyperedge_statement(item)

        # 证据由核验智能体自己检索，框架不注入任何材料
        async with sem:
            result = await verifier.verify_statement(
                statement,
                subject=item_type,
                tool_hint=_tool_hint(item_type, verifier.tools),
                evidence_sentence=_evidence(item),
                mode="extraction",
            )
        return item_type, item, result

    outputs = await asyncio.gather(*[_one(t, it) for t, it in plan])

    for item_type, item, result in outputs:
        record = result.to_dict()
        if item_type == "entity":
            record["name"] = item.get("name", "Unknown")
        elif item_type == "binary":
            record["triple"] = (f"{item.get('head', '')} -> {item.get('relation', '')} "
                                f"-> {item.get('tail', '')}")
        else:
            record["description"] = item.get("description", "Not available")[:100]
        detailed_results[item_type].append(record)

        if verbose:
            print(f"\n[{item_type.upper()}]")
            print(f"  输入: {record['statement'][:120]}")
            print(f"  判断: {record['judgment']} (置信度: {record['confidence']:.2f})")
            print(f"  工具: {record['tools_used']}")
            print(f"  依据: {record['reasoning']}")
            print("-" * 50)

        if pbar:
            pbar.update(1)

    if pbar:
        pbar.close()

    summary = _summarize_results(detailed_results)
    summary["detailed_results"] = detailed_results
    return summary


def _summarize_results(detailed: Dict) -> Dict:
    """按知识单元类别汇总三档判定。

    加权口径直接复用 :meth:`ExternalAssertionVerifier.summarize`
    （``(correct + 0.5 * partial) / n``），本脚本不再重写一遍公式。
    各类别的返回 key 与重构前完全一致。
    """
    from agent.validation.external_verifier import (
        AssertionVerification,
        ExternalAssertionVerifier,
    )

    summary: Dict = {}
    for item_type, items in detailed.items():
        verdicts = [
            AssertionVerification(
                statement=str(r.get("statement") or ""),
                judgment=str(r.get("judgment") or ""),
                supported=bool(r.get("supported")),
                conflicting=bool(r.get("conflicting")),
                confidence=float(r.get("confidence") or 0.0),
                n_tool_calls=int(r.get("n_tool_calls") or 0),
                nudged=int(r.get("nudged") or 0),
                no_tool_call=bool(r.get("no_tool_call")),
            )
            for r in items
        ]
        agg = ExternalAssertionVerifier.summarize(verdicts)
        counts = agg.get("judgment_counts") or {}
        summary[item_type] = {
            "sample_size": agg.get("n_assertions", 0),
            "correct": counts.get("correct", 0),
            "partial": counts.get("partial", 0),
            "incorrect": counts.get("incorrect", 0),
            "unknown": counts.get("unknown", 0),
            "weighted_correctness": agg.get("weighted_correctness"),
            # 数据质量：核验是否真的做了检索（不是效果指标，但必须报）
            "no_tool_call_rate": agg.get("no_tool_call_rate"),
            "n_nudged": agg.get("n_nudged"),
            "mean_tool_calls": agg.get("mean_tool_calls"),
        }
    return summary


def print_stats(stats: Dict, verbose: bool = False):
    print("\n" + "=" * 60)
    print("Post-hoc Verification Statistics (ReAct + external knowledge bases)")
    print("=" * 60)

    if "error" in stats:
        print(f"Error: {stats['error']}")
        return

    for item_type in ["entity", "binary", "hyperedge"]:
        s = stats.get(item_type, {})
        total = s.get("sample_size", 0)
        if total == 0:
            continue

        correct = s.get("correct", 0)
        partial = s.get("partial", 0)
        incorrect = s.get("incorrect", 0)
        unknown = s.get("unknown", 0)

        print(f"\n[{item_type.capitalize()}]")
        print(f"  Sample: {total}")
        print(f"  Correct:   {correct} ({correct/total:.1%})")
        print(f"  Partial:   {partial} ({partial/total:.1%})")
        print(f"  Incorrect: {incorrect} ({incorrect/total:.1%})")
        if unknown > 0:
            print(f"  Unknown:   {unknown} ({unknown/total:.1%})")
        print(f"  Weighted correctness: {s.get('weighted_correctness')}")

    if verbose and "detailed_results" in stats:
        print("\n[Error Samples (first 3 incorrect)]")
        for item_type in ["entity", "binary", "hyperedge"]:
            samples = stats["detailed_results"].get(item_type, [])
            errors = [s for s in samples if s.get("judgment") == "incorrect"]
            if errors:
                print(f"\n  {item_type.upper()}:")
                for i, e in enumerate(errors[:3]):
                    desc = e.get("triple") or e.get("name") or e.get("description", "N/A")
                    print(f"    {i+1}. {desc}")
                    print(f"       判断: {e['judgment']}")
                    print(f"       依据: {e.get('reasoning', 'N/A')}")


async def main():
    parser = argparse.ArgumentParser(
        description="ReAct-based sampling verification of extracted knowledge units"
    )
    parser.add_argument(
        "--kg",
        default="data/final/kg_global_agent.json",
        help="Path to KG JSON file"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=10,
        help="Number of samples per type"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--types",
        nargs="+",
        choices=["entity", "binary", "hyperedge"],
        default=["entity", "binary", "hyperedge"],
        help="Types to verify"
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="LLM provider used as the independent verifier (local/icompify/siliconflow). "
             "Should differ from the extraction backbone, e.g. --provider siliconflow"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=20,
        help="ReAct 最大轮次（默认 20；轮次越多检索越充分，耗时也越长）"
    )
    parser.add_argument(
        "--no-web-search",
        action="store_true",
        help="禁用通用联网检索（web_search）；默认启用，用于补充数据库未收录的最新进展"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="并发核验数（默认 3）"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save results as JSON (optional)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed input/output for each sample"
    )
    args = parser.parse_args()

    kg_path = ROOT_DIR / args.kg
    if not kg_path.exists():
        print(f"KG file not found: {kg_path}")
        return

    kg = load_kg(kg_path)

    if args.sample <= 0:
        sample_size = min(30, min(
            len(kg.get("knowledge_nodes", [])),
            len(kg.get("binary_relations", [])),
            len(kg.get("hyperedges", [])),
        ))
        if sample_size == 0:
            sample_size = 10
        print(f"Auto sample size: {sample_size}")
    else:
        sample_size = args.sample

    stats = await stats_llm_verify(
        kg=kg,
        sample_size=sample_size,
        seed=args.seed,
        types=args.types,
        verbose=args.verbose,
        provider=args.provider,
        concurrency=args.concurrency,
        max_iterations=args.max_iterations,
        enable_web_search=not args.no_web_search,
    )

    print_stats(stats, verbose=args.verbose)

    if args.output:
        output_path = ROOT_DIR / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
