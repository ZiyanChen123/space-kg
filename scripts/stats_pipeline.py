"""
各阶段统计汇总
- 每个阶段处理了多少chunks/entities/relations
- 各阶段耗时
- 总 Token 消耗（从 output 单篇结果累加）
- 冲突拦截率 R_CR（从 output 单篇结果累加 metadata.conflict_stats）
"""

import json
import sys
from pathlib import Path
from typing import Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
# scripts/ 内部是平级 import：直接执行时脚本目录已在 sys.path[0]，
# 被 `import scripts.xxx` 引入时这里补上，两种入口都能解析。
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.analysis.kg_stats import load_kg, structural_counts  # noqa: E402
from stats_dedup import find_result_files  # noqa: E402


def interception_rates(conflict_stats: Dict) -> Dict[str, float]:
    """运行期冲突拦截率 RCR —— 全项目唯一实现。

    数据来源只认 ``metadata.conflict_stats``：优先取其中已经存好的
    ``*_interception_rate``，缺失时才按 ``discarded / candidates`` 补算。
    ``stats_conflict.generate_table4`` 也调用本函数，不再自己重写公式。
    """
    rates: Dict[str, float] = {}
    for kind in ("binary", "hyperedge"):
        key = f"{kind}_interception_rate"
        value = conflict_stats.get(key)
        if value is None:
            value = (
                conflict_stats.get(f"{kind}_discarded", 0)
                / max(1, conflict_stats.get(f"{kind}_candidates", 0))
            )
        rates[key] = value
    return rates


def stats_pipeline(kg: Dict, kg_path: Optional[Path] = None) -> Dict:
    stats = kg.get("statistics", {})
    agent_log = kg.get("agent_log", [])
    metadata = kg.get("metadata", {})
    counts = structural_counts(kg)

    # 初始化变量
    total_tokens = 0
    total_time = 0.0
    merged_agent_log = []
    agent_sequence = []
    seen_agents = set()
    conflict_stats = {
        "binary_candidates": 0,
        "binary_discarded": 0,
        "hyperedge_candidates": 0,
        "hyperedge_discarded": 0,
    }

    # ---------- 如果 agent_log 为空，尝试从 output 目录累加 ----------
    if not agent_log and kg_path:
        result_files = find_result_files(kg_path)
        if result_files:
            print(f"[stats_pipeline] 从 {len(result_files)} 个单篇结果文件累加统计...")

            for rf in result_files:
                try:
                    with open(rf, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # 累加 token
                    # 注意：单篇结果文件的顶层没有 total_tokens，需要从 agent_log 累加
                    for entry in data.get("agent_log", []):
                        t = entry.get("tokens", {}).get("total", 0)
                        if t == 0:
                            t = entry.get("tokens", {}).get("prompt", 0) + entry.get("tokens", {}).get("completion", 0)
                        total_tokens += t

                    # 累加时间
                    total_time += data.get("statistics", {}).get("processing_time_seconds", 0)

                    # 合并 agent_log
                    log = data.get("agent_log", [])
                    merged_agent_log.extend(log)

                    # 提取 agent 序列（去重保序）
                    for entry in log:
                        agent = entry.get("agent", "")
                        if agent and agent not in seen_agents:
                            seen_agents.add(agent)
                            agent_sequence.append(agent)

                    # 累加 conflict_stats
                    cs = data.get("metadata", {}).get("conflict_stats", {})
                    conflict_stats["binary_candidates"] += cs.get("binary_candidates", 0)
                    conflict_stats["binary_discarded"] += cs.get("binary_discarded", 0)
                    conflict_stats["hyperedge_candidates"] += cs.get("hyperedge_candidates", 0)
                    conflict_stats["hyperedge_discarded"] += cs.get("hyperedge_discarded", 0)

                except Exception as e:
                    print(f"  ⚠️ 读取 {rf.name} 失败: {e}")

            # 如果顶层有 total_tokens，优先使用（这里我们使用累加值）
            kg_total = kg.get("total_tokens", 0)
            if kg_total:
                total_tokens = kg_total

            # 拦截率：统一口径（interception_rates）
            conflict_stats.update(interception_rates(conflict_stats))

            # 构建返回
            return {
                "source_file": kg.get("source_file", "global_kg"),
                "pipeline_run": stats.get("pipeline_run", len(result_files)),
                "agent_sequence": agent_sequence or ["(no agents found)"],
                "iteration_count": stats.get("iteration_count", 0),
                "feedback_count": stats.get("feedback_count", 0),
                "total_entities": counts["entity"],
                "total_binary_relations": counts["binary"],
                "total_hyperedges": counts["hyperedge"],
                "processing_time": total_time,
                "total_tokens": total_tokens,
                "tokens_by_agent": {},  # 暂不实现
                "conflict_stats": conflict_stats,
            }

    # ---------- 原有逻辑（单篇文件有 agent_log） ----------
    # 从 agent_log 提取 agent 序列（去重保序）
    agent_sequence = []
    seen = set()
    for log in agent_log:
        agent = log.get("agent", "")
        if agent and agent not in seen:
            seen.add(agent)
            agent_sequence.append(agent)

    # 从 agent_log 中提取每个 Agent 的 token 消耗并累加
    tokens_by_agent = {}
    total_tokens = 0
    for log in agent_log:
        agent = log.get("agent", "unknown")
        tokens = log.get("tokens", {})
        if tokens and isinstance(tokens, dict):
            t = tokens.get("total", 0)
            if t == 0:
                t = tokens.get("prompt", 0) + tokens.get("completion", 0)
            if t > 0:
                tokens_by_agent[agent] = tokens_by_agent.get(agent, 0) + t
                total_tokens += t

    # 如果 kg 顶层有 total_tokens，优先使用
    kg_total_tokens = kg.get("total_tokens", 0)
    if kg_total_tokens:
        total_tokens = kg_total_tokens

    # 冲突统计：唯一来源 metadata.conflict_stats，拦截率口径见 interception_rates
    conflict_stats = metadata.get("conflict_stats", {})
    if conflict_stats:
        conflict_stats = {**conflict_stats, **interception_rates(conflict_stats)}

    return {
        "source_file": kg.get("source_file", "global_kg"),
        "pipeline_run": stats.get("pipeline_run", 0),
        "agent_sequence": agent_sequence,
        "iteration_count": stats.get("iteration_count", 0),
        "feedback_count": stats.get("feedback_count", 0),
        "total_entities": counts["entity"],
        "total_binary_relations": counts["binary"],
        "total_hyperedges": counts["hyperedge"],
        "processing_time": stats.get("processing_time_seconds", 0),
        "total_tokens": total_tokens,
        "tokens_by_agent": tokens_by_agent,
        "conflict_stats": conflict_stats,
    }


def print_stats(stats: Dict):
    print("\n" + "=" * 60)
    print("Pipeline Statistics")
    print("=" * 60)

    print("\n[Source]")
    print(f"  File: {Path(stats['source_file']).name}")
    print(f"  Run: #{stats['pipeline_run']}")

    print("\n[Agents]")
    print(f"  Sequence: {' -> '.join(stats['agent_sequence'])}")
    print(f"  Iterations: {stats['iteration_count']}")
    print(f"  Feedback count: {stats['feedback_count']}")

    print("\n[Output]")
    print(f"  Entities: {stats['total_entities']:,}")
    print(f"  Binary relations: {stats['total_binary_relations']:,}")
    print(f"  Hyperedges: {stats['total_hyperedges']:,}")

    print("\n[Performance]")
    print(f"  Time: {stats['processing_time']:.1f}s ({stats['processing_time']/60:.1f}min)")
    print(f"  Total tokens: {stats['total_tokens']:,}")

    # 冲突拦截率
    cs = stats.get("conflict_stats", {})
    if cs:
        print("\n[Conflict Interception R_CR]")
        if cs.get("binary_candidates", 0) > 0:
            print(f"  Binary:   {cs.get('binary_discarded', 0)}/{cs.get('binary_candidates', 0)} discarded ({cs.get('binary_interception_rate', 0):.2%})")
        if cs.get("hyperedge_candidates", 0) > 0:
            print(f"  Hyperedge:{cs.get('hyperedge_discarded', 0)}/{cs.get('hyperedge_candidates', 0)} discarded ({cs.get('hyperedge_interception_rate', 0):.2%})")

    if stats.get("tokens_by_agent"):
        print("\n[Tokens by Agent]")
        for agent, tokens in stats["tokens_by_agent"].items():
            print(f"  {agent}: {tokens:,}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Pipeline statistics")
    parser.add_argument("--kg", default="data/final/kg_global.json", help="Path to KG JSON")
    args = parser.parse_args()

    kg_path = ROOT_DIR / args.kg
    if not kg_path.exists():
        print(f"KG file not found: {kg_path}")
        return

    kg = load_kg(kg_path)
    stats = stats_pipeline(kg, kg_path)
    print_stats(stats)


if __name__ == "__main__":
    main()