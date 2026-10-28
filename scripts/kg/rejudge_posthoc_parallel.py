#!/usr/bin/env python
"""事后检测的并行重测（apiqik 通道）。

与 scripts/kg/stats_conflict.py 的差异仅两点：
1. 并发调用（原实现顺序执行）；
2. 传输层自己做：先用 judge._build_prompt() 与 SYSTEM_PROMPT 拿完全相同的提示词，
   原始调用模型后剥掉 ```json 包裹再解析成 FactRecluster（部分 OpenAI 兼容端点
   不支持 function calling，langchain 的 with_structured_output 会解析失败）。
解析失败会重试两次；仍失败则计数并记录，**不再静默当作"无冲突/无重复"**。
"""

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

ENV = ROOT / "config" / ".env"
if ENV.exists():
    load_dotenv(ENV, override=True)

from scripts.kg.stats_conflict import (  # noqa: E402
    SYSTEM_PROMPT,
    ConflictJudge,
    ConflictScanner,
    FactRecluster,
    extract_config_name,
    generate_table4,
    print_table4,
)
from agent.analysis.kg_stats import load_kg, structural_counts  # noqa: E402

FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I)


def strip_fence(text: str) -> str:
    t = FENCE.sub("", str(text or "").strip())
    i, j = t.find("{"), t.rfind("}")
    return t[i : j + 1] if i >= 0 and j > i else t


async def judge_raw(judge: ConflictJudge, group, retries: int = 2):
    """同一提示词走原始调用；解析失败重试。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = judge._build_prompt(group)
    last = None
    for attempt in range(retries + 1):
        try:
            llm = judge.llm_factory.create(temperature=0.0)
            resp = await asyncio.wait_for(
                llm.ainvoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]),
                timeout=180.0,
            )
            obj = json.loads(strip_fence(getattr(resp, "content", resp)))
            r = FactRecluster(**obj)
            r.same_fact_groups = [g for g in r.same_fact_groups if len(g) >= 2]
            r.conflict_groups = [g for g in r.conflict_groups if len(g) >= 2]
            return r, None
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"[:200]
            await asyncio.sleep(1 + attempt)
    return None, last


async def run(kg_path: Path, out_dir: Path, concurrency: int, threshold: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    kg_data = load_kg(kg_path)
    config_name = extract_config_name(kg_path)
    counts = structural_counts(kg_data)
    kg_stats = {
        "total_entities": counts["entity"],
        "total_binary": counts["binary"],
        "total_hyperedges": counts["hyperedge"],
    }
    conflict_stats = (kg_data.get("metadata") or {}).get("conflict_stats") or {}

    scanner = ConflictScanner(kg_data, hyperedge_threshold=threshold)
    groups, scan_stats = scanner.scan_all()
    n_bin = sum(1 for g in groups if g.group_type == "binary")
    print(
        f"[{config_name}] 候选组 {len(groups)}（二元 {n_bin}，超边 {len(groups) - n_bin}）",
        flush=True,
    )

    (out_dir / "candidates.json").write_text(
        json.dumps(
            {
                "scan_stats": scan_stats,
                "groups": [g.to_dict() for g in groups],
                "hyperedge_threshold": threshold,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 实体重复组是「同名」的结构判定，没有对应的 LLM 提示词，跳过并单独计数
    n_ent = sum(1 for g in groups if g.group_type == "entity")
    groups_to_judge = [g for g in groups if g.group_type in ("binary", "hyperedge")]
    print(f"  实体重复组 {n_ent} 个（结构判定，不计入 LLM 判定）", flush=True)

    judge = ConflictJudge()
    sem = asyncio.Semaphore(max(1, concurrency))
    state = {"done": 0, "fail": 0, "failures": []}
    t0 = time.time()

    async def one(g):
        async with sem:
            r, err = await judge_raw(judge, g)
            if r is None:
                state["fail"] += 1
                state["failures"].append({"group_id": g.group_id, "error": err})
            else:
                judge._cache[g.group_id] = r
            state["done"] += 1
            if state["done"] % 20 == 0:
                el = time.time() - t0
                print(
                    f"  进度 {state['done']}/{len(groups)}  失败 {state['fail']}  "
                    f"用时 {el / 60:.1f} min",
                    flush=True,
                )

    await asyncio.gather(*[one(g) for g in groups_to_judge])
    judge.save_cache(out_dir / "judgments_cache.json")
    (out_dir / "failures.json").write_text(
        json.dumps(state["failures"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"  完成：判定 {len(judge._cache)} 组，失败 {state['fail']} 组，"
        f"用时 {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )

    judgments = [judge._cache.get(g.group_id) for g in groups]
    stats = generate_table4(
        groups=groups,
        judgments=judgments,
        kg_stats=kg_stats,
        conflict_stats=conflict_stats,
        hyperedge_threshold=threshold,
    )
    stats["rejudge"] = {
        "n_failed": state["fail"],
        "n_judged": len(judge._cache),
        "n_entity_groups": n_ent,
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_table4(stats, config_name)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    asyncio.run(run(Path(a.kg), Path(a.out), a.concurrency, a.threshold))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
