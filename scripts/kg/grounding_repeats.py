#!/usr/bin/env python
"""来源忠实度核验的重复判定：表 5 的数从「跑一次」改成「跑 N 次取多数票」。

为什么需要
----------
同一批 200 条、同一个裁判模型、temperature 0，Q1 连跑两次：**50 条（25%）判定不同**，
6 条在「忠实 <-> 非忠实」之间翻转，加权忠实率 58.50% <-> 60.75% —— 单次抽样有 2.25 个
百分点的漂移。论文报的 Q8 − Q1 = −2.0 / −3.2 pp 与这个漂移同量级，所以表 5 不能只报一次。

口径
----
- 抽样与单次核验完全一致（同一个 ``--seed`` → ``pick_items`` 选出的条目集固定）；
- 每条用同一个裁判判 ``--repeats`` 次，**按条目取多数票**；
- 多数票之后再走 ``summarize``：这样表 5 的四行三类计数仍是整数、且每行为 100
  （若改成"把 N 次的聚合值求平均"，计数会变成小数，表 5 的"和为 100"就不成立了）；
- 同时报出噪声：每条在 N 次里是否一致、重复间加权忠实率的极差/标准差。

平票时取更保守的一档（``not_in_passage > unfaithful > partially_faithful > faithful``），
与表 5 表注「在分块中找不到对应表述的保守计入不忠实」同一取向。

用法::

    # 小规模试跑（20 条/类 × 3 次，DeepSeek-V4-Flash 上约百次短调用）
    python scripts/kg/grounding_repeats.py --kg data/final/kg_global_Q8.db \\
        --sample 20 --types binary hyperedge --repeats 3 \\
        --chunk-suffix abl_Q8_agent --output /tmp/grounding_rep.json

    # 正式（表 5 口径：每类 100 条 × 3 次）
    python scripts/kg/grounding_repeats.py --kg data/final/kg_global_Q8.db \\
        --sample 100 --repeats 3 --chunk-suffix abl_Q8_agent \\
        --output output/stats/grounding_Q8_rep3.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.llm_factory import add_llm_cli_args  # noqa: E402
from agent.validation.grounding_verifier import (  # noqa: E402
    GroundingConfig,
    env_endpoint,
    pick_items,
    summarize,
    verify_items,
)
from src.kgstore import existing_kg_path, load_kg  # noqa: E402

#: 平票时的取舍顺序：越靠前越保守
TIE_ORDER = ("not_in_passage", "unfaithful", "partially_faithful", "faithful")
FAITHFUL_SIDE = ("faithful", "partially_faithful")


def _key(row: Dict[str, Any]) -> Tuple[str, str]:
    return str(row.get("kind")), str(row.get("unit"))


def majority_row(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """同一条目的 N 次判定取多数票；平票按 TIE_ORDER 取更保守的一档。"""
    votes = Counter(str(r.get("verdict")) for r in rows)
    top = max(votes.values())
    tied = [v for v, n in votes.items() if n == top]
    if len(tied) > 1:
        tied.sort(key=lambda v: TIE_ORDER.index(v) if v in TIE_ORDER else len(TIE_ORDER))
    winner = tied[0]
    picked = next(r for r in rows if str(r.get("verdict")) == winner)
    out = dict(picked)
    out["votes"] = dict(votes)
    out["n_repeats"] = len(rows)
    out["unanimous"] = len(votes) == 1
    return out


def noise_stats(
    per_repeat: List[List[Dict[str, Any]]], keys: List[Tuple[str, str]]
) -> Dict[str, Any]:
    """每条在 N 次里是否一致；以及重复之间的聚合值波动。"""
    by_item: Dict[Tuple[str, str], List[str]] = {k: [] for k in keys}
    for rows in per_repeat:
        for r in rows:
            k = _key(r)
            if k in by_item:
                by_item[k].append(str(r.get("verdict")))

    n = len(keys)
    unanimous = sum(1 for k in keys if len(set(by_item[k])) == 1)
    flipped = sum(
        1
        for k in keys
        if any(v in FAITHFUL_SIDE for v in by_item[k])
        and any(v not in FAITHFUL_SIDE for v in by_item[k])
    )
    per_repeat_wc = []
    for rows in per_repeat:
        c = (summarize(rows) or {}).get("counts") or {}
        per_repeat_wc.append(c.get("weighted_correctness"))
    vals = [v for v in per_repeat_wc if v is not None]
    spread = (max(vals) - min(vals)) if vals else None
    return {
        "n_items": n,
        "n_repeats": len(per_repeat),
        "unanimous_items": unanimous,
        "unanimous_rate": round(unanimous / n, 4) if n else None,
        "flipped_across_faithful": flipped,
        "per_repeat_weighted_correctness": per_repeat_wc,
        "spread_pp": round(100 * spread, 2) if spread is not None else None,
        "item_votes": {f"{k[0]}|{k[1][:80]}": v for k, v in by_item.items()},
    }


async def run(args) -> int:
    from openai import AsyncOpenAI

    from agent.reasoning.chunk_store import ChunkStore

    kg_path = Path(args.kg)
    if not kg_path.is_absolute():
        kg_path = ROOT / kg_path
    found = existing_kg_path(kg_path)
    if found is None:
        print(f"[ERR] KG 不存在: {kg_path}")
        return 2
    kg = load_kg(found)
    cfg = GroundingConfig(
        sample=args.sample, seed=args.seed, types=tuple(args.types), concurrency=args.concurrency
    )
    records = pick_items(kg, cfg)

    suffix = args.chunk_suffix or (kg.get("metadata") or {}).get("cache_suffix") or None
    if not suffix:
        print(
            "[warn] 没有分块后缀（--chunk-suffix 与 KG metadata 都没有）："
            "ChunkStore 只能按 stem 猜候选，条目可能对到别的配置的原文块。"
        )
    store = ChunkStore(cache_suffix=suffix or None)

    endpoint = env_endpoint(args)
    client = AsyncOpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key or "EMPTY")
    print(f"条目 {len(records)} 条 × {args.repeats} 次；裁判 {endpoint.model}；分块后缀 {suffix!r}")

    per_repeat: List[List[Dict[str, Any]]] = []
    for i in range(args.repeats):
        rows = await verify_items(client, endpoint.model, records, store, cfg)
        per_repeat.append(rows)
        c = (summarize(rows) or {}).get("counts") or {}
        print(
            f"  第 {i + 1}/{args.repeats} 次：加权忠实率 {c.get('weighted_correctness')} "
            f"（忠实 {c.get('correct')} / 部分 {c.get('partial')} / "
            f"不忠实 {c.get('incorrect')} / 无依据 {c.get('unknown')}）"
        )

    keys = [_key(r) for r in per_repeat[0]]
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {k: [] for k in keys}
    for rows in per_repeat:
        for r in rows:
            grouped.setdefault(_key(r), []).append(r)
    maj_rows = [majority_row(grouped[k]) for k in keys]

    noise = noise_stats(per_repeat, keys)
    payload = {
        "kg": args.kg,
        "model": endpoint.model,
        "cache_suffix": suffix,
        "sample_per_type": args.sample,
        "seed": args.seed,
        "repeats": args.repeats,
        "per_repeat_summary": [summarize(r) for r in per_repeat],
        "majority_summary": summarize(maj_rows),
        "noise": noise,
        "records": maj_rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    ms = payload["majority_summary"]["counts"]
    print(f"\n多数票结果（写 {out}）")
    print(f"  四列计数 {ms}")
    print(f"  加权忠实率 {ms['weighted_correctness']}")
    print(
        f"  逐条一致率 {noise['unanimous_rate']}（{noise['unanimous_items']}/{noise['n_items']}）"
        f"   跨『忠实<->非忠实』翻转 {noise['flipped_across_faithful']} 条"
    )
    print(
        f"  重复间加权忠实率极差 {noise['spread_pp']} pp  "
        f"{noise['per_repeat_weighted_correctness']}"
    )

    if args.compare_with:
        compare(payload, Path(args.compare_with))
    return 0


def compare(payload: Dict[str, Any], frozen_path: Path) -> None:
    """与一份单次核验明细逐条比对（看多数票是否更接近"真值"）。"""
    frozen = {
        (str(r.get("kind")), str(r.get("unit"))): r
        for r in (json.loads(frozen_path.read_text(encoding="utf-8")).get("records") or [])
    }
    same = miss = diffs = 0
    samples: List[str] = []
    for r in payload["records"]:
        f = frozen.get(_key(r))
        if not f:
            miss += 1
            continue
        if str(r.get("verdict")) == str(f.get("verdict")):
            same += 1
        else:
            diffs += 1
            if len(samples) < 8:
                samples.append(
                    f"{_key(r)[0]}|{_key(r)[1][:60]} "
                    f"多数票={r.get('verdict')} 单次={f.get('verdict')}"
                )
    n = len(payload["records"])
    print(
        f"\n与 {frozen_path.name} 逐条比对：一致 {same}/{n}（{100.0 * same / max(n, 1):.1f}%），"
        f"冻结里没有 {miss} 条"
    )
    for s in samples:
        print("   ", s)


def main() -> int:
    ap = argparse.ArgumentParser(description="忠实度核验的重复判定（多数票）")
    ap.add_argument("--kg", required=True)
    ap.add_argument("--output", default="output/stats/grounding_repeats.json")
    ap.add_argument("--sample", type=int, default=20, help="每类抽样条数（0=全量）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--types", nargs="+", choices=["binary", "hyperedge"], default=["binary", "hyperedge"]
    )
    ap.add_argument("--repeats", type=int, default=3, help="同一条目判定几次（默认 3）")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument(
        "--chunk-suffix",
        dest="chunk_suffix",
        default="",
        help="原文分块缓存的后缀（如 abl_Q8_agent）。强烈建议显式给",
    )
    ap.add_argument("--compare-with", default=None, help="与一份单次核验明细逐条比对")
    add_llm_cli_args(ap)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
