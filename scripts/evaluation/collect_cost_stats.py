#!/usr/bin/env python
"""collect_cost_stats.py — 把 LLM 调用日志聚合成论文的成本/时延表。

数据来源：``agent/llm_factory.py`` 在设置了 ``LLM_USAGE_LOG=<path>.jsonl`` 时，
每次调用写一行（model / base_url / elapsed_ms / prompt_tokens / completion_tokens /
total_tokens / ok / error）。旧消融没有采集，只能对**新跑**的批次统计，因此：

1. 每个系统单独一个日志文件、单独一次运行（同一批论文）；
2. ``--docs N`` 给出该批次处理的论文数，脚本据此换算「每篇」；
3. ``--elapsed-minutes`` 可选，给出该批次的墙钟时间（不含排队）。

用法::

    python scripts/evaluation/collect_cost_stats.py \
        --usage-log ~/cost_logs/q8.jsonl --label "本系统（Q8）" --docs 5 \
        --elapsed-minutes 118 \
        --usage-log ~/cost_logs/single.jsonl --label "单智能体基线" --docs 5 \
        --elapsed-minutes 46 \
        --output output/cost_stats.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List


def load_log(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def summarize(rows: List[Dict], docs: int, wall_minutes: float | None) -> Dict:
    ok = [r for r in rows if r.get("ok")]
    lat = [float(r.get("elapsed_ms") or 0) / 1000.0 for r in ok]
    prompt = sum(int(r.get("prompt_tokens") or 0) for r in ok)
    completion = sum(int(r.get("completion_tokens") or 0) for r in ok)
    total = sum(int(r.get("total_tokens") or 0) for r in ok)
    if not total:
        total = prompt + completion

    def pct(values: List[float], p: float) -> float:
        if not values:
            return 0.0
        s = sorted(values)
        k = max(0, min(len(s) - 1, int(round((len(s) - 1) * p))))
        return s[k]

    return {
        "calls": len(rows),
        "failed_calls": len(rows) - len(ok),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "latency_mean_s": statistics.mean(lat) if lat else 0.0,
        "latency_p50_s": pct(lat, 0.5),
        "latency_p95_s": pct(lat, 0.95),
        "tok_per_s": (completion / sum(lat)) if lat and sum(lat) else 0.0,
        "docs": docs,
        "wall_minutes": wall_minutes,
        "tokens_per_doc": (total / docs) if docs else 0.0,
        "calls_per_doc": (len(ok) / docs) if docs else 0.0,
        "minutes_per_doc": (wall_minutes / docs) if (docs and wall_minutes) else 0.0,
    }


def fmt_int(x: float) -> str:
    return f"{int(round(x)):,}"


def render(entries: List[tuple[str, Dict]]) -> str:
    head = (
        "| 系统 | 调用次数 | 失败 | 输入 token | 输出 token | 合计 token | 每篇 token | "
        "调用/篇 | 单次时延 均值 / P95 (s) | 输出速率 (tok/s) | 每篇墙钟 (min) |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    lines = []
    for label, s in entries:
        lines.append(
            "| {label} | {calls} | {failed} | {ptok} | {ctok} | {ttok} | {tpd} | {cpd} | "
            "{mean:.1f} / {p95:.1f} | {tps:.1f} | {mpd} |".format(
                label=label,
                calls=s["calls"],
                failed=s["failed_calls"],
                ptok=fmt_int(s["prompt_tokens"]),
                ctok=fmt_int(s["completion_tokens"]),
                ttok=fmt_int(s["total_tokens"]),
                tpd=fmt_int(s["tokens_per_doc"]),
                cpd=f"{s['calls_per_doc']:.1f}",
                mean=s["latency_mean_s"],
                p95=s["latency_p95_s"],
                tps=s["tok_per_s"],
                mpd=f"{s['minutes_per_doc']:.1f}" if s["minutes_per_doc"] else "—",
            )
        )
    return head + "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="聚合 LLM 调用日志为成本/时延表")
    ap.add_argument("--usage-log", action="append", required=True)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--docs", action="append", type=int, required=True)
    ap.add_argument("--elapsed-minutes", action="append", type=float)
    ap.add_argument("--output", default="output/cost_stats.md")
    ap.add_argument("--json-out", default="", help="同时输出 JSON（供填表脚本使用）")
    args = ap.parse_args()

    if not (len(args.usage_log) == len(args.label) == len(args.docs)):
        print("[ERR] --usage-log / --label / --docs 数量必须一致")
        return 1
    elapsed = args.elapsed_minutes or [None] * len(args.usage_log)
    entries = []
    for path, label, docs, wall in zip(args.usage_log, args.label, args.docs, elapsed):
        rows = load_log(Path(path).expanduser())
        s = summarize(rows, docs, wall)
        entries.append((label, s))
        print(f"  {label}: {s['calls']} calls, {fmt_int(s['total_tokens'])} tokens, "
              f"{s['latency_mean_s']:.1f}s mean")

    table = render(entries)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({label: s for label, s in entries}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"JSON 写入 {args.json_out}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table, encoding="utf-8")
    print(f"\n写入 {out}")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())