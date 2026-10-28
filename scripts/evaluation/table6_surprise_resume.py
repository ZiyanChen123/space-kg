#!/usr/bin/env python
"""table6_surprise_resume.py — 表 6 的贝叶斯惊奇度：按 (方法, 题号) 断点续跑。

为什么需要它
------------
全量采集时 ``binary`` / ``hyper`` 两列的惊奇度**每题都恰好 0.0**，其余四列正常。
根因在 ``BayesianSurpriseScorer._sample_once``：外部调用失败时返回 ``"cannot_comment"``，
``belief_from_samples`` 把它当**弃权**、不计入 k/n —— 于是先验与后验都退化成 α=β=1，
均值差恒为 0，``normalized_surprise`` 必然是 0。原始错误码也证实了这点::

    APIStatusError: Error code: 402 - {'code': 30001,
        'message': 'Sorry, your account balance is insufficient'}

所以那两列不是「惊奇度为 0」，而是「没算出来」。本脚本把它们逐条重算，
**每算完一题就落检查点**，余额中断后重跑会跳过已完成的条目。

用法::

    # 先小规模试跑，确认余额与耗时
    python scripts/evaluation/table6_surprise_resume.py --methods binary --limit 2

    # 全量（可反复执行，已完成的会跳过）
    python scripts/evaluation/table6_surprise_resume.py

    # 全部完成后，把结果写回对比 JSON 并重新生成表 6
    python scripts/evaluation/table6_surprise_resume.py --apply

产物：``output/stats/table6_surprise_ckpt.json``（检查点）、
``output/table6/table6_comparison_table6.{csv,md}``（--apply 后刷新）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "output" / "table6" / "table6_comparison_raw.json"
COMP = ROOT / "output" / "table6" / "table6_comparison.json"
CKPT = ROOT / "output" / "stats" / "table6_surprise_ckpt.json"
TARGETS = ("binary", "hyper")
SAMPLES = 30
MAX_ASSERTIONS = 6
CONCURRENCY = 16


class BalanceDown(RuntimeError):
    """连续采样失败且无一命中，判定为余额/密钥问题。"""


def env_from_dotenv(name: str, default: str = "") -> str:
    p = ROOT / "config" / ".env"
    if not p.exists():
        return default
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if ln.startswith(name + "="):
            return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return default


def load_ckpt() -> Dict[str, Any]:
    if CKPT.exists():
        return json.loads(CKPT.read_text(encoding="utf-8"))
    return {}


def save_ckpt(d: Dict[str, Any]) -> None:
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CKPT.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CKPT)


def build_factory(args):
    from agent.llm_factory import LLMEndpoint, LLMFactory

    # 密钥优先取环境变量（避免命令行留下凭据），其次 config/.env
    key = (
        os.environ.get("SURPRISE_API_KEY")
        or env_from_dotenv("SILICONFLOW_API_KEY")
        or os.environ.get("SILICONFLOW_API_KEY")
        or None
    )
    ep = LLMEndpoint(
        base_url=(
            args.base_url
            or env_from_dotenv("SILICONFLOW_BASE_URL")
            or os.environ.get("SURPRISE_BASE_URL")
            or None
        ),
        api_key=key,
        model=(
            args.model
            or env_from_dotenv("SILICONFLOW_MODEL")
            or os.environ.get("SURPRISE_MODEL")
            or None
        ),
    )
    d = ep.describe()
    print(f"端点: {d['model'] or '(默认)'} @ {d['base_url'] or '(默认)'}")
    print(f"max_tokens: {args.max_tokens}")
    if not key:
        print(
            "!! 没有取到 API 密钥（SURPRISE_API_KEY / config/.env 的 SILICONFLOW_API_KEY 都为空）"
        )
    return LLMFactory(endpoint=ep)


def install_failure_guard() -> Dict[str, Any]:
    """把「连续失败」显式记为中止信号。

    不能在 ``_sample_once`` 里直接抛异常：``compute_context_surprise`` 对每条断言都有
    ``except Exception``，会把异常吞成 ``None``，于是循环继续空烧（实测出现过连续
    1402 / 6402 次失败才停）。所以这里只置标志，由主循环在每题之后检查。
    """
    from agent.validation.bayesian_surprise import BayesianSurpriseScorer

    state: Dict[str, Any] = {"consec": 0, "ok": 0, "abort": False, "reason": ""}
    orig = BayesianSurpriseScorer._sample_once

    async def patched(self, prompt: str) -> str:
        out = await orig(self, prompt)
        if out == "cannot_comment":
            state["consec"] += 1
            if state["consec"] >= 40 and not state["abort"]:
                state["abort"] = True
                state["reason"] = (
                    f"连续 {state['consec']} 次采样返回 cannot_comment 且成功 0 次。"
                    "可能是余额/密钥问题，也可能是 max_tokens 太小——推理型模型会把"
                    "完成 token 全用在 reasoning 上、content 返回空。先确认 --max-tokens"
                )
        else:
            state["consec"] = 0
            state["ok"] += 1
        return out

    BayesianSurpriseScorer._sample_once = patched
    return state


def is_done(entry: Any) -> bool:
    """判断某题是否**真的**算完了；失败的要重试。

    旧版检查点把失败存成 ``{"per_query": None, "n_assertions": 0,
    "note": "无有效断言"}``（没有 ``failed`` 标记），与「该题本来就没有断言」
    无法靠 ``n_assertions`` 区分——只能看 ``note``。所以这里以 note 为准：
    只有明说「没有断言」的才算完成，其余没有数值的一律重试。
    """
    if not isinstance(entry, dict):
        return False
    if entry.get("failed"):
        return False
    if entry.get("per_query") is not None:
        return True
    return "没有断言" in str(entry.get("note") or "")


async def compute(args) -> int:
    from agent.validation.bayesian_surprise import (
        BayesianSurpriseScorer,
        compute_context_surprise,
    )

    if not RAW.exists():
        print(f"!! 找不到 {RAW}")
        return 1
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    ckpt = load_ckpt()
    factory = build_factory(args)
    state = install_failure_guard()
    scorer = BayesianSurpriseScorer(
        llm_factory=factory, samples=SAMPLES, batch=False, max_tokens=args.max_tokens
    )

    for method in args.methods:
        recs = raw.get(method) or []
        pending = [qi for qi in range(len(recs)) if not is_done(ckpt.get(f"{method}|{qi}"))]
        todo = pending[: args.limit] if args.limit else pending
        print(f"\n=== {method}: 共 {len(recs)} 题，待算 {len(pending)}，本轮算 {len(todo)}")
        t0 = time.time()
        for n, qi in enumerate(todo, 1):
            rec = recs[qi]
            stmts = [
                it.get("statement")
                for it in ((rec.get("audit") or {}).get("items") or [])
                if it.get("statement")
            ]
            if not stmts:
                ckpt[f"{method}|{qi}"] = {
                    "per_query": None,
                    "n_assertions": 0,
                    "note": "该题没有断言",
                }
                save_ckpt(ckpt)
                print(f"  [{n}/{len(todo)}] q{qi}: 无断言，跳过")
                continue
            rep = await compute_context_surprise(
                scorer,
                stmts,
                rec.get("material") or "",
                question=rec.get("query", ""),
                concurrency=CONCURRENCY,
                max_assertions=MAX_ASSERTIONS,
            )
            items = rep.get("items") or []
            # 全部采样都返回 cannot_comment 时，先验与后验都退化成 α=β=1、
            # 均值都是 0.5，差值恒为 0 —— 那是「没算出来」，不是「算出 0」。
            # 用 n_abstain 判掉，否则会把一次失败写成一条以假乱真的 0.0。
            alive = []
            for it in items:
                pr = it.get("prior") or {}
                po = it.get("posterior") or {}
                pr_ok = pr.get("n_abstain", 0) < pr.get("n_samples", 1)
                po_ok = po.get("n_abstain", 0) < po.get("n_samples", 1)
                if pr_ok or po_ok:
                    alive.append(it)
            vals = [
                it["normalized_surprise"]
                for it in alive
                if it.get("normalized_surprise") is not None
            ]
            val = round(sum(vals) / len(vals), 6) if vals else None
            if val is None:
                # 没算出值就标成失败：重跑会重试，不会被当成已完成
                why = (
                    "全部采样均判为弃权（cannot_comment）"
                    if items
                    else (rep.get("note") or "无有效断言")
                )
                ckpt[f"{method}|{qi}"] = {
                    "per_query": None,
                    "n_assertions": 0,
                    "failed": True,
                    "note": why,
                }
            else:
                ckpt[f"{method}|{qi}"] = {"per_query": val, "n_assertions": len(vals)}
            save_ckpt(ckpt)
            el = time.time() - t0
            print(
                f"  [{n}/{len(todo)}] q{qi}: {val}  (断言 {len(vals)}，"
                f"均 {el / n:.1f}s/题，连续失败 {state['consec']})"
            )
            if state["abort"]:
                save_ckpt(ckpt)
                print(f"\n!! 中止：{state['reason']}")
                print(
                    f"!! 检查点已保存（{sum(1 for v in ckpt.values() if isinstance(v, dict) and not v.get('failed'))} 条有效），"
                    "充值后重跑本脚本即从断点继续"
                )
                return 2
    print(f"\n检查点累计 {len(ckpt)} 条 -> {CKPT}")
    return 0


def apply(args) -> int:
    from scripts.evaluate_comparison import build_statistics, write_table6

    if not COMP.exists():
        print(f"!! 找不到 {COMP}")
        return 1
    d = json.loads(COMP.read_text(encoding="utf-8"))
    summary = d["summary"]
    ckpt = load_ckpt()

    # 先查覆盖率：没算全就不许写回，否则会把「只算了几题」的均值当成整列的结果。
    coverage = {}
    for method in TARGETS:
        recs = (summary.get(method) or {}).get("surprise") or {}
        n_total = len(recs.get("per_query") or [])
        ok = sum(1 for qi in range(n_total) if is_done(ckpt.get(f"{method}|{qi}")))
        coverage[method] = (ok, n_total)
    print("覆盖率：" + "，".join(f"{m} {ok}/{n}" for m, (ok, n) in coverage.items()))
    incomplete = [m for m, (ok, n) in coverage.items() if ok < n]
    if incomplete and not args.force:
        print(
            f"!! 未算全（{', '.join(incomplete)}），拒绝写回。"
            "充值后重跑本脚本补齐，或加 --force 强制写入（会带 N/A）"
        )
        return 3

    for method in TARGETS:
        recs = (summary.get(method) or {}).get("surprise") or {}
        per_q = list(recs.get("per_query") or [])
        for qi in range(len(per_q)):
            e = ckpt.get(f"{method}|{qi}")
            per_q[qi] = e["per_query"] if is_done(e) else None
        recs["per_query"] = per_q
        (summary[method] or {})["surprise"] = recs
        nn = [v for v in per_q if v is not None]
        if nn:
            print(f"{method}: 有效 {len(nn)}/{len(per_q)}，均值 {sum(nn) / len(nn):.4f}")
        else:
            print(f"{method}: 无有效值 -> 表中记为 N/A")

    threshold = float((d.get("statistics") or {}).get("threshold") or 0.6)
    stats = build_statistics(summary, threshold, bootstrap=2000)
    out_dir = ROOT / "output" / "table6"
    write_table6(
        summary,
        out_dir / "table6_comparison_table6.md",
        out_dir / "table6_comparison_table6.csv",
        threshold,
        stats,
    )
    d["statistics"] = stats
    COMP.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print("\n--apply 完成，表 6 的 CSV/MD 已刷新")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="表 6 贝叶斯惊奇度断点续跑")
    ap.add_argument("--methods", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--limit", type=int, default=0, help="每种方法本轮最多算几题（试跑用）")
    ap.add_argument(
        "--base-url", default="", help="覆盖端点（默认取 config/.env 的 SILICONFLOW_BASE_URL）"
    )
    ap.add_argument("--model", default="", help="覆盖模型名")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="完成 token 上限；推理型模型必须给足（太小会返回空、判定被读成弃权）",
    )
    ap.add_argument("--apply", action="store_true", help="把检查点写回对比 JSON 并刷新表 6")
    ap.add_argument("--force", action="store_true", help="覆盖率不足时仍写回（不完整的记 N/A）")
    args = ap.parse_args()
    return apply(args) if args.apply else asyncio.run(compute(args))


if __name__ == "__main__":
    raise SystemExit(main())
