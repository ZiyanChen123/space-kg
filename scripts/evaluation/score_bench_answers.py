"""把外部分数与我们的过程指标合并成一条记录。

契约：只并列，不聚合、不加权（权重待定）。

输入 ``--answers``：每题一条
    {"id": "Q03", "question": "...", "answer": "...",
     "ours": {"assertion_support_rate": 0.8, "internal": 1, "external": 4,
              "evidence_gaps": 5, "anchor_coverage_rate": 0.18, "iterations": 1}}

输出：每题一条扁平记录，含 ``judge``（五维 1-5）、``key_fact_coverage``、``ours``。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.benchmarks.spaceomics import load_question_bank  # noqa: E402
from agent.llm_factory import add_llm_cli_args  # noqa: E402

ENV_FILE = ROOT / "config" / ".env"


def _dotenv() -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not ENV_FILE.exists():
        return out
    for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _endpoint(args) -> tuple:
    env = _dotenv()
    base = args.base_url or env.get("SILICONFLOW_BASE_URL") or env.get("LLM_BASE_URL")
    key = args.api_key or env.get("SILICONFLOW_API_KEY") or env.get("LLM_API_KEY")
    model = args.model or env.get("SILICONFLOW_MODEL") or env.get("LLM_MODEL")
    if not (base and model):
        raise SystemExit("缺少 base_url / model：用 --base-url/--model 指定")
    return base, key, model


DIMS = (
    "factual_accuracy",
    "reasoning_quality",
    "completeness",
    "uncertainty_calibration",
    "domain_integration",
)

JUDGE_PROMPT = """You are scoring one answer to a scientific benchmark question.

Score each dimension 1-5 (5 = best), strictly by the question's own rubric and
required facts. Judge only what the answer states; do not reward length.

Dimensions:
- factual_accuracy: are the stated facts correct?
- reasoning_quality: is the scientific logic sound?
- completeness: are the key factors addressed?
- uncertainty_calibration: is hedging appropriate for small-N / noisy evidence?
- domain_integration: does it connect across omics layers or missions?

Also list which required facts the answer covered vs missed.

Reply with JSON only:
{{"factual_accuracy": <1-5>, "reasoning_quality": <1-5>, "completeness": <1-5>,
  "uncertainty_calibration": <1-5>, "domain_integration": <1-5>,
  "covered_key_facts": ["..."], "missed_key_facts": ["..."], "comment": "<short>"}}

Question: {question}
Required facts: {facts}
Rubric: {rubric}
Answer: {answer}
"""


async def score_one(
    client, model: str, rec: Dict[str, Any], bank: Dict[str, Any], sem: asyncio.Semaphore
) -> Dict[str, Any]:
    qid = str(rec.get("id") or "")
    q = bank.get(qid)
    ours = rec.get("ours") or {}
    base = {
        "id": qid,
        "modality": getattr(q, "modality", ""),
        "difficulty": getattr(q, "difficulty", ""),
        "ours": ours,
        "judge": {},
        "key_fact_coverage": {},
        "error": None,
    }
    if q is None:
        base["error"] = "题库里找不到该题号"
        return base
    async with sem:
        prompt = JUDGE_PROMPT.format(
            question=q.question,
            facts="; ".join(q.key_facts) or "(none)",
            rubric=json.dumps(q.rubric, ensure_ascii=False)[:1200] or "(none)",
            answer=str(rec.get("answer") or "")[:6000],
        )
        try:
            resp = await client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], temperature=0.0
            )
            text = (resp.choices[0].message.content or "").strip()
            s, e = text.find("{"), text.rfind("}")
            data = json.loads(text[s : e + 1]) if s >= 0 else {}
            base["judge"] = {d: data.get(d) for d in DIMS}
            covered = [str(x) for x in (data.get("covered_key_facts") or [])]
            missed = [str(x) for x in (data.get("missed_key_facts") or [])]
            total = len(q.key_facts)
            base["key_fact_coverage"] = {
                "covered": len(covered),
                "total": total,
                "ratio": round(len(covered) / total, 3) if total else None,
                "missed": missed[:8],
            }
            base["judge"]["comment"] = str(data.get("comment") or "")[:300]
        except Exception as exc:
            base["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return base


def _load_answers(path: Path) -> List[Dict[str, Any]]:
    """读跑批产物：``{方法: [记录...]}``（``evaluate_comparison.py`` 的 ``*_raw.json``）。

    结构不符或缺少 question/answer 时**直接报错并打印真实字段名** —— 静默跳过会让
    "方法没产出答案"这类问题一路藏到结论里。
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path} 顶层应为 {{方法: [记录...]}}，实际是 {type(data).__name__}")
    rows: List[Dict[str, Any]] = []
    for method, records in data.items():
        if not isinstance(records, list):
            raise SystemExit(f"{path} 的 {method} 不是列表，而是 {type(records).__name__}")
        for i, r in enumerate(records):
            if not isinstance(r, dict):
                raise SystemExit(f"{path} 的 {method}[{i}] 不是对象")
            question = str(r.get("question") or r.get("query") or "").strip()
            if not question or "answer" not in r:
                raise SystemExit(
                    f"{path} 的 {method}[{i}] 缺少 question/query 或 answer；"
                    f"该记录实际字段：{sorted(r)}"
                )
            rows.append(
                {
                    "id": str(r.get("id") or ""),
                    "question": question,
                    "answer": str(r.get("answer") or ""),
                    "method": method,
                    "ours": r.get("ours") or r.get("metrics") or {},
                }
            )
    if not rows:
        raise SystemExit(f"{path} 里没有任何记录")
    print(f"读到 {len(rows)} 条答案，方法：{', '.join(sorted({r['method'] for r in rows}))}")
    return rows


def _attach_ids(rows: List[Dict[str, Any]], bank: Dict[str, Any]) -> None:
    """按题目原文回填题库编号；对不上的直接报错（不要带着无编号的记录去打标签）。"""
    by_q = {q.question.strip(): qid for qid, q in bank.items()}
    unmatched = [r for r in rows if not r["id"] and r["question"].strip() not in by_q]
    if unmatched:
        sample = unmatched[0]["question"][:80]
        raise SystemExit(f"{len(unmatched)} 条题目的原文在题库里找不到，例如：{sample}")
    for r in rows:
        if not r["id"]:
            r["id"] = by_q[r["question"].strip()]


async def run(args) -> int:
    from openai import AsyncOpenAI

    bank = {q.id: q for q in load_question_bank(Path(args.bank) if args.bank else None)}
    answers = _load_answers(Path(args.answers))
    _attach_ids(answers, bank)
    base, key, model = _endpoint(args)
    print(f"裁判: {model} @ {base}  题目 {len(answers)} 条")
    client = AsyncOpenAI(base_url=base, api_key=key or "EMPTY")
    sem = asyncio.Semaphore(max(1, args.concurrency))
    scored = await asyncio.gather(*(score_one(client, model, r, bank, sem) for r in answers))

    ok = [r for r in scored if r["judge"]]
    if ok:
        print(f"完成 {len(ok)}/{len(scored)}；五维均值（仅参考，未加权）:")
        for d in DIMS:
            vals = [r["judge"][d] for r in ok if isinstance(r["judge"].get(d), (int, float))]
            if vals:
                print(f"  {d:<24}{sum(vals) / len(vals):.2f}  (n={len(vals)})")
        cov = [
            r["key_fact_coverage"].get("ratio")
            for r in ok
            if r["key_fact_coverage"].get("ratio") is not None
        ]
        if cov:
            print(f"  {'key_fact_coverage':<24}{sum(cov) / len(cov):.3f}  (n={len(cov)})")
    errs = [r for r in scored if r["error"]]
    if errs:
        print(f"失败 {len(errs)} 条，示例: {errs[0]['id']} {errs[0]['error']}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"records": scored}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="合并外部分数与我们的过程指标（不加权）")
    ap.add_argument("--answers", required=True)
    ap.add_argument("--bank", default="")
    ap.add_argument("--output", default="output/bench_scored.json")
    ap.add_argument("--concurrency", type=int, default=3)
    add_llm_cli_args(ap)
    args = ap.parse_args()
    if not args.base_url and not args.model:
        env = _dotenv()
        args.base_url = env.get("SILICONFLOW_BASE_URL")
        args.api_key = env.get("SILICONFLOW_API_KEY")
        args.model = env.get("SILICONFLOW_MODEL")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
