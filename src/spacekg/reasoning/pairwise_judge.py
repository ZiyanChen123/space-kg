#!/usr/bin/env python
"""Pairwise blind judging of answers from two arms."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from spacekg.agents.analysis.statistics import (
    bootstrap_ci,
    cohen_kappa,
    kappa_ci,
    sign_test,
)
from spacekg.evalkit.json_utils import extract_json_object

PAIR_PROMPT = """You are comparing two answers to the same space-biology research question.

QUESTION:
{question}
{evidence}
ANSWER A:
{answer_a}

ANSWER B:
{answer_b}

Decide which answer better answers the question. Judge on:
1. mechanistic correctness: does the proposed mechanism follow from established space biology?
2. coverage: does it address every part of the question?
3. grounding: does it avoid unsupported claims and conflating distinct studies?

Ignore length, formatting, confidence and writing style; a longer answer is not better.
If the two answers are equally good or equally flawed, return "tie".
Return ONLY JSON: {{"winner": "A" | "B" | "tie", "reason": "<one short sentence>"}}
"""

GOLD_PAIR_PROMPT = """You compare two anonymous answers to the same space-biology question.
A reference mechanism is given: it names the intermediate factor that connects two entities,
and which paper supports which leg of the chain.

QUESTION:
{question}

REFERENCE MECHANISM:
{gold}

REFERENCE PASSAGES (the evidence the reference mechanism rests on):
{evidence}

ANSWER A:
{answer_a}

ANSWER B:
{answer_b}

Judge which answer better reconstructs the reference MECHANISM. Apply these rules in order:

1. Connected reasoning: does the answer identify an intermediate factor and use it to link the
   two entities? An answer that only describes one side, or that says the information is missing
   when the passages do contain it, is weaker.
2. Direction and relation type: does the answer get the direction right (which entity raises or
   lowers the mediator)? A reversed direction is a serious error.
3. Attribution: does the answer attribute the two legs to two different papers, rather than
   treating the whole chain as coming from one source?
4. Mechanism-level equivalence: an answer naming a factor that sits immediately upstream or
   downstream of the reference mediator on the SAME pathway is NOT automatically wrong — judge
   whether its stated mechanism still connects the two entities correctly. Only a factor on a
   different pathway, or one that breaks the connection, counts as a contradiction.

Do NOT reward an answer merely for repeating the reference mediator's name, and do not penalize
an answer merely for using a different but mechanistically equivalent term.
Ignore length, formatting, confidence and writing style.

Return ONLY JSON: {{"winner": "A" | "B" | "tie", "reason": "<one short sentence>"}}
"""

EVIDENCE_BLOCK = """
MATERIAL USED BY ANSWER A (truncated):
{material_a}

MATERIAL USED BY ANSWER B (truncated):
{material_b}
"""

PROTOCOLS = ("auto", "gold", "own-material")
DEFAULT_EVIDENCE_FIELDS = ("answer_chunk_text", "source_sentences")

def load_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            qid = str(row.get("id") or "")
            if qid:
                rows[qid] = row
    return rows

def build_prompt(
    question: str,
    answer_a: str,
    answer_b: str,
    material_a: Optional[str] = None,
    material_b: Optional[str] = None,
    material_chars: int = 3000,
) -> str:
    evidence = ""
    if material_a is not None and material_b is not None:
        evidence = EVIDENCE_BLOCK.format(
            material_a=(material_a or "(none)")[:material_chars],
            material_b=(material_b or "(none)")[:material_chars],
        )
    return PAIR_PROMPT.format(
        question=question, evidence=evidence, answer_a=answer_a, answer_b=answer_b
    )

def evidence_fields(raw: str) -> Tuple[str, ...]:
    fields = tuple(x.strip() for x in str(raw or "").split(",") if x.strip())
    return fields or DEFAULT_EVIDENCE_FIELDS

def load_chunk_store(chunks_dir: Optional[str]) -> Dict[str, Dict[str, str]]:
    """读 RARE-Get 分块库：``<paper_id>.json`` -> {chunk_id: text}。

    题库里的 ``answer_chunk_text`` 是截断到 3,000 字符的副本，长 chunk 的
    证据句会落在截断之外。给裁判重建原文，避免"参考文块里没有答案"。
    """
    store: Dict[str, Dict[str, str]] = {}
    if not chunks_dir:
        return store
    base = Path(chunks_dir)
    if not base.is_dir():
        return store
    for path in base.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items = data.get("chunks") if isinstance(data, dict) else data
        rows = {}
        for c in items or []:
            if not isinstance(c, dict):
                continue
            cid = str(c.get("chunk_id") or c.get("id") or "")
            if cid:
                rows[cid] = str(c.get("text") or c.get("content") or "")
        store[path.stem] = rows
    return store

def build_gold_evidence(
    gold_row: Dict[str, Any], fields: Sequence[str], max_chars: int = 0
) -> str:
    """从题库行里取参考文块：列表型字段逐条换行，最后按 ``max_chars`` 截断。

    截断必须发生在渲染之后、发给裁判之前：32B 裁判的上下文有限，把整篇 PDF
    塞进去只会换来一个被截断的 JSON 裁决。
    """
    parts: List[str] = []
    for name in fields:
        value = gold_row.get(name)
        if isinstance(value, (list, tuple)):
            text = "\n".join(str(x).strip() for x in value if str(x).strip())
        else:
            text = str(value or "").strip()
        if text:
            parts.append(f"[{name}]\n{text}")
    joined = "\n\n".join(parts)
    if max_chars and len(joined) > max_chars:
        return joined[:max_chars] + "\n...[evidence truncated for the judge]"
    return joined

def build_gold_prompt(
    question: str,
    gold: str,
    evidence: str,
    answer_a: str,
    answer_b: str,
) -> str:
    return GOLD_PAIR_PROMPT.format(
        question=question,
        gold=gold or "(none)",
        evidence=evidence or "(none)",
        answer_a=answer_a,
        answer_b=answer_b,
    )

def parse_verdict(raw: str) -> Tuple[str, str]:
    """把裁判输出收敛成 a / b / tie / error。"""
    data = extract_json_object(raw or "")
    winner = str(data.get("winner") or "").strip().lower()
    reason = str(data.get("reason") or "").strip()[:300]
    if winner in ("a", "answer a", "left"):
        return "a", reason
    if winner in ("b", "answer b", "right"):
        return "b", reason
    if winner in ("tie", "draw", "equal", "both"):
        return "tie", reason
    return "error", reason or "unparsable winner"

def map_winner(winner: str, swapped: bool) -> str:
    """把“第几个位置胜”映射回 a/b；``swapped=True`` 表示 B 被放在前面。"""
    if winner == "a":
        return "b" if swapped else "a"
    if winner == "b":
        return "a" if swapped else "b"
    return winner

async def judge_once(lf: Any, model: str, prompt: str, sem: asyncio.Semaphore,
                     max_tokens: int = 900) -> str:
    """一次裁判调用。

    32B 判官是 R1-distill 一类推理模型：``content`` 可能为空而答案落在
    ``reasoning_content`` 里，取不到就等于整题判错，所以这里显式回退。
    """
    from langchain_core.messages import HumanMessage

    async with sem:
        llm = lf.create(model=model, temperature=0.0, max_tokens=max_tokens,
                        thinking=False)
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        text = str(getattr(resp, "content", resp) or "")
        if not text.strip():
            extra = getattr(resp, "additional_kwargs", None) or {}
            text = str(extra.get("reasoning_content") or "")
        return text

def aggregate(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """只依赖逐题判定结果，便于离线重算与自检。"""
    valid = [r for r in records if r.get("final") in ("a", "b", "tie")]
    wins = sum(1 for r in valid if r["final"] == "a")
    losses = sum(1 for r in valid if r["final"] == "b")
    ties = sum(1 for r in valid if r["final"] == "tie")
    errors = len(records) - len(valid)
    empty_answers = sum(1 for r in valid if r.get("empty_answer"))
    unstable = sum(1 for r in valid if r.get("unstable"))
    scores = [1.0 if r["final"] == "a" else 0.0 if r["final"] == "b" else 0.5
              for r in valid]
    if scores:
        mean = sum(scores) / len(scores)
        lo, hi = bootstrap_ci(scores)
    else:
        mean, lo, hi = None, None, None
    consistent = sum(1 for r in valid if r["order1"] == r["order2"])
    first_a = sum(1 for r in valid if r["order1"] == "a")
    second_a = sum(1 for r in valid if r["order2"] == "a")
    return {
        "n": len(valid),
        "errors": errors,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "empty_answer_decisions": empty_answers,
        "unstable_orders": unstable,
        "win_rate": None if mean is None else round(mean, 4),
        "win_rate_ci95": [None if lo is None else round(lo, 4),
                          None if hi is None else round(hi, 4)],
        "sign_test_p": round(sign_test(wins, losses), 6),
        "order_consistency": round(consistent / len(valid), 4) if valid else None,
        "win_rate_when_a_first": round(first_a / len(valid), 4) if valid else None,
        "win_rate_when_a_second": round(second_a / len(valid), 4) if valid else None,
    }

def add_human(records: Sequence[Dict[str, Any]], human: Dict[str, Dict[str, Any]]
              ) -> Dict[str, Any]:
    """裁判 vs 人工：一致率 + Cohen's κ（三分类 a/b/tie）。"""
    model_labels: List[str] = []
    human_labels: List[str] = []
    for r in records:
        label = human.get(str(r["id"]), {}).get("winner")
        if label is None or r.get("final") not in ("a", "b", "tie"):
            continue
        label = str(label).strip().lower()
        if label not in ("a", "b", "tie"):
            continue
        model_labels.append(r["final"])
        human_labels.append(label)
    stats = cohen_kappa(model_labels, human_labels)
    lo, hi = kappa_ci(model_labels, human_labels)
    stats["kappa_ci95"] = [None if lo is None else round(lo, 4),
                           None if hi is None else round(hi, 4)]
    stats["accuracy"] = (
        round(sum(1 for x, y in zip(model_labels, human_labels) if x == y)
              / len(model_labels), 4)
        if model_labels else None
    )
    return stats

def selftest() -> int:
    """不联网验证聚合规则、κ 与符号检验。"""
    records = []
    for i in range(10):
        if i < 6:
            final, o1, o2 = "a", "a", "a"
        elif i < 8:
            final, o1, o2 = "b", "b", "b"
        else:
            final, o1, o2 = "tie", "a", "b"
        records.append({"id": f"Q{i}", "order1": o1, "order2": o2, "final": final})
    agg = aggregate(records)
    problems = []
    if (agg["wins"], agg["ties"], agg["losses"]) != (6, 2, 2):
        problems.append(f"胜负统计错误：{agg}")
    if abs(agg["win_rate"] - 0.7) > 1e-9:
        problems.append(f"胜率错误：{agg['win_rate']}")
    if abs(agg["order_consistency"] - 0.8) > 1e-9:
        problems.append(f"顺序一致率错误：{agg['order_consistency']}")
    if abs(agg["sign_test_p"] - sign_test(6, 2)) > 1e-5:
        problems.append("符号检验未生效")

    consistent = aggregate([
        {"id": f"Q{i}", "order1": "a", "order2": "a", "final": "a"} for i in range(5)
    ])
    if consistent["order_consistency"] != 1.0 or consistent["wins"] != 5:
        problems.append(f"全一致用例错误：{consistent}")

    swapped = aggregate([{"id": "Q", "order1": "a", "order2": "b", "final": "tie"}])
    if swapped["ties"] != 1 or swapped["wins"] != 0:
        problems.append("顺序不一致未按平局处理")

    kappa = cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "a"])
    if abs(kappa["kappa"] - 0.5) > 1e-9:
        problems.append(f"κ 计算错误：{kappa}")

    if map_winner("a", True) != "b" or map_winner("b", True) != "a":
        problems.append("位置映射错误")
    mixed = aggregate([{"id": "Q", "order1": "error", "order2": "a", "final": "error"}])
    if mixed["errors"] != 1 or mixed["ties"] != 0:
        problems.append(f"混合 error 未被单独计数：{mixed}")
    if parse_verdict('{"winner": "Tie", "reason": "same"}')[0] != "tie":
        problems.append("裁判输出解析错误")

    gold_row = {
        "id": "Q1",
        "question": "What causes bone loss in microgravity?",
        "answer": "Reduced mechanical loading and increased bone resorption.",
        "answer_chunk_text": "# Paper\n\nUnloading suppresses osteoblast activity and raises resorption.",
        "source_sentences": ["Unloading suppresses osteoblast activity."],
    }
    fields = evidence_fields("answer_chunk_text,source_sentences")
    evidence = build_gold_evidence(gold_row, fields, max_chars=0)
    if "[answer_chunk_text]" not in evidence or "[source_sentences]" not in evidence:
        problems.append(f"gold 证据未按字段拼接：{evidence[:120]}")
    clipped = build_gold_evidence(gold_row, fields, max_chars=40)
    if "[evidence truncated" not in clipped or len(clipped) > 40 + 60:
        problems.append(f"gold 证据截断失效：{clipped}")
    p = build_gold_prompt("Q?", "GOLD", evidence, "ANS-A", "ANS-B")
    if "REFERENCE ANSWER" not in p or "GOLD" not in p or "ANS-A" not in p:
        problems.append("gold 提示缺少 gold/答案块")
    swapped = build_gold_prompt("Q?", "GOLD", evidence, "ANS-B", "ANS-A")
    if swapped.index("ANS-B") > swapped.index("ANS-A"):
        problems.append("gold 提示换位未生效")
    if evidence_fields("") != DEFAULT_EVIDENCE_FIELDS:
        problems.append("evidence-source 缺省值错误")

    empty_loss = aggregate([
        {"id": "Q1", "order1": "b", "order2": "b", "final": "b", "empty_answer": True},
        {"id": "Q2", "order1": "a", "order2": "a", "final": "a"},
    ])
    if empty_loss["empty_answer_decisions"] != 1 or empty_loss["losses"] != 1:
        problems.append(f"空答案判负未计数：{empty_loss}")

    if problems:
        for item in problems:
            print(f"[FAIL] {item}")
        return 1
    print("[ok] 聚合、平局规则、κ、符号检验、位置映射全部通过")
    return 0

async def run(args: argparse.Namespace) -> int:
    protocol = args.protocol
    if protocol == "auto":
        protocol = "gold" if args.gold_queries else "own-material"
    if protocol == "gold" and not args.gold_queries:
        raise SystemExit("[fail] gold 口径需要 --gold-queries（题目 + gold 答案 + 参考文块）")

    rows_a = load_rows(Path(args.a))
    rows_b = load_rows(Path(args.b))
    gold_rows = load_rows(Path(args.gold_queries)) if args.gold_queries else {}
    ids = [q for q in rows_a if q in rows_b]
    missing_b = [q for q in rows_a if q not in rows_b]
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        raise SystemExit("[fail] 两份 JSONL 没有共同的 id")
    missing_gold = [q for q in ids if q not in gold_rows] if protocol == "gold" else []
    if protocol == "gold" and not gold_rows:
        raise SystemExit(f"[fail] --gold-queries 没有可读行：{args.gold_queries}")
    if protocol == "gold" and len(missing_gold) == len(ids):
        raise SystemExit(
            f"[fail] --gold-queries 与两份答案没有共同 id（gold {len(gold_rows)} 行，"
            f"待判 {len(ids)} 对），检查题库与运行输出是否同一题集"
        )
    fields = evidence_fields(args.evidence_source)
    chunk_store = load_chunk_store(args.chunk_store)
    if chunk_store:
        print(f"[cfg] chunk store: {len(chunk_store)} papers from {args.chunk_store}",
              flush=True)

    if args.judge_base_url:
        os.environ["LLM_BASE_URL"] = args.judge_base_url
    if args.judge_api_key:
        os.environ["LLM_API_KEY"] = args.judge_api_key
    if args.judge_model:
        os.environ["LLM_MODEL"] = args.judge_model

    from spacekg.agents.llm_factory import LLMFactory, usage_scope

    lf = LLMFactory()
    model = args.judge_model or lf.llm_model
    print(f"[cfg] protocol={protocol} judge={model} base={lf.llm_base_url} "
          f"pairs={len(ids)} concurrency={args.concurrency} "
          f"judge_max_tokens={args.judge_max_tokens}", flush=True)

    human = load_rows(Path(args.human)) if args.human else {}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_path = out_dir / "pairwise.jsonl"
    summary_path = out_dir / "summary.json"

    sem = asyncio.Semaphore(max(1, args.concurrency))
    t0 = time.time()

    async def one(qid: str) -> Dict[str, Any]:
        a = rows_a[qid]
        b = rows_b[qid]
        gold_row = gold_rows.get(qid) or {}
        question = str(
            a.get("question") or b.get("question") or gold_row.get("question") or ""
        )
        ans_a = str(a.get("answer") or "").strip()
        ans_b = str(b.get("answer") or "").strip()
        if not ans_a or not ans_b:
            if args.empty_answer_policy != "lose":
                return {"id": qid, "order1": "error", "order2": "error", "final": "error",
                        "reason1": "empty answer", "reason2": "empty answer"}
            if not ans_a and not ans_b:
                final = "tie"
            elif not ans_a:
                final = "b"
            else:
                final = "a"
            return {"id": qid, "order1": final, "order2": final, "final": final,
                    "empty_answer": True,
                    "reason1": ("empty answer" if not ans_a else "judge not consulted"),
                    "reason2": ("empty answer" if not ans_b else "judge not consulted")}

        if protocol == "gold":
            gold = str(gold_row.get("answer") or "").strip()
            if not gold:
                return {"id": qid, "order1": "error", "order2": "error", "final": "error",
                        "reason1": "no gold answer in --gold-queries",
                        "reason2": "no gold answer in --gold-queries"}
            evidence = ""
            if chunk_store:
                paper = str(a.get("paper_id") or gold_row.get("paper_id") or "")
                cited = [str(x) for x in (gold_row.get("answer_chunk_ids") or [])]
                if cited and paper in chunk_store:
                    rebuilt = "\n".join(chunk_store[paper].get(c, "") for c in cited)
                    evidence = rebuilt
                    if args.evidence_chars and len(evidence) > args.evidence_chars:
                        evidence = (evidence[: args.evidence_chars]
                                    + "\n...[evidence truncated for the judge]")
            if not evidence.strip():
                evidence = build_gold_evidence(gold_row, fields, args.evidence_chars)
            p1 = build_gold_prompt(question, gold, evidence, ans_a, ans_b)
            p2 = build_gold_prompt(question, gold, evidence, ans_b, ans_a)
        else:
            mat_a = str(a.get("material") or "") if args.with_material else None
            mat_b = str(b.get("material") or "") if args.with_material else None
            p1 = build_prompt(question, ans_a, ans_b, mat_a, mat_b, args.material_chars)
            p2 = build_prompt(question, ans_b, ans_a, mat_b, mat_a, args.material_chars)
        async def repeated(prompt: str) -> Tuple[str, List[str], bool]:
            raws = await asyncio.gather(*(
                judge_once(lf, model, prompt, sem, args.judge_max_tokens)
                for _ in range(max(1, args.repeats))
            ))
            labels = [parse_verdict(raw)[0] for raw in raws]
            reasons = [parse_verdict(raw)[1] for raw in raws]
            if not labels:
                return "error", reasons, False
            if len(set(labels)) == 1:
                return labels[0], reasons, False

            # 原来"顺序内不一致即判平局"会把这类噪声全部转成 tie，压低有效样本。
            # 这里取多数；票数完全打平才记 tie，并标记 unstable 供事后统计。
            counts = {lab: labels.count(lab) for lab in set(labels)}
            top = max(counts.values())
            winners = [lab for lab, c in counts.items() if c == top]
            if len(winners) == 1:
                return winners[0], reasons, True
            return "tie", reasons, True

        try:
            (w1, r1, u1), (w2, r2, u2) = await asyncio.gather(
                repeated(p1),
                repeated(p2),
            )
            r1 = r1[0] if isinstance(r1, list) and r1 else ""
            r2 = r2[0] if isinstance(r2, list) and r2 else ""
            unstable = bool(u1 or u2)
        except Exception as exc:
            return {"id": qid, "order1": "error", "order2": "error", "final": "error",
                    "reason1": f"{type(exc).__name__}: {exc}", "reason2": ""}

        m1 = map_winner(w1, swapped=False)
        m2 = map_winner(w2, swapped=True)
        if "error" in (m1, m2):
            final = "error"
        else:
            final = m1 if m1 == m2 else "tie"
        return {
            "id": qid,
            "order1": m1,
            "order2": m2,
            "final": final,
            "reason1": r1,
            "reason2": r2,
            "unstable": unstable,
        }

    with usage_scope() as usage:
        records = await asyncio.gather(*(one(qid) for qid in ids))
    tokens = dict(usage)

    records = list(records)
    summary = aggregate(records)
    summary.update({
        "a": str(Path(args.a)),
        "b": str(Path(args.b)),
        "protocol": protocol,
        "gold_queries": str(Path(args.gold_queries)) if args.gold_queries else "",
        "evidence_source": ",".join(fields) if protocol == "gold" else "",
        "evidence_chars": int(args.evidence_chars) if protocol == "gold" else 0,
        "judge_model": model,
        "judge_base_url": lf.llm_base_url,
        "judge_max_tokens": int(args.judge_max_tokens),
        "empty_answer_policy": args.empty_answer_policy,
        "repeats": int(args.repeats),
        "chunk_store": str(args.chunk_store or ""),
        "with_material": bool(args.with_material) if protocol != "gold" else False,
        "temperature": 0.0,
        "order_rule": "two orders; disagreement counted as tie",
        "missing_in_b": missing_b,
        "missing_gold": missing_gold,
        "tokens": tokens,
        "elapsed_seconds": round(time.time() - t0, 1),
    })
    if human:
        summary["human_agreement"] = add_human(records, human)

    with pair_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    try:
        from spacekg.evalkit import runs as run_store

        run_store.ensure_run(
            out_dir,
            purpose="pairwise",
            command=" ".join(sys.argv),
            extra={
                "comparison": {
                    "a": str(Path(args.a)),
                    "b": str(Path(args.b)),
                    "protocol": protocol,
                    "judge_model": model,
                    "n": summary.get("n"),
                    "win_rate": summary.get("win_rate"),
                }
            },
        )
        run_store.register(out_dir)
    except Exception as exc:
        print(f"[warn] run store 写入失败：{type(exc).__name__}: {exc}", flush=True)

    print(json.dumps({k: summary[k] for k in (
        "n", "errors", "wins", "ties", "losses", "win_rate", "win_rate_ci95",
        "sign_test_p", "order_consistency", "win_rate_when_a_first",
        "win_rate_when_a_second")}, ensure_ascii=False))
    if human:
        print("human:", json.dumps(summary["human_agreement"], ensure_ascii=False))
    print(f"wrote {pair_path} and {summary_path}")
    return 0

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="成对答案比较（双顺序、32B 裁判）")
    ap.add_argument("--a", help="待评估方法的 JSONL（胜=该方法胜）")
    ap.add_argument("--b", help="基线 JSONL")
    ap.add_argument("--out", default="runs/adhoc_pairwise",
                    help="运行目录（runs/<run_id>，内写 pairwise.jsonl + summary.json）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--judge-model", default="DeepSeek-R1-Distill-Qwen-32B")
    ap.add_argument("--judge-base-url", default=None,
                    help="默认沿用 LLM_BASE_URL；集群上指向 32B 的 vLLM /v1")
    ap.add_argument("--judge-api-key", default=None)
    ap.add_argument("--repeats", type=int, default=1,
                    help="每个顺序重复判几次；顺序内不一致记平局，用来量裁判方差")
    ap.add_argument("--judge-max-tokens", type=int, default=900,
                    help="裁判输出上限；推理型 32B 的思考链很长，900~1600 之间取值")
    ap.add_argument("--empty-answer-policy", choices=("error", "lose"), default="error",
                    help="某臂答案为空时：error=该题不计入分母（保守），"
                         "lose=判空答案一方负（图结构消融里 no_seeds 用这个）")
    ap.add_argument("--protocol", choices=PROTOCOLS, default="auto",
                    help="auto=给了 --gold-queries 就用 gold 口径，否则各臂自带材料")
    ap.add_argument("--gold-queries", default=None,
                    help="题库 JSONL（id + answer=gold + 参考文块），gold 口径必填")
    ap.add_argument("--evidence-source", default=",".join(DEFAULT_EVIDENCE_FIELDS),
                    help="gold 口径下取参考文块的字段，按顺序拼接后截断")
    ap.add_argument("--evidence-chars", type=int, default=2500,
                    help="gold 口径下参考文块的字符上限（32B 裁判的安全值）")
    ap.add_argument("--chunk-store", default="",
                    help="RARE-Get 分块目录；给了就按 answer_chunk_ids 重建原文，"
                         "绕过题库里 3,000 字符的副本")
    ap.add_argument("--with-material", action="store_true",
                    help="own-material 口径：把两条臂各自的材料一并给裁判")
    ap.add_argument("--material-chars", type=int, default=3000)
    ap.add_argument("--human", default=None,
                    help="人工偏好 JSONL（id + winner: a/b/tie）")
    ap.add_argument("--selftest", action="store_true", help="不联网自检")
    return ap

def main() -> int:
    args = build_parser().parse_args()
    if args.selftest:
        return selftest()
    if not args.a or not args.b:
        raise SystemExit("[fail] 需要 --a 与 --b")
    return asyncio.run(run(args))

if __name__ == "__main__":
    raise SystemExit(main())
