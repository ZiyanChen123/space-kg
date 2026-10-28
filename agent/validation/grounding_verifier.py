"""来源忠实度核验器：知识单元是否忠实于它自己的来源分块。

契约
----
- 判定：faithful / partially_faithful / unfaithful / not_in_passage；后两者附错误类型。
- 不调用工具：只依据贴进来的来源分块，因此没有工具协议失败这一路径。
- 测的是**抽取忠实度**（模型有没有读错/抽错/编造自己的输入），不是事实真伪。
- 判定词表用英文，与提示词、KG 内容同一口径；下游只认 ``VERDICT_TO_COLUMN`` 映射出的列名。

CLI（``scripts/kg/verify_grounding.py``）与 web 共用本模块，避免两套口径。
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

VERDICTS = ("faithful", "partially_faithful", "unfaithful", "not_in_passage")
ERR_TYPES = (
    "fabricated",
    "misattributed",
    "reversed_direction",
    "wrong_type_or_argument",
    "overgeneralized",
)
#: 界面/表 5 的四个计数列（把四类判定映射到既有列名，避免前端大改）
VERDICT_TO_COLUMN = {
    "faithful": "correct",
    "partially_faithful": "partial",
    "unfaithful": "incorrect",
    "not_in_passage": "unknown",
}

PROMPT = """You check whether a knowledge unit is faithful to its source text.

You are given (a) a source passage, and (b) one knowledge unit extracted from it.
Decide whether the passage itself states the unit, exactly as extracted.

Verdicts (choose exactly one):
- "faithful": the passage states it, with the same arguments, direction and qualifiers.
- "partially_faithful": mostly right but something is off (direction, argument, or a dropped qualifier).
- "unfaithful": the passage contradicts it, or states something different.
- "not_in_passage": the passage does not bear on it at all.

Error type (only when verdict is partially_faithful/unfaithful; else empty):
  fabricated | misattributed | reversed_direction | wrong_type_or_argument | overgeneralized

Cite the supporting span: copy the exact substring of the passage that decides your
judgement (verbatim, no paraphrase). If nothing decides it, leave empty.

Reply with JSON only:
{{"verdict": "<faithful|partially_faithful|unfaithful|not_in_passage>", "error_type": "<one of the five or empty>",
  "span": "<verbatim substring of the passage, or empty>", "reason": "<one short sentence>"}}

--- SOURCE PASSAGE ---
{passage}

--- KNOWLEDGE UNIT ---
{unit}
"""


@dataclass
class GroundingConfig:
    sample: int = 12
    seed: int = 42
    types: Sequence[str] = ("binary", "hyperedge")
    concurrency: int = 3
    passage_chars: int = 6000


def env_endpoint(
    cli_args: Any = None,
    default_base: str = "http://gpu01:11434/v1",
    default_model: str = "qwen3.5:9b",
):
    """解析裁判端点：命令行参数 > config/.env 的 SILICONFLOW_* > 本地默认。

    CLI 与 web 共用这一处，避免每个脚本各抄一份解析逻辑。
    """
    from ..llm_factory import LLMEndpoint

    env: Dict[str, str] = {}
    env_file = Path(__file__).resolve().parents[2] / "config" / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    get = (lambda k: getattr(cli_args, k, None)) if cli_args is not None else (lambda k: None)
    return LLMEndpoint(
        base_url=get("base_url")
        or env.get("SILICONFLOW_BASE_URL")
        or env.get("LLM_BASE_URL")
        or default_base,
        api_key=get("api_key") or env.get("SILICONFLOW_API_KEY") or env.get("LLM_API_KEY"),
        model=get("model") or env.get("SILICONFLOW_MODEL") or env.get("LLM_MODEL") or default_model,
    )


def unit_text(item: Dict[str, Any], kind: str) -> str:
    if kind == "binary":
        return f"({item.get('head')}) --[{item.get('relation')}]--> ({item.get('tail')})"
    ents = ", ".join(item.get("entities") or [])
    return f"({ents}) -> {item.get('description')}"


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def pick_items(kg_data: Dict[str, Any], cfg: GroundingConfig) -> List[Dict[str, Any]]:
    """抽样待核验条目。sample=0 表示全量。"""
    out: List[Dict[str, Any]] = []
    for kind, key in (("binary", "binary_relations"), ("hyperedge", "hyperedges")):
        if kind not in cfg.types:
            continue
        items = list(kg_data.get(key) or [])
        rng = random.Random(cfg.seed + (0 if kind == "binary" else 1))
        if cfg.sample and cfg.sample < len(items):
            items = rng.sample(items, cfg.sample)
        out.extend({"kind": kind, "item": it} for it in items)
    return out


async def verify_items(
    client, model: str, records: List[Dict[str, Any]], store, cfg: GroundingConfig, on_record=None
) -> List[Dict[str, Any]]:
    """逐条核验。on_record(rec) 在每条完成后回调（用于落盘/进度）。"""
    sem = asyncio.Semaphore(max(1, cfg.concurrency))

    async def one(rec: Dict[str, Any]) -> Dict[str, Any]:
        item, kind = rec["item"], rec["kind"]
        unit = unit_text(item, kind)
        row: Dict[str, Any] = {
            "kind": kind,
            "unit": unit,
            "n_sources": len(item.get("source_files") or []),
            "source_files": item.get("source_files"),
            "verdict": None,
            "error_type": "",
            "span": "",
            "reason": "",
            "error": None,
            "span_verified": None,
            "chunk_source": None,
            "chunk_index": None,
        }
        if store is None:
            row.update(
                verdict="not_in_passage",
                error="no_chunk_store",
                reason="分块缓存不可用（data/processed/chunks 缺该后缀）",
            )
            return row
        try:
            res = store.get_for_item(item)
        except Exception as exc:
            row.update(verdict="not_in_passage", error=f"分块回溯失败: {type(exc).__name__}"[:200])
            return row
        if not res.found:
            row.update(
                verdict="not_in_passage",
                error="no_chunk",
                reason="分块缓存里找不到该条目的来源（非模型判定）",
            )
            return row
        chunk = res.found[0]
        passage = chunk.text
        row["chunk_source"], row["chunk_index"] = chunk.source_file, chunk.chunk_index
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    temperature=0.0,
                    messages=[
                        {
                            "role": "user",
                            "content": PROMPT.format(
                                passage=passage[: cfg.passage_chars], unit=unit
                            ),
                        }
                    ],
                )
                text = (resp.choices[0].message.content or "").strip()
                s, e = text.find("{"), text.rfind("}")
                data = json.loads(text[s : e + 1]) if s >= 0 else {}
                v = str(data.get("verdict") or "").strip()
                row["verdict"] = v if v in VERDICTS else "unparsed"
                et = str(data.get("error_type") or "").strip()
                row["error_type"] = et if et in ERR_TYPES else ""
                row["span"] = str(data.get("span") or "")[:300]
                row["reason"] = str(data.get("reason") or "")[:200]
                row["span_verified"] = (
                    (_norm(row["span"]) in _norm(passage)) if row["span"] else None
                )
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return row

    rows: List[Dict[str, Any]] = []
    for coro in asyncio.as_completed([one(r) for r in records]):
        row = await coro
        rows.append(row)
        if on_record:
            on_record(row)
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """既有列名（correct/partial/incorrect/unknown/weighted_correctness）+
    新口径（判定分布、错误类型分布、支撑片段校验率），供表 5 与界面共用。"""
    cols = {"sample_size": 0, "correct": 0, "partial": 0, "incorrect": 0, "unknown": 0}
    by_verdict: Dict[str, int] = {}
    by_error: Dict[str, int] = {}
    by_kind: Dict[str, Dict[str, int]] = {}
    span_ok = span_all = 0
    no_chunk = 0
    for r in rows:
        cols["sample_size"] += 1
        col = VERDICT_TO_COLUMN.get(str(r.get("verdict")))
        if col:
            cols[col] += 1
        by_verdict[str(r.get("verdict"))] = by_verdict.get(str(r.get("verdict")), 0) + 1
        if r.get("error_type"):
            by_error[r["error_type"]] = by_error.get(r["error_type"], 0) + 1
        by_kind.setdefault(str(r.get("kind")), {})
        by_kind[str(r.get("kind"))][str(r.get("verdict"))] = (
            by_kind[str(r.get("kind"))].get(str(r.get("verdict")), 0) + 1
        )
        if r.get("error") == "no_chunk":
            no_chunk += 1
        if r.get("span_verified") is not None:
            span_all += 1
            span_ok += 1 if r["span_verified"] else 0
    n = max(cols["sample_size"], 1)
    cols["weighted_correctness"] = round((cols["correct"] + 0.5 * cols["partial"]) / n, 4)
    return {
        "counts": cols,
        "by_verdict": by_verdict,
        "by_error_type": by_error,
        "by_kind": by_kind,
        "span_verified": {"ok": span_ok, "total": span_all},
        "no_chunk": no_chunk,
    }


async def run_grounding(
    kg_data: Dict[str, Any],
    endpoint,
    cfg: GroundingConfig,
    chunk_suffix: Optional[str] = None,
    on_record=None,
) -> Dict[str, Any]:
    """入口：kg_data 为已加载的图谱 dict；endpoint 提供 base_url/api_key/model。"""
    from openai import AsyncOpenAI

    from ..reasoning.chunk_store import ChunkStore

    suffix = chunk_suffix or (kg_data.get("metadata") or {}).get("cache_suffix") or None
    store = None
    try:
        store = ChunkStore(cache_suffix=suffix or None)
    except Exception:
        store = None
    client = AsyncOpenAI(
        base_url=getattr(endpoint, "base_url", None) or "http://127.0.0.1:11434/v1",
        api_key=getattr(endpoint, "api_key", None) or "EMPTY",
    )
    records = pick_items(kg_data, cfg)
    rows = await verify_items(
        client, getattr(endpoint, "model", "") or "", records, store, cfg, on_record=on_record
    )
    out = summarize(rows)
    out.update({"model": getattr(endpoint, "model", ""), "cache_suffix": suffix, "records": rows})
    return out
