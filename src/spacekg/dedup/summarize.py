"""Group-level comprehensive descriptions and their JSONL cache."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from spacekg.kg import contracts as C

from .records import iter_jsonl_rows, sha16

logger = logging.getLogger("spacekg.dedup.summarize")

#: 缓存文件名（相对 ``cache_dir``）。
GROUP_SUMMARY_CACHE_FILE = "group_summaries.jsonl"

#: 缓存 key 结构版本：改 key 组成必须改这里，旧行自然失效（不会被新 key 误命中）。
CACHE_KEY_SCHEMA = "dedup-group-summary-key-v2"

CACHE_SIGNATURE = "dedup-group-graphrag-summarize-v2"  # 不透明缓存签名（不是版本号）

SYSTEM_PROMPT = (
    "You are a biomedical knowledge graph curator. "
    "You merge multiple descriptions of the same item into one faithful summary. "
    "Do not invent facts; preserve all distinct information; resolve contradictions "
    "by reporting the disagreement briefly. Output only the summary."
)

PROMPT = """
Item kind: {kind}
{item_context}
Descriptions (each from a different source):
{descriptions}

Write one comprehensive English description that:
1. includes information from every description;
2. resolves contradictions where possible, otherwise states the disagreement briefly;
3. is written in third person and mentions the item name;
4. is at most {max_length} words.

Output only the description.
"""

DEFAULT_MAX_LENGTH = 500
DEFAULT_MAX_INPUT_TOKENS = 4_000

__all__ = [
    "GROUP_SUMMARY_CACHE_FILE",
    "CACHE_SIGNATURE",
    "SYSTEM_PROMPT",
    "PROMPT",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_MAX_INPUT_TOKENS",
    "CACHE_KEY_SCHEMA",
    "GroupSummaryCache",
    "descriptions_of",
    "entity_identity",
    "cache_key",
    "item_context",
    "summarize_group",
]

def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text") or ""))
            else:
                parts.append(str(part))
        content = "".join(parts)
    return str(content or "").strip()

def descriptions_of(
    record: Dict[str, Any],
    member_records: Sequence[Dict[str, Any]],
    obs_by_id: Dict[str, Dict[str, Any]],
) -> List[str]:
    """组成员（含已吸收成员）的不同描述。

    注意不能读 ``unit["source_files"]``：内存态是 index form（只有
    observation_id），描述必须按 ``obs_by_id`` 读。
    """
    seen: set = set()
    out: List[str] = []
    for item in [record, *member_records]:
        for oid in item.get("obs_ids") or []:
            text = str((obs_by_id.get(str(oid)) or {}).get("description") or "").strip()
            if text and text not in seen:
                seen.add(text)
                out.append(text)
    if not out:
        text = str(record.get("description") or "").strip()
        if text:
            out.append(text)
    return sorted(out)

def item_context(
    record: Dict[str, Any],
    member_records: Sequence[Dict[str, Any]] = (),
) -> str:
    """摘要输入里的身份上下文：名称/类型/别名/本体 id/成员名。"""
    ontology = ", ".join(sorted(record.get("ontology_ids") or [])) or "none"
    aliases = ", ".join(list(dict.fromkeys(str(x) for x in (record.get("aliases") or [])))[:30])
    members = [
        f"{item.get('name')} [{item.get('type')}]"
        for item in [record, *member_records]
        if str(item.get("name") or "").strip()
    ]
    lines = [
        f"Entity: {record.get('name') or ''}",
        f"Type: {record.get('type') or 'Other'}",
        f"Aliases: {aliases or 'none'}",
        f"Ontology id: {ontology}",
    ]
    if members:
        lines.append("Members (all merged records): " + "; ".join(list(dict.fromkeys(members))[:60]))
    return "\n".join(lines)

def entity_identity(
    record: Dict[str, Any],
    obs_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """缓存 key 里的实体身份：canonical name / type / ontology ids。

    **刻意不含 unit id**：重新 resolve 时 unit id 会变，但同一实体的身份不变，
    缓存仍应可复用；而不同实体即使描述集合完全相同（模板化描述），
    只要有不同名字就会得到不同的 key，不会串用摘要（prompt 要求写实体名）。
    字段缺省时依次回退 ``record`` → ``canonical`` → ``identity``，再用
    ``obs_by_id`` 从观测的 ``normalization.ontology_id`` 补齐。
    """
    identity = record.get("identity") or {}
    canonical = record.get("canonical") or {}
    name = (
        record.get("name")
        or canonical.get("name")
        or identity.get("name_key")
        or ""
    )
    etype = (
        record.get("type")
        or identity.get("type")
        or canonical.get("type")
        or ""
    )
    ontology = record.get("ontology_ids")
    if ontology is None and obs_by_id is not None:
        obs_ids = list(record.get("obs_ids") or record.get("observations") or [])
        ontology = sorted(
            {
                str((obs_by_id.get(str(oid)) or {}).get("normalization", {}).get("ontology_id") or "").strip()
                for oid in obs_ids
            }
            - {""}
        )
    return {
        "name": C.name_key(str(name)),
        "type": C.canonical_type(str(etype)),
        "ontology_ids": sorted(str(value) for value in (ontology or []) if str(value)),
    }

def cache_key(
    descriptions: Sequence[str],
    *,
    identity: Optional[Dict[str, Any]] = None,
    model: str = "",
    prompt_version: str = CACHE_SIGNATURE,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> str:
    """缓存 key：实体身份 + 成员描述集合 + 模型 + prompt 版本（+ 影响输出的 max_length）。"""
    payload = {
        "schema": CACHE_KEY_SCHEMA,
        "entity": identity or {},
        "descriptions": sorted(str(x) for x in descriptions),
        "model": str(model or ""),
        "prompt_version": str(prompt_version),
        "max_length": int(max_length),
        "kind": "entity",
    }
    return sha16(json.dumps(payload, ensure_ascii=False, sort_keys=True))

class GroupSummaryCache:
    """组描述缓存：JSONL，key 含实体身份 + 成员描述集合 + 模型 + prompt 版本。"""

    def __init__(self, path: str | Path, *, refresh: bool = False):
        from spacekg.kg.storage import resolve_path

        self.path = resolve_path(path)
        self._data: Dict[str, Dict[str, Any]] = {}
        self._fh: Any = None
        if refresh:
            return
        for row in iter_jsonl_rows(self.path):
            key = str(row.get("k") or "")
            summary = str(row.get("summary") or "")
            if key and summary:
                self._data[key] = row

    def get(self, key: str) -> Optional[str]:
        row = self._data.get(key)
        if not row:
            return None
        summary = str(row.get("summary") or "")
        return summary or None

    def put(self, key: str, summary: str, meta: Optional[Dict[str, Any]] = None) -> None:
        row = {"k": key, "summary": summary, **(meta or {})}
        self._data[key] = row
        if self._fh is None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = self.path.open("a", encoding="utf-8", newline="\n")
            except OSError as exc:  # pragma: no cover
                logger.warning("[dedup] group summary cache open failed: %s", exc)
                return
        try:
            self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._fh.flush()
        except OSError as exc:  # pragma: no cover
            logger.warning("[dedup] group summary cache write failed: %s", exc)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:  # pragma: no cover
                pass
            self._fh = None

# --------------------------------------------------------------------------- #
# 摘要调用
# --------------------------------------------------------------------------- #
def _pack_chunks(descriptions: Sequence[str], budget: int, overhead: int) -> List[List[str]]:
    from spacekg.agents.llm_factory import estimate_tokens

    chunks: List[List[str]] = []
    current: List[str] = []
    used = overhead
    for text in descriptions:
        size = estimate_tokens(text) + 4
        if current and used + size > budget:
            chunks.append(current)
            current = [text]
            used = overhead + size
        else:
            current.append(text)
            used += size
    if current:
        chunks.append(current)
    return chunks or [[]]

async def _call_llm(
    llm: Any,
    context: str,
    descriptions: Sequence[str],
    *,
    max_length: int,
    call_counter: Optional[Dict[str, int]] = None,
) -> str:
    prompt = PROMPT.format(
        kind="entity",
        item_context=context,
        descriptions=json.dumps(list(descriptions), ensure_ascii=False, indent=1),
        max_length=max_length,
    )
    response = await llm.ainvoke(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
    )
    if call_counter is not None:
        call_counter["calls"] = int(call_counter.get("calls") or 0) + 1
    text = _response_text(response)
    if not text:
        raise RuntimeError("LLM returned an empty comprehensive description")
    return text

async def _summarize_descriptions(
    llm: Any,
    context: str,
    descriptions: Sequence[str],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    call_counter: Optional[Dict[str, int]] = None,
) -> str:
    from spacekg.agents.llm_factory import estimate_tokens

    overhead = estimate_tokens(PROMPT) + 200
    chunks = _pack_chunks(descriptions, int(max_input_tokens), overhead)
    summaries = [
        await _call_llm(llm, context, chunk, max_length=max_length, call_counter=call_counter)
        for chunk in chunks
    ]
    while len(summaries) > 1:
        next_round = [
            await _call_llm(llm, context, chunk, max_length=max_length, call_counter=call_counter)
            for chunk in _pack_chunks(summaries, int(max_input_tokens), overhead)
        ]
        if len(next_round) == len(summaries) and len(next_round) > 1:
            pairs = [next_round[i : i + 2] for i in range(0, len(next_round), 2)]
            next_round = [
                await _call_llm(
                    llm, context, pair, max_length=max_length, call_counter=call_counter
                )
                for pair in pairs
            ]
        summaries = next_round
    return summaries[0]

async def summarize_group(
    group_id: str,
    record: Dict[str, Any],
    member_records: Sequence[Dict[str, Any]],
    obs_by_id: Dict[str, Dict[str, Any]],
    *,
    llm: Any,
    cache: Optional[GroupSummaryCache] = None,
    model: str = "",
    prompt_version: str = CACHE_SIGNATURE,
    max_length: int = DEFAULT_MAX_LENGTH,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    sem: Optional[asyncio.Semaphore] = None,
    refresh_cache: bool = False,
    call_counter: Optional[Dict[str, int]] = None,
) -> Tuple[str, bool]:
    """返回 ``(comprehensive_description, from_cache)``。

    组内没有任何描述时返回 ``("", False)`` 且不调 LLM（上层用锚点描述兜底）。
    ``call_counter`` 可选：累加**真实**底层 LLM 调用次数（分块/多轮归并都算），
    供成本统计使用（一次摘要请求可能是多次调用）。
    """
    descriptions = descriptions_of(record, member_records, obs_by_id)
    if not descriptions:
        return "", False
    identity = entity_identity(record, obs_by_id)
    key = cache_key(
        descriptions,
        identity=identity,
        model=model,
        prompt_version=prompt_version,
        max_length=max_length,
    )
    if cache is not None and not refresh_cache:
        cached = cache.get(key)
        if cached:
            return cached, True

    context = item_context(record, member_records)
    if sem is not None:
        async with sem:
            summary = await _summarize_descriptions(
                llm,
                context,
                descriptions,
                max_length=max_length,
                max_input_tokens=max_input_tokens,
                call_counter=call_counter,
            )
    else:
        summary = await _summarize_descriptions(
            llm,
            context,
            descriptions,
            max_length=max_length,
            max_input_tokens=max_input_tokens,
            call_counter=call_counter,
        )
    if cache is not None:
        cache.put(
            key,
            summary,
            {
                "kind": "entity",
                "id": str(group_id),
                "identity": identity,
                "descriptions": len(descriptions),
                "model": str(model or ""),
                "prompt_version": prompt_version,
                "max_length": int(max_length),
                "created_at": _now_iso(),
            },
        )
    return summary, False

def _now_iso() -> str:
    from spacekg.kg.contracts import now_iso

    return now_iso()