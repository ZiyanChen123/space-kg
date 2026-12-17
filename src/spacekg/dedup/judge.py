"""LLM adjudication of entity-merge candidates (A/B/C/D decisions)."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from spacekg.agents.core.cache_identity import model_tag
from spacekg.evalkit.json_utils import extract_json_object

from .records import sha16

logger = logging.getLogger("spacekg.dedup.judge")

#: prompt 版本（写进决策缓存 key；改 prompt 必须改这里）。
CACHE_SIGNATURE = "dedup-group-abcd-v1"  # 不透明缓存签名（不是版本号）：改提示词才变

JUDGE_SYSTEM = """You are a biomedical knowledge-graph deduplication curator.
You receive ONE ENTITY GROUP (its name, type, aliases, ontology ids and a COMPREHENSIVE
DESCRIPTION synthesized from every member description of that group) and a list of
CANDIDATE entities.

Rules about descriptions (apply before anything else):
- Different descriptions do NOT make entities different.
- Similar descriptions do NOT make entities the same.
- Judge identity from names, types, aliases, ontology ids and the comprehensive group
  description, never from description wording alone.

Identity test (apply before choosing a label):
Ask: "Would a domain expert say these two NAMES refer to the exact same entity, so that
either name could replace the other in a sentence without changing the meaning?"
If one is broader, narrower, a subtype, a supertype, a part, an example, a family member,
a measurement of the object, or merely related, the test FAILS.

Evidence rules:
- Same type is NOT required: type labels are noisy, and a type mismatch alone is neither
  evidence for nor against sameness.
- A shared ontology id is strong evidence of sameness; conflicting ontology ids mean
  different entities.
- An acronym or alias counts only if the expansion is explicitly present in the names,
  aliases, or ontology ids.
- Spelling/typographic variants of the same name are the same entity: Greek letters
  (TGF-beta1 / TGF-β1), hyphens, spacing, case, plural forms.
- The group may already contain several absorbed member names; do not become more
  permissive just because the group is large.

Decision labels:
A = same entity; the candidate is consistent with the group description.
B = same entity; the candidate adds a genuinely new property of that same entity (not a
    different level of granularity).
C = same entity; descriptions differ in wording or viewpoint, but the identity test passes.
D = not the same entity. D includes, without exception:
    - subtype or supertype: "naive B cells" vs "B cells"; "CD16+ monocytes" vs "monocytes"
    - same family, different member: "CCL8" vs "CXCL8"; "TGF-beta1" vs "TGF-beta3"
    - molecule vs pathway/process: "interferon" vs "interferon signaling"
    - measurement vs object: "bone formation rate" vs "bone formation pathway"
    - model/condition vs the phenomenon it models: "hindlimb unloading" vs "microgravity"
    - a part/whole, an example, an experimental context, or insufficient evidence
D also includes "unsure". If the identity test does not clearly pass, choose D.
Never merge on shared words, shared type, or similar descriptions alone.
Contradiction warning: if, while reasoning, you conclude that one name is a subtype,
superset, broader/narrower term, or differs in level of granularity, the answer MUST be D.

Return ONLY JSON:
{"decisions":[{"u":"U1","decision":"A|B|C|D","reason":"short reason naming the relation","confidence":0.0}]}
"""

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
_SUBSUMPTION_HINTS = [
    r"subset of", r"narrower term", r"broader term", r"broader concept", r"broader process",
    r"broader phenomenon", r"general term", r"general concept", r"general category",
    r"generic term", r"generic category", r"specific instance of", r"specific aspect of",
    r"specific subtype of", r"specific isoform of", r"specific member of",
    r"member of the family", r"family member", r"a member of (the|this) (family|class|group|set)",
    r"encompass", r"encompasses", r"subsume", r"subsumes", r"falls under",
    r"falls into", r"is a (subtype|subclass|type|form|kind|category|member) of",
    r"include[ds]? the (general|broader|wider|larger)",
]
_SUBSUMPTION_RE = re.compile("|".join(rf"\b{x}\b" for x in _SUBSUMPTION_HINTS), re.I)

_ALIAS_EVIDENCE_HINTS = [
    r"shared ontology", r"same ontology", r"ontology id", r"identical ontology",
    r"\bMESH\b", r"CHEBI", r"SNOMEDCT", r"\bGO\b", r"UniProt", r"NCBITaxon", r"hgnc",
    r"\balias\b", r"standard alias", r"standard shorthand", r"same identifier", r"same id",
    r"acronym", r"abbreviation", r"expansion", r"same name", r"short name for",
    r"spelling", r"typographic variant", r"italian", r"case/ plural",
]
_ALIAS_EVIDENCE_RE = re.compile("|".join(_ALIAS_EVIDENCE_HINTS), re.I)

def subsumption_reason(reason: str) -> bool:
    """reason 是否断言了两个概念之间的层级/包含关系（而非同物不同表述）。"""
    return bool(_SUBSUMPTION_RE.search(reason or ""))

def has_alias_evidence(reason: str) -> bool:
    """reason 是否提供了足以推翻'层级关系'的强等价证据（共享 id / 别名 / 同义）。"""
    return bool(_ALIAS_EVIDENCE_RE.search(reason or ""))

# --------------------------------------------------------------------------- #
# prompt 组装
# --------------------------------------------------------------------------- #
def _alias_text(record: Dict[str, Any], limit: int = 20) -> str:
    values = [str(x) for x in (record.get("aliases") or []) if str(x).strip()]
    return ", ".join(list(dict.fromkeys(values))[:limit]) or "none"

def group_block(
    record: Dict[str, Any],
    comprehensive: str,
    member_names: Sequence[str] = (),
) -> str:
    """组的判同材料：身份字段 + 全面描述 + 已吸收成员。"""
    ontology = ", ".join(str(x) for x in (record.get("ontology_ids") or []) if str(x).strip())
    lines = [
        "GROUP PROFILE",
        f"NAME: {record.get('name') or ''}",
        f"TYPE: {record.get('type') or 'Other'}",
        f"ALIASES: {_alias_text(record)}",
        f"ONTOLOGY IDS: {ontology or 'none'}",
        f"COMPREHENSIVE DESCRIPTION: {comprehensive or 'not available'}",
    ]
    members = [str(x) for x in member_names if str(x).strip()]
    if members:
        lines.append("ABSORBED MEMBERS: " + "; ".join(list(dict.fromkeys(members))[:40]))
    return "\n".join(lines)

def candidate_block(index: int, record: Dict[str, Any]) -> str:
    """候选判同材料：名/类型/别名/本体 id；描述只作 context。"""
    ontology = ", ".join(str(x) for x in (record.get("ontology_ids") or []) if str(x).strip())
    description = str(record.get("description") or "").replace("\n", " ")[:400]
    return (
        f"U{index}. CANDIDATE\n"
        f"name: {record.get('name') or ''}\n"
        f"type: {record.get('type') or 'Other'}\n"
        f"aliases: {_alias_text(record)}\n"
        f"ontology ids: {ontology or 'none'}\n"
        f"description (context only): {description or 'not available'}"
    )

def build_prompt(
    record: Dict[str, Any],
    comprehensive: str,
    candidates: Sequence[Dict[str, Any]],
    member_names: Sequence[str] = (),
) -> str:
    lines = [group_block(record, comprehensive, member_names), "", "CANDIDATES:"]
    for index, candidate in enumerate(candidates, 1):
        lines.append(candidate_block(index, candidate))
        lines.append("")
    lines.append(
        "Return one decision for every U1..U%d. A/B/C mean merge the candidate into the "
        "group; D means reject." % len(candidates)
    )
    return "\n".join(lines)

# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
_MERGE_LABELS = frozenset({"A", "B", "C"})
_VALID_LABELS = frozenset({"A", "B", "C", "D"})

def _normalize_label(value: Any) -> str:
    label = str(value or "").strip().upper()
    if label in _VALID_LABELS:
        return label
    if label in {"MERGE", "SAME", "YES", "TRUE"}:
        return "A"
    if label in {"KEEP", "DIFFERENT", "DIFF", "NO", "FALSE", "REJECT", "UNSURE"}:
        return "D"
    return ""

def _confidence(value: Any, decision: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.9 if decision != "D" else 0.1
    return max(0.0, min(1.0, score))

def parse_decisions(content: str, n: int) -> Dict[int, Dict[str, Any]]:
    """解析 judge 回复；任何结构错误都抛 ``ValueError``（由调用方重试/降级）。"""
    data = extract_json_object(str(content or ""))
    if not isinstance(data, dict):
        raise ValueError("no JSON object")
    items = data.get("decisions")
    if items is None and isinstance(data.get("results"), list):
        items = data["results"]
    if items is None and n == 1 and str(data.get("decision") or "").strip():
        # 单候选时模型偶尔直接回一个决策对象，而不是 decisions 数组。
        items = [data]
    if not isinstance(items, list):
        raise ValueError("decisions is not a list")

    by_index: Dict[int, Dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        alias = str(
            item.get("u") or item.get("alias") or item.get("id") or item.get("candidate") or ""
        ).strip().upper().lstrip("U").rstrip(".:) ")
        try:
            index = int(alias)
        except ValueError:
            if n == 1 and len(items) == 1:
                # 单候选且模型没给 U 别名：整块就是一个决策对象。
                index = 1
            else:
                continue
        if not 1 <= index <= n:
            raise ValueError(f"candidate alias out of range: U{index}")
        if index in by_index:
            raise ValueError(f"duplicate decision for U{index}")
        label = _normalize_label(item.get("decision") or item.get("label") or item.get("verdict"))
        if not label and "merge" in item:
            # 少数模型只回 {"merge": true}；按二值标签归一化（A/D）。
            label = _normalize_label("merge" if item.get("merge") else "keep")
        if not label:
            raise ValueError(f"invalid decision for U{index}: {item.get('decision')!r}")
        by_index[index] = {
            "decision": label,
            "reason": str(item.get("reason") or "")[:300],
            "confidence": _confidence(
                item.get("confidence", item.get("score")), label
            ),
        }
    missing = [i for i in range(1, n + 1) if i not in by_index]
    if missing:
        raise ValueError(f"missing decisions for U{missing[:5]}")
    return by_index

# --------------------------------------------------------------------------- #
# 判同调用
# --------------------------------------------------------------------------- #
def decision_cache_key(
    record: Dict[str, Any],
    comprehensive: str,
    candidate: Dict[str, Any],
    peers: Sequence[str],
    member_names: Sequence[str] = (),
) -> str:
    """决策缓存 key：组材料 + 候选材料 + 同批 peer 集合 + prompt/model 版本。

    组材料里含 comprehensive description，因此"组在吸收成员后重算描述"会自动让
    旧决策缓存失效；反过来，同样的组 + 同样的批 → 命中。
    """
    group_sig = sha16(group_block(record, comprehensive, member_names))
    cand_sig = sha16(candidate_block(0, candidate))
    peer_sig = sha16("\x1f".join(sorted(str(x) for x in peers)))
    return (
        f"{CACHE_SIGNATURE}|{sha16(JUDGE_SYSTEM)}|{model_tag()}|"
        f"{group_sig}|{cand_sig}|batch={peer_sig}"
    )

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

#: 同一批在同一尺寸上最多尝试几次（含首次）；仍失败则对半拆分重试。
JUDGE_ATTEMPTS = 2
#: Maximum splitting depth; a single-candidate failure is recorded as an error.
JUDGE_MIN_SPLIT = 1

async def _invoke_judge(prompt: str, *, llm: Any, sem: Optional[asyncio.Semaphore]) -> Any:
    messages = [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=prompt)]
    if sem is not None:
        async with sem:
            return await llm.ainvoke(messages)
    return await llm.ainvoke(messages)

async def _judge_slice(
    record: Dict[str, Any],
    comprehensive: str,
    candidates: Sequence[Dict[str, Any]],
    *,
    llm: Any,
    sem: Optional[asyncio.Semaphore],
    member_names: Sequence[str],
    depth: int = 0,
) -> Tuple[Dict[int, Dict[str, Any]], str]:
    """判一小批；整批解析失败时**对半拆分重试**。"""
    if not candidates:
        return {}, ""
    prompt = build_prompt(record, comprehensive, candidates, member_names)
    error = ""
    for attempt in range(max(1, int(JUDGE_ATTEMPTS))):
        try:
            response = await _invoke_judge(prompt, llm=llm, sem=sem)
            return parse_decisions(_response_text(response), len(candidates)), ""
        except Exception as exc:  # noqa: BLE001 - 单批失败先重试，再拆分，最后才记账
            error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max(1, int(JUDGE_ATTEMPTS)):
                prompt += (
                    "\nReturn ONLY the JSON object. Every U1..U%d must appear exactly once."
                    % len(candidates)
                )
    if len(candidates) > JUDGE_MIN_SPLIT:
        mid = max(1, len(candidates) // 2)
        logger.warning(
            "[dedup] judge batch of %d failed (%s); splitting into %d + %d (depth=%d)",
            len(candidates),
            error[:160],
            mid,
            len(candidates) - mid,
            depth + 1,
        )
        left, left_error = await _judge_slice(
            record,
            comprehensive,
            candidates[:mid],
            llm=llm,
            sem=sem,
            member_names=member_names,
            depth=depth + 1,
        )
        right, right_error = await _judge_slice(
            record,
            comprehensive,
            candidates[mid:],
            llm=llm,
            sem=sem,
            member_names=member_names,
            depth=depth + 1,
        )
        merged: Dict[int, Dict[str, Any]] = {}
        for offset, part in ((0, left), (mid, right)):
            for position, decision in part.items():
                merged[offset + position] = decision
        errors = "; ".join(part for part in (left_error, right_error) if part)
        return merged, errors
    return {}, error

async def judge_batch(
    record: Dict[str, Any],
    comprehensive: str,
    candidates: Sequence[Dict[str, Any]],
    *,
    llm: Any,
    cache: Any = None,
    sem: Optional[asyncio.Semaphore] = None,
    member_names: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """判一个组的一批候选；返回与 ``candidates`` 顺序一致的决策行。

    每行字段：``entity_id`` / ``decision`` / ``reason`` / ``confidence`` /
    ``from_cache`` / ``error``。整批解析失败时先重试、再对半拆分重试
    （见 :func:`_judge_slice`）；只有拆到单条仍失败才降级为 D 并带 ``error``，
    由上层统计 ``errors`` 决定是否让整轮 resolve 失败。
    """
    if llm is None:
        raise RuntimeError("dedup judge requires an LLM client")
    peers = [str(c.get("id") or "") for c in candidates]
    decided: Dict[int, Dict[str, Any]] = {}
    pending: List[Tuple[int, Dict[str, Any], str]] = []
    for index, candidate in enumerate(candidates, 1):
        key = decision_cache_key(record, comprehensive, candidate, peers, member_names)
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            decided[index] = {
                "decision": str(hit.get("decision") or "D"),
                "reason": str(hit.get("reason") or ""),
                "confidence": _confidence(hit.get("confidence"), str(hit.get("decision") or "D")),
                "from_cache": True,
                "error": "",
            }
        else:
            pending.append((index, candidate, key))

    error = ""
    if pending:
        parsed, error = await _judge_slice(
            record,
            comprehensive,
            [candidate for _index, candidate, _key in pending],
            llm=llm,
            sem=sem,
            member_names=member_names,
        )
        for position, (index, _candidate, key) in enumerate(pending, 1):
            item = parsed.get(position)
            if item is None:
                decided[index] = {
                    "decision": "D",
                    "reason": f"llm-error: {error}"[:300],
                    "confidence": 0.0,
                    "from_cache": False,
                    "error": error or "llm-error",
                }
                continue
            decision = str(item["decision"])
            reason = str(item.get("reason") or "")
            confidence = _confidence(item.get("confidence"), decision)
            if decision in _MERGE_LABELS and subsumption_reason(reason) and not has_alias_evidence(reason):
                decision = "D"
                reason = (
                    "subtype-guard: model asserted a subtype/superset/granularity relation "
                    "without shared-id or alias evidence; overriding to D. " + reason
                )[:300]
            decided[index] = {
                "decision": decision,
                "reason": reason,
                "confidence": confidence,
                "from_cache": False,
                "error": "",
            }
            if cache is not None:
                cache.put(
                    key,
                    {
                        "decision": decision,
                        "reason": reason,
                        "confidence": confidence,
                    },
                )

    rows: List[Dict[str, Any]] = []
    for index, candidate in enumerate(candidates, 1):
        item = decided[index]
        rows.append(
            {
                "entity_id": str(candidate.get("id") or ""),
                "decision": item["decision"],
                "reason": item["reason"],
                "confidence": item["confidence"],
                "from_cache": bool(item["from_cache"]),
                "error": item.get("error", ""),
            }
        )
    return rows

__all__ = [
    "CACHE_SIGNATURE",
    "JUDGE_ATTEMPTS",
    "JUDGE_MIN_SPLIT",
    "JUDGE_SYSTEM",
    "subsumption_reason",
    "has_alias_evidence",
    "group_block",
    "candidate_block",
    "build_prompt",
    "parse_decisions",
    "decision_cache_key",
    "judge_batch",
]