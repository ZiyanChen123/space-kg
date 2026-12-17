"""关系抽取智能体。从分块中抽取二元关系与 n 元超边，支持流式解析与循环防护。"""

import asyncio
import json
import re
import time
import logging
from typing import Dict, List, Any, Optional, Tuple

from pydantic import BaseModel, Field, ConfigDict, field_validator
from langchain_core.messages import SystemMessage, HumanMessage

from ..base_agent import BaseAgent
from ..text_clean import sanitize_surface_name
from ..data_types import (
    IntermediateOutput,
    BinaryRelation,
    Hyperedge,
    KGEntity,
    keep_after_dropping_chunks,
    merge_evidence_text,
    merge_into,
    source_chunk_ids as _chunk_ids_of,
)
from ..llm_factory import LLMFactory
from ..config import PipelineConfig, entity_compare_key
from spacekg.evalkit.json_utils import repair_json_text
from .extraction import _ALLOWED_TYPES, _TYPE_BY_UPPER, EVIDENCE_MAX_CHARS
from .annotator import reannotate_with_entities
from .provenance import text_source_chunk_id as _text_source_chunk_id

logger = logging.getLogger(__name__)

class BinaryRelationModel(BaseModel):
    """抽取阶段的二元关系记录：只记录文本里的断言，不给自己打分。"""

    source: str = Field(default="", max_length=100)
    source_type: str = Field(default="Other", max_length=30)
    target: str = Field(default="", max_length=100)
    target_type: str = Field(default="Other", max_length=30)
    relation: str = Field(default="", max_length=100)
    evidence_sentence: str = Field(default="", max_length=EVIDENCE_MAX_CHARS)

    model_config = ConfigDict(extra="forbid")

    @field_validator("source_type", "target_type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        v = (v or "").upper().strip()
        if v in _ALLOWED_TYPES:
            return _TYPE_BY_UPPER[v]
        return "Other"

class HyperEdgeEntityModel(BaseModel):
    name: str = Field(default="", max_length=100)
    type: str = Field(default="Other", max_length=30)

    model_config = ConfigDict(extra="forbid")

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        v = (v or "").upper().strip()
        if v in _ALLOWED_TYPES:
            return _TYPE_BY_UPPER[v]
        return "Other"

class HyperEdgeModel(BaseModel):
    """抽取阶段的超边记录：成员、描述、证据句；质量分由评估器给。"""

    entities: List[HyperEdgeEntityModel] = Field(default_factory=list)
    description: str = Field(default="", max_length=500)
    evidence_sentence: str = Field(default="", max_length=EVIDENCE_MAX_CHARS)

    model_config = ConfigDict(extra="forbid")

def _content_to_text(resp: Any) -> str:
    """把 AIMessage.content 统一成字符串（可能是 str，也可能是 block 列表）。"""
    content = getattr(resp, "content", resp)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
        return "".join(parts)
    return str(content or "")

def _strip_json_fence(text: str) -> str:
    """结构化输出修复：去 think 块 → 剥 ```json 围栏 → 截首个 {/[ 到最后一个 }/]。

    复用 agent.json_utils 里的公共实现（不新增依赖，也不引入 json_repair）。
    """
    return repair_json_text(text)

def iterate_complete_array_items(raw: str, key: str) -> List[Dict[str, Any]]:
    """从（可能被截断的）JSON 文本里抠出所有完整闭合的顶层数组元素。

    括号配平扫描，正确跳过字符串字面量里的括号；最后一个没闭合的对象被丢掉。
    """
    start = raw.find(f'"{key}"')
    if start < 0:
        return []
    lb = raw.find("[", start)
    if lb < 0:
        return []

    items: List[Dict[str, Any]] = []
    depth = 0
    in_str = False
    escaped = False
    obj_start = -1

    for i in range(lb + 1, len(raw)):
        ch = raw[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and obj_start >= 0:
                    try:
                        obj = json.loads(raw[obj_start : i + 1])
                    except Exception:
                        obj = None
                    if isinstance(obj, dict):
                        items.append(obj)
                    obj_start = -1
        elif ch == "]" and depth == 0:
            break
    return items

def _coerce_record(item: Dict[str, Any], model_cls) -> Optional[Dict[str, Any]]:
    """按模型字段裁剪后校验成 dict；校验不过返回 None。

    证据句是直引，不能截断改写：超长时整条拒收并记日志，避免留下缺端点的"引用"。
    """
    fields = set(model_cls.model_fields.keys())
    clean = {k: v for k, v in item.items() if k in fields}

    for k in ("source", "target", "relation"):
        if isinstance(clean.get(k), str) and len(clean[k]) > 100:
            clean[k] = clean[k][:100]
    for k in ("description",):
        if isinstance(clean.get(k), str) and len(clean[k]) > 500:
            clean[k] = clean[k][:500]
    evidence = clean.get("evidence_sentence")
    if isinstance(evidence, str) and len(evidence) > EVIDENCE_MAX_CHARS:
        logger.warning(
            f"Dropping {model_cls.__name__} record: evidence_sentence has "
            f"{len(evidence)} chars (limit {EVIDENCE_MAX_CHARS}); not truncating a quote"
        )
        return None

    if "entities" in fields and isinstance(clean.get("entities"), list):
        sub_fields = set(HyperEdgeEntityModel.model_fields.keys())
        clean["entities"] = [
            {k2: v2 for k2, v2 in e.items() if k2 in sub_fields}
            for e in clean["entities"]
            if isinstance(e, dict)
        ]
    try:
        return model_cls(**clean).model_dump()
    except Exception:
        return None

def _dedup_signature(item: Dict[str, Any], kind: str) -> str:
    if kind == "binary":
        return "|".join(
            str(item.get(k, "")).strip().lower() for k in ("source", "relation", "target")
        )
    ents = item.get("entities") or []
    names = sorted(str(e.get("name", "")).strip().lower() for e in ents if isinstance(e, dict))
    return "|".join(names) + "##" + str(item.get("description", "")).strip().lower()

def parse_relation_records(
    text: str, key: str, model_cls, kind: str
) -> Tuple[List[Dict[str, Any]], str]:
    """解析模型输出 -> (records, status)。

    status: ok / deduped / salvaged / empty / broken
    """
    body = _strip_json_fence(text)
    records: List[Dict[str, Any]] = []
    status = "empty"

    if body:
        try:
            data = json.loads(body)
            if isinstance(data, dict):
                items = data.get(key) or []
            elif isinstance(data, list):
                items = data
            else:
                items = []
            status = "ok"
        except Exception:
            items = iterate_complete_array_items(body, key)
            status = "salvaged" if items else "broken"

        for item in items:
            if isinstance(item, dict):
                rec = _coerce_record(item, model_cls)
                if rec is not None:
                    records.append(rec)

    seen = set()
    deduped: List[Dict[str, Any]] = []
    for rec in records:
        sig = _dedup_signature(rec, kind)
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(rec)

    if len(deduped) < len(records) and status == "ok":
        status = "deduped"
    return deduped, status

LOOP_GUARD_REPEAT_LIMIT = 3
LOOP_GUARD_MIN_ITEMS = 8
LOOP_GUARD_MIN_UNIQUE_RATIO = 0.5

class _RelationLoopGuard:
    """增量扫描模型输出，发现复读就返回 True 让调用方断开。"""

    def __init__(self, key: str, kind: str, model_cls, repeat_limit: int = LOOP_GUARD_REPEAT_LIMIT):
        self._key = key
        self._kind = kind
        self._model_cls = model_cls
        self._repeat_limit = max(2, int(repeat_limit))
        self._buf = ""
        self._pos = 0
        self._started = False
        self._depth = 0
        self._in_str = False
        self._escaped = False
        self._obj_start = -1
        self._counts: Dict[str, int] = {}
        self._total = 0
        self.tripped = False
        self.reason = ""

    def feed(self, delta: str) -> bool:
        """喂一段新文本，返回 True 表示已判定跑飞。"""
        if self.tripped or not delta:
            return self.tripped
        self._buf += delta

        if not self._started:
            i = self._buf.find(f'"{self._key}"')
            if i < 0:
                return False
            j = self._buf.find("[", i)
            if j < 0:
                return False
            self._started = True
            self._pos = j + 1

        buf = self._buf
        n = len(buf)
        while self._pos < n:
            ch = buf[self._pos]
            if self._in_str:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_str = False
            elif ch == '"':
                self._in_str = True
            elif ch == "{":
                if self._depth == 0:
                    self._obj_start = self._pos
                self._depth += 1
            elif ch == "}":
                if self._depth > 0:
                    self._depth -= 1
                    if self._depth == 0 and self._obj_start >= 0:
                        self._on_item(buf[self._obj_start : self._pos + 1])
                        self._obj_start = -1
                        if self.tripped:
                            self._pos += 1
                            return True
            elif ch == "]" and self._depth == 0:
                self._pos += 1
                return False
            self._pos += 1
        return False

    def _on_item(self, fragment: str) -> None:
        try:
            item = json.loads(fragment)
        except Exception:
            return
        rec = _coerce_record(item, self._model_cls) if isinstance(item, dict) else None
        if rec is None:
            return
        self._total += 1
        sig = _dedup_signature(rec, self._kind)
        self._counts[sig] = self._counts.get(sig, 0) + 1

        if self._counts[sig] >= self._repeat_limit:
            self.tripped = True
            self.reason = f"同一条记录重复 {self._counts[sig]} 次"
            return
        if self._total >= LOOP_GUARD_MIN_ITEMS:
            ratio = len(self._counts) / self._total
            if ratio < LOOP_GUARD_MIN_UNIQUE_RATIO:
                self.tripped = True
                self.reason = (
                    f"{self._total} 条里只有 {len(self._counts)} 条不重复（去重率 {ratio:.0%}）"
                )

async def stream_relation_records(
    llm,
    messages,
    key: str,
    model_cls,
    kind: str,
    timeout: float,
    chunk_index: int = -1,
    guard_enabled: bool = True,
    repeat_limit: int = LOOP_GUARD_REPEAT_LIMIT,
) -> Tuple[List[Dict[str, Any]], str, bool]:
    """流式调用 + 跑飞守卫 + 抢救，返回 (records, status, tripped)。"""
    guard = _RelationLoopGuard(key, kind, model_cls, repeat_limit) if guard_enabled else None
    pieces: List[str] = []
    tripped = False

    async def consume() -> None:
        nonlocal tripped
        async for piece in llm.astream(messages):
            text = _content_to_text(piece)
            if not text:
                continue
            pieces.append(text)
            if guard is not None and guard.feed(text):
                tripped = True
                return

    await asyncio.wait_for(consume(), timeout=timeout)

    raw = "".join(pieces)
    records, status = parse_relation_records(raw, key, model_cls, kind)
    if tripped:
        logger.warning(
            f"[Chunk {chunk_index}] 关系抽取跑飞（{guard.reason}），已在 {len(raw)} 字符处中断；"
            f"用已生成的部分取出 {len(records)} 条（已去重）"
        )
    elif status in ("salvaged", "broken"):
        logger.warning(
            f"[Chunk {chunk_index}] 输出被截断（{status}），"
            f"从残片抢救出 {len(records)} 条（已按内容去重）"
        )
    return records, status, tripped

def _load_relation_config():
    cfg = PipelineConfig()
    rel_cfg = cfg.relation_extraction
    return {
        "model": rel_cfg.get("model"),
        "temperature": rel_cfg.get("temperature", 0.0),
        "llm_timeout": cfg.get_llm_timeout(),
        "chunk_timeout": rel_cfg.get("chunk_timeout", 300.0),
        "max_entities_in_context": rel_cfg.get("max_entities_in_context", 80),
        "loop_guard": rel_cfg.get("loop_guard", True),
        "loop_guard_repeat_limit": rel_cfg.get("loop_guard_repeat_limit", LOOP_GUARD_REPEAT_LIMIT),
    }

def _collapse_blank_lines(text: str) -> str:
    """把连续空行压成一个，避免空的可选段落留下噪声。"""
    out = []
    blank = 0
    for line in text.splitlines():
        if line.strip():
            out.append(line)
            blank = 0
        else:
            blank += 1
            if blank <= 1:
                out.append("")
    return chr(10).join(out).strip()

def build_binary_prompt(
    text: str,
    entities: List[Dict],
    feedback_context: str = "",
    diagnosis: str = "",
    max_entities: int = 80,
) -> str:
    entity_list = "\n".join(
        [f"  - {e['name']} ({e.get('type', 'Unknown')})" for e in entities[:max_entities]]
    )

    feedback_section = f"\nFEEDBACK:\n{feedback_context}\n" if feedback_context else ""
    diagnosis_section = (
        f"\n## DIAGNOSIS FROM PREVIOUS EXTRACTION\n{diagnosis}\nPlease address these issues in your re-extraction.\n"
        if diagnosis
        else ""
    )

    annotation_note = ""
    if "@[" in text:
        annotation_note = (
            "\nNOTE: In the TEXT, entities are annotated with the format @[TYPE]$name$. "
            "Use the name inside the markers as the source/target entity name. "
            "Do NOT include the @[...] markers or the dollar signs in your output.\n"
        )

    relation_reference = """
The relation must be a lowercase verb phrase that states the specific action, with the
source as its subject and the target as its object (source -> relation -> target):
  - inhibits, suppresses, activates, induces_transcription_of, upregulates
  - causes, leads_to, increases, decreases, regulates
  - binds, interacts_with, correlates_with, associated_with
Never emit a category name (INHIBITION, ACTIVATION, CAUSATION, REGULATION, ASSOCIATION,
INTERACTION). Prefer the most specific verb the evidence supports; use associated_with
only when the evidence states co-occurrence without a direction.
"""

    negation_rules = """
Negation:
- Do not extract a relationship that the text explicitly denies or fails to observe.
- Denial indicators: "does not", "no evidence", "not observed", "failed to", "unable
  to", "not associated", "no correlation", "independent of", "not mediated by",
  "contrary to".
- Examples:
  * "Drug X does not inhibit protein Y" -> no relation.
  * "No association was found between gene A and disease B" -> no relation.
  * "Drug X failed to reduce symptom Y" -> no relation.
- Absence wording is not automatically a denial. "absence of", "lack of", "without" and
  "depletion of" often name the causal condition, not a null result. In space biology
  this is the common case: "bone loss in the absence of mechanical loading" states that
  unloading causes bone loss, and "osteocyte apoptosis without gravity signaling"
  states an effect of missing gravity signaling.
  * Extract the causal relation when the sentence says X causes, drives, results from or
    is required for Y (e.g. "absence of loading -> bone loss").
  * Extract nothing only when the sentence explicitly tests for an association and
    reports none.
- When a sentence holds both a denial and a positive statement, extract the positive
  part only.
- When it is unclear whether the statement is a denial or a causal absence, prefer not
  to extract.
"""

    evidence_quality = """
Evidence rules:
- Support every relation with a direct evidence sentence from the text.
- The evidence sentence must contain BOTH the source and the target entity names exactly
  as they are written in the text; a relation whose evidence omits either endpoint is
  not accepted.
- If the two names sit in different sentences, join the two spans with an ellipsis
  ("...", e.g. "FAK was activated ... PI3K phosphorylation increased"). The ellipsis
  marks omitted text inside the same paper; it does not permit paraphrasing or a
  sentence the paper does not contain.
"""

    scope_constraint = """
Extraction scope:
- Extract only relationships between biomedical entities (genes, proteins, drugs,
  diseases, and so on).
- Do not extract relationships involving administrative metadata: authors, affiliations,
  funders, grants or publication details.
- An ORGANIZATION that operates the experiment may appear as a participant only when the
  sentence states a biological finding tied to that organisation (for example, a mission
  or payload); never extract affiliation or funding relations.
- Do not extract relationships that are purely methodological without biological
  significance.
- If the source or target entity is not clearly biomedical, skip the relationship.
"""

    prompt = f"""Extract binary relationships from the text below.

{scope_constraint}

Available entities (source and target must come from this list; types are shown):
{entity_list}

{feedback_section}
{diagnosis_section}
{annotation_note}
{relation_reference}
{negation_rules}
{evidence_quality}

Text:
{text}

Output a single JSON object with this schema:
{{"relations": [
    {{"source": "", "source_type": "", "target": "", "target_type": "",
      "relation": "", "evidence_sentence": ""}}
]}}

Rules:
- If no binary relations exist in the text, return {{"relations": []}}
- Evidence sentence MUST be a direct quote from the text
- Do NOT extract relations from negated statements
- Do NOT extract relations involving non-biomedical entities
- Do NOT include explanations, markdown, or any text outside the JSON object"""
    return _collapse_blank_lines(prompt)

def build_hyperedge_prompt(
    text: str,
    entities: List[Dict],
    feedback_context: str = "",
    diagnosis: str = "",
    max_entities: int = 80,
) -> str:
    entity_list = "\n".join(
        [f"  - {e['name']} ({e.get('type', 'Unknown')})" for e in entities[:max_entities]]
    )

    feedback_section = f"\nFEEDBACK:\n{feedback_context}\n" if feedback_context else ""
    diagnosis_section = (
        f"\n## DIAGNOSIS FROM PREVIOUS EXTRACTION\n{diagnosis}\nPlease address these issues in your re-extraction.\n"
        if diagnosis
        else ""
    )

    annotation_note = ""
    if "@[" in text:
        annotation_note = (
            "\nNote: in the text, entities are annotated as @[TYPE]$name$. Use the name "
            "inside the markers as the entity name. Do not put the @[...] markers or the "
            "dollar signs into your output.\n"
        )

    negation_rules = """
Negation:
- Do not extract hyperedges from negated statements.
- If the text says "X, Y and Z are NOT involved in process P", extract nothing.
- Negation indicators: "does not", "no evidence", "not involved", "unrelated to",
  "independent of".
- When negation is unclear, prefer not to extract.
"""

    scope_constraint = """
Extraction scope:
- Extract only hyperedges that involve biomedical entities.
- A hyperedge is one cohesive mechanism: its members must act on each other, regulate
  each other, or jointly produce a single outcome. A sentence such as "microgravity
  reduced osteoblast activity and increased osteoclast formation, lowering bone mass"
  is one mechanism.
- Do not group entities that merely co-occur. Shared topic, shared experiment, a list of
  enriched pathways, or a table of measured markers is not a mechanism.
- Do not use a hyperedge as a container for every entity in a paragraph. If you cannot
  name the single outcome or interaction that ties the members together, extract nothing
  or fall back to binary relations.
- Do not extract hyperedges that are purely administrative or methodological.
"""

    evidence_rules = """
Evidence rules:
- Support every hyperedge with a direct evidence sentence from the text.
- The evidence sentence must name EVERY member entity exactly as it is written in the
  text; a hyperedge whose evidence omits even one member is not accepted.
- When the members are spread over several sentences, join the spans with an ellipsis
  ("...", e.g. "microgravity reduced osteoblast activity ... osteoclast formation
  increased"). The ellipsis marks omitted text from the same paper; it does not permit
  paraphrasing or a sentence the paper does not contain.
"""

    prompt = f"""Extract hyperedges (n-ary relationships involving 3 or more entities) from the text below.

{scope_constraint}

Available entities (each hyperedge needs 3+ entities from this list):
{entity_list}

{feedback_section}
{diagnosis_section}
{annotation_note}
{negation_rules}
{evidence_rules}

Each hyperedge: entities (list of name+type), description (a sentence), evidence_sentence.

Text:
{text}

Output a single JSON object with this schema:
{{"hyperedges": [
    {{"entities": [{{"name":"", "type":""}}], "description":"",
      "evidence_sentence":""}}
]}}

Rules:
- Each hyperedge contains at least 3 entities from the list above
- All members must participate in the same stated mechanism, not merely appear in the
  same sentence or paragraph
- The description is one clear sentence describing the relationship
- The evidence sentence is a direct quote from the text
- If the text holds no hyperedges, return {{"hyperedges": []}}
- Output the JSON object only, with no explanation, markdown or other text"""
    return _collapse_blank_lines(prompt)

async def extract_relations_from_chunk(
    chunk_text: str,
    entities: List[Dict],
    llm_factory: LLMFactory,
    feedback_context: str = "",
    diagnosis: str = "",
    temperature: float = 0.0,
    chunk_timeout: float = 300.0,
    chunk_index: int = -1,
) -> Tuple[List[Dict], List[Dict]]:
    config = _load_relation_config()
    timeout = chunk_timeout or config["chunk_timeout"]
    model = config["model"]

    MAX_INPUT = 8000
    if len(chunk_text) > MAX_INPUT:
        chunk_text = chunk_text[:MAX_INPUT] + "...[truncated]"

    if len(entities) < 2:
        logger.debug(f"[Chunk {chunk_index}] Skipping: only {len(entities)} entity (<2)")
        return [], []

    llm_binary = llm_factory.create(model=model, temperature=temperature, timeout=timeout)
    llm_hyper = (
        llm_factory.create(model=model, temperature=temperature, timeout=timeout)
        if len(entities) >= 3
        else None
    )

    max_entities = int(config.get("max_entities_in_context", 80) or 80)
    loop_guard = bool(config.get("loop_guard", True))
    loop_guard_repeat_limit = int(
        config.get("loop_guard_repeat_limit", LOOP_GUARD_REPEAT_LIMIT) or LOOP_GUARD_REPEAT_LIMIT
    )
    binary_prompt = build_binary_prompt(
        chunk_text, entities, feedback_context, diagnosis, max_entities=max_entities
    )
    hyper_prompt = (
        build_hyperedge_prompt(
            chunk_text, entities, feedback_context, diagnosis, max_entities=max_entities
        )
        if llm_hyper is not None
        else ""
    )

    async def call_binary():
        records, status, tripped = await stream_relation_records(
            llm_binary,
            [
                SystemMessage(content="Relation extraction expert."),
                HumanMessage(content=binary_prompt),
            ],
            "relations",
            BinaryRelationModel,
            "binary",
            timeout=timeout,
            chunk_index=chunk_index,
            guard_enabled=loop_guard,
            repeat_limit=loop_guard_repeat_limit,
        )
        if not tripped and status not in ("salvaged", "broken"):
            logger.debug(
                f"[Chunk {chunk_index}] Binary extraction returned {len(records)} relations ({status})"
            )
        return records

    async def call_hyper():
        records, status, tripped = await stream_relation_records(
            llm_hyper,
            [
                SystemMessage(content="Relation extraction expert."),
                HumanMessage(content=hyper_prompt),
            ],
            "hyperedges",
            HyperEdgeModel,
            "hyper",
            timeout=timeout,
            chunk_index=chunk_index,
            guard_enabled=loop_guard,
            repeat_limit=loop_guard_repeat_limit,
        )
        if not tripped and status not in ("salvaged", "broken"):
            logger.debug(
                f"[Chunk {chunk_index}] Hyperedge extraction returned {len(records)} hyperedges ({status})"
            )
        return records

    tasks = [call_binary()]
    if llm_hyper is not None:
        tasks.append(call_hyper())
    results = await asyncio.gather(*tasks, return_exceptions=True)
    binary_relations = results[0]
    hyperedges = results[1] if len(results) > 1 else []

    binary_failed = isinstance(binary_relations, BaseException)
    hyper_failed = isinstance(hyperedges, BaseException)
    if binary_failed and hyper_failed:
        raise RuntimeError(
            f"binary/hyper relation extraction failed: {binary_relations} / {hyperedges}"
        )
    if binary_failed:
        logger.warning(
            f"[Chunk {chunk_index}] 二分关系抽取失败，保留已抽到的 {len(hyperedges)} 条超边: "
            f"{binary_relations}"
        )
        binary_relations = []
    if hyper_failed:
        logger.warning(
            f"[Chunk {chunk_index}] 超边抽取失败，保留已抽到的 {len(binary_relations)} 条二分关系: "
            f"{hyperedges}"
        )
        hyperedges = []

    for r in binary_relations:
        if r is not None:
            r["chunk_index"] = chunk_index
    for h in hyperedges:
        if h is not None:
            h["chunk_index"] = chunk_index

    return binary_relations, hyperedges

def filter_binary_relations(relations: List[Dict], entities: List[Dict]) -> List[Dict]:
    entity_keys = {entity_compare_key(e.get("name", "")) for e in entities if e.get("name")}
    entity_keys.discard("")

    filtered = []
    dropped = 0
    dropped_invalid = 0
    dropped_endpoint = 0
    for r in relations or []:
        if r is None:
            continue

        source = sanitize_surface_name(str(r.get("source", "")).strip())
        target = sanitize_surface_name(str(r.get("target", "")).strip())
        relation = sanitize_surface_name(str(r.get("relation", "")).strip())
        r["source"], r["target"], r["relation"] = source, target, relation
        if not source or not target or not relation:
            dropped += 1
            dropped_invalid += 1
            continue

        if entity_compare_key(source) in entity_keys and entity_compare_key(target) in entity_keys:
            filtered.append(r)
        else:
            dropped += 1
            dropped_endpoint += 1
            logger.debug(
                f"Filtered relation: {source} --[{r.get('relation')}]--> {target} (source/target not in entity list)"
            )

    if dropped > 0:
        logger.debug(
            f"filter_binary_relations: kept {len(filtered)}/{len(relations)} (dropped {dropped}: "
            f"invalid={dropped_invalid}, endpoint_not_in_chunk={dropped_endpoint})"
        )
    return filtered

def _norm_for_match(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value).lower())

def _entity_identity_score(entity: Dict, evidence: str) -> float:
    from ..entity_identity import identity_similarity

    return identity_similarity(entity, {"description": evidence, "evidence_sentence": evidence})

def _choose_entity_id(
    entities: List[Dict],
    name: str,
    etype: str,
    evidence: str,
) -> Tuple[str, bool]:
    """Return (entity_id, unambiguous)."""
    key = entity_compare_key(name)
    candidates = [e for e in entities if entity_compare_key(str(e.get("name") or "")) == key]
    if not candidates:
        return "", False
    if len(candidates) == 1:
        return str(candidates[0].get("id") or ""), True
    typed = [
        e
        for e in candidates
        if not etype
        or str(e.get("type") or "Other").upper() == str(etype or "Other").upper()
    ]
    pool = typed or candidates
    if len(pool) == 1:
        return str(pool[0].get("id") or ""), True
    scored = sorted(pool, key=lambda e: _entity_identity_score(e, evidence or ""), reverse=True)
    best, second = scored[0], scored[1]
    best_score = _entity_identity_score(best, evidence or "")
    second_score = _entity_identity_score(second, evidence or "")
    if best_score >= 0.25 and best_score > second_score:
        return str(best.get("id") or ""), True
    return str(best.get("id") or ""), False

def _attach_endpoint_ids(
    binary: List[Dict], hyper: List[Dict], entities: List[Dict]
) -> None:
    for r in binary:
        if not isinstance(r, dict):
            continue
        source_id, ok_s = _choose_entity_id(
            entities, str(r.get("source") or ""), str(r.get("source_type") or ""), str(r.get("evidence_sentence") or "")
        )
        target_id, ok_t = _choose_entity_id(
            entities, str(r.get("target") or ""), str(r.get("target_type") or ""), str(r.get("evidence_sentence") or "")
        )
        r["source_id"] = source_id
        r["target_id"] = target_id
        if not (ok_s and ok_t):
            r["endpoint_ambiguous"] = True
    for h in hyper:
        if not isinstance(h, dict):
            continue
        ids = []
        ambiguous = False
        evidence = str(h.get("evidence_sentence") or "")
        for member in h.get("entities") or []:
            name = member.get("name") if isinstance(member, dict) else str(member)
            etype = member.get("type") if isinstance(member, dict) else ""
            eid, ok = _choose_entity_id(entities, str(name or ""), str(etype or ""), evidence)
            ids.append(eid)
            ambiguous = ambiguous or not ok
        h["entity_ids"] = ids
        if ambiguous:
            h["member_ambiguous"] = True

def unverified_members(
    record: Dict, chunk_text: str, alias_map: Optional[Dict[str, List[str]]] = None
) -> List[str]:
    """Return hyperedge member names absent from the text used for extraction.

    ``alias_map`` maps canonical comparison keys to all observed surface forms,
    so canonicalisation does not create false positives.
    """
    text = _norm_for_match(chunk_text)
    if not text:
        return []
    names: List[str] = []
    for e in record.get("entities") or []:
        name = e.get("name") if isinstance(e, dict) else str(e)
        if name:
            names.append(str(name))

    def _seen(name: str) -> bool:
        candidates = [name]
        if alias_map:
            candidates = alias_map.get(entity_compare_key(name)) or candidates
        return any(_norm_for_match(a) and _norm_for_match(a) in text for a in candidates)

    return [n for n in names if _norm_for_match(n) and not _seen(n)]

def filter_hyperedges(hyperedges: List[Dict], entities: List[Dict]) -> List[Dict]:
    entity_index: Dict[str, Dict] = {}
    for e in entities:
        if not e.get("name"):
            continue
        names = [e.get("name"), e.get("normalized_name")]
        names += list(e.get("original_names") or [])
        for name in names:
            key = entity_compare_key(str(name or ""))
            if key:
                entity_index.setdefault(key, e)

    filtered = []
    dropped = 0
    dropped_invalid = 0
    dropped_partial = 0
    for h in hyperedges or []:
        if h is None:
            continue

        raw = h.get("entities", [])
        if len(raw) < 3 or not h.get("description"):
            dropped += 1
            dropped_invalid += 1
            continue
        matched = []
        unmatched = 0
        for e in raw:
            name = sanitize_surface_name(str(e.get("name", "")).strip())
            canonical = entity_index.get(entity_compare_key(name)) if name else None
            if canonical is not None:
                matched.append(
                    {"name": canonical.get("name", name), "type": canonical.get("type", "Other")}
                )
            else:
                unmatched += 1
        matched_keys = [entity_compare_key(m["name"]) for m in matched]
        if unmatched or len(matched) != len(raw) or len(set(matched_keys)) != len(matched_keys):
            dropped += 1
            dropped_partial += 1
            logger.debug(
                f"Filtered hyperedge: {raw} ({unmatched}/{len(raw)} entities outside the "
                f"chunk entity table, or duplicate members; whole edge rejected)"
            )
            continue
        h["entities"] = matched
        filtered.append(h)
    if dropped > 0:
        logger.debug(
            f"filter_hyperedges: kept {len(filtered)}/{len(hyperedges)} (dropped {dropped}: "
            f"invalid={dropped_invalid}, partial_member={dropped_partial})"
        )
    return filtered

def to_binary_relations(
    dicts: List[Dict],
    source_file: str = None,
    agent_name: str = "RelationExtractionAgent",
    evidence_source: str = "original",
) -> List[BinaryRelation]:
    seen = set()
    results = []
    for d in dicts or []:
        if d is None:
            continue
        head = sanitize_surface_name(str(d.get("source", "")).strip())
        relation = sanitize_surface_name(str(d.get("relation", "")).strip())
        tail = sanitize_surface_name(str(d.get("target", "")).strip())
        head_key = str(d.get("source_id") or head.lower())
        tail_key = str(d.get("target_id") or tail.lower())
        key = f"{head_key}__{relation.lower()}__{tail_key}"
        if key in seen:
            continue
        seen.add(key)

        chunk_id = d.get("chunk_index", -1)
        props = {"score_source": "unrated", "evidence_source": evidence_source}
        if d.get("source_id"):
            props["head_id"] = d.get("source_id")
        if d.get("target_id"):
            props["tail_id"] = d.get("target_id")
        if d.get("endpoint_ambiguous"):
            props["endpoint_ambiguous"] = True

        results.append(
            BinaryRelation(
                head=head,
                relation=relation,
                tail=tail,
                source=agent_name,
                evidence_sentence=d.get("evidence_sentence", ""),
                head_type=d.get("source_type", "Other"),
                tail_type=d.get("target_type", "Other"),
                properties=props,
                source_files=(
                    [{"file": str(source_file), "chunk_ids": [chunk_id] if chunk_id >= 0 else []}]
                    if source_file else []
                ),
            )
        )
    return results

def _dedupe_relations(rows: List[BinaryRelation]) -> List[BinaryRelation]:
    """同一 (头, 关系词, 尾) 只留一条，来源合并。"""
    out: Dict[Tuple[str, str, str], BinaryRelation] = {}
    for r in rows:
        key = (
            str(r.head or "").strip().lower(),
            str(r.relation or "").strip().lower(),
            str(r.tail or "").strip().lower(),
        )
        if key in out:
            merge_into(out[key], r)
            out[key].evidence_sentence = merge_evidence_text(
                out[key].evidence_sentence, r.evidence_sentence
            )
        else:
            out[key] = r
    return list(out.values())

def _dedupe_hyper_objects(rows: List[Hyperedge]) -> List[Hyperedge]:
    """同一成员集合 + 同一描述只留一条，来源合并。"""
    out: Dict[Tuple[str, str], Hyperedge] = {}
    for h in rows:
        key = (
            "|".join(sorted(str(x).strip().lower() for x in (h.entities or []))),
            str(h.description or "").strip().lower(),
        )
        if key in out:
            merge_into(out[key], h)
            out[key].evidence_sentence = merge_evidence_text(
                out[key].evidence_sentence, h.evidence_sentence
            )
        else:
            out[key] = h
    return list(out.values())

def to_hyperedges(
    dicts: List[Dict],
    source_file: str = None,
    agent_name: str = "RelationExtractionAgent",
    evidence_source: str = "original",
) -> List[Hyperedge]:
    seen = set()
    results = []
    for d in dicts or []:
        if d is None:
            continue
        entities = d.get("entities", [])
        names = [sanitize_surface_name(str(e.get("name", "")).strip()) for e in entities]
        types = [e.get("type", "Other") for e in entities]
        ids = [str(d.get("entity_ids")[i] if d.get("entity_ids") and i < len(d.get("entity_ids")) else "") for i in range(len(names))]
        if len(names) < 3 or not all(str(n).strip() for n in names):
            continue
        member_key = "|".join(sorted([str(i or n.lower()) for i, n in zip(ids, names)]))
        description_key = " ".join(str(d.get("description") or "").lower().split())
        key = (member_key, description_key)
        if key in seen:
            continue
        seen.add(key)

        chunk_id = d.get("chunk_index", -1)
        props = {"score_source": "unrated", "evidence_source": evidence_source}
        if any(ids):
            props["entity_ids"] = ids
        if d.get("member_ambiguous"):
            props["member_ambiguous"] = True

        results.append(
            Hyperedge(
                entities=names,
                entity_types=types,
                description=d.get("description", ""),
                source=agent_name,
                evidence_sentence=d.get("evidence_sentence", ""),
                properties=props,
                source_files=(
                    [{"file": str(source_file), "chunk_ids": [chunk_id] if chunk_id >= 0 else []}]
                    if source_file else []
                ),
            )
        )
    return results

class RelationExtractionAgent(BaseAgent):
    def __init__(self, llm_factory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="RelationExtractionAgent")
        cfg = PipelineConfig()
        rel_cfg = cfg.relation_extraction
        self.temperature = config.get("temperature", rel_cfg.get("temperature", 0.0))
        self.chunk_timeout = config.get("chunk_timeout", rel_cfg.get("chunk_timeout", 300.0))
        self.max_chunks = config.get("max_chunks", rel_cfg.get("max_chunks", 30))
        self.max_concurrent_chunks = config.get(
            "max_concurrent_chunks", rel_cfg.get("max_concurrent_chunks", 4)
        )
        self.max_retries_per_chunk = config.get("max_retries_per_chunk", 3)
        self._feedback_context = ""
        self._diagnosis = ""

        self.use_summary = cfg.agent_chain.get("summarizer", {}).get("enabled", True)

        self._debug_stats = {
            "chunks_processed": 0,
            "chunks_skipped_short": 0,
            "chunks_skipped_entities": 0,
            "chunks_failed": 0,
            "raw_binary_total": 0,
            "raw_hyper_total": 0,
            "filtered_binary_total": 0,
            "filtered_hyper_total": 0,
        }

    def set_diagnosis(self, diagnosis: str):
        self._diagnosis = diagnosis

    def clear_diagnosis(self):
        self._diagnosis = ""

    async def process(
        self,
        io: IntermediateOutput,
        target_chunk_ids: Optional[List[int]] = None,
        diagnosis: Optional[str] = None,
    ) -> IntermediateOutput:
        t_start = time.time()

        if diagnosis:
            self._diagnosis = diagnosis

        self._debug_stats = {k: 0 for k in self._debug_stats}
        self._failed_chunk_ids = set()
        self._incomplete_chunk_ids = set()

        entities = io.normalized_entities or io.entities
        if not entities:
            raise RuntimeError(f"[{self.name}] No entities available")

        chunk_entity_map = {}
        for e in entities:
            for chunk_id in _chunk_ids_of(e):
                if chunk_id is not None and chunk_id >= 0:
                    chunk_entity_map.setdefault(chunk_id, []).append(e)

        if not chunk_entity_map:
            raise RuntimeError(f"[{self.name}] No entities with source_files")

        if self.use_summary and io.summaries:
            text_sources = io.summaries
            evidence_source = "summary"
        else:
            text_sources = io.get_text_sources(use_summary=self.use_summary)
            evidence_source = "original"

        if not text_sources:
            raise RuntimeError(f"[{self.name}] No text sources available")

        if target_chunk_ids is not None:
            text_sources = [
                s
                for s in text_sources
                if _text_source_chunk_id(s) in target_chunk_ids
            ]
            if not text_sources:
                logger.info(
                    f"[{self.name}] No chunks to process for target_chunk_ids={target_chunk_ids}"
                )
                return io

        if len(text_sources) > self.max_chunks:
            io.metadata["chunk_truncated"] = {
                "stage": "relation",
                "kept": int(self.max_chunks),
                "total": len(text_sources),
            }
            text_sources = text_sources[: self.max_chunks]

        all_binary, all_hyper = [], []

        def _build_entity_dicts(chunk_entities: List[KGEntity]) -> List[Dict]:
            entity_dicts = []
            for e in chunk_entities:
                if isinstance(e, KGEntity):
                    entity_dicts.append(
                        {
                            "id": e.entity_id,
                            "name": e.name,
                            "type": e.entity_type,
                            "description": e.description,
                            "properties": e.properties,
                            "original_names": e.original_names,
                            "normalized_name": e.normalized_name,
                        }
                    )
                elif isinstance(e, dict):
                    entity_dicts.append(e)
            return entity_dicts

        async def extract_one(s: Dict) -> Tuple[List[Dict], List[Dict], int, int, bool]:
            if isinstance(s, dict):
                content = s.get("text") or s.get("content") or s.get("summary") or ""
                chunk_idx = _text_source_chunk_id(s)
            else:
                content = str(s) if s else ""
                chunk_idx = -1

            if not content or len(content) < 30:
                logger.debug(
                    f"[{self.name}] Chunk {chunk_idx}: content too short ({len(content)} chars)"
                )
                self._debug_stats["chunks_skipped_short"] += 1
                self._incomplete_chunk_ids.add(chunk_idx)
                return [], [], 0, 0, False

            chunk_entities = chunk_entity_map.get(chunk_idx, [])
            if len(chunk_entities) < 2:
                logger.debug(
                    f"[{self.name}] Chunk {chunk_idx}: only {len(chunk_entities)} entity (<2)"
                )
                self._debug_stats["chunks_skipped_entities"] += 1
                self._incomplete_chunk_ids.add(chunk_idx)
                return [], [], 0, 0, False

            entity_dicts = _build_entity_dicts(chunk_entities)

            reannotated_text = reannotate_with_entities(content, entity_dicts)

            for attempt in range(self.max_retries_per_chunk):
                try:
                    binary, hyper = await extract_relations_from_chunk(
                        reannotated_text,
                        entity_dicts,
                        self.llm_factory,
                        feedback_context=self._feedback_context,
                        diagnosis=self._diagnosis,
                        temperature=self.temperature,
                        chunk_timeout=self.chunk_timeout,
                        chunk_index=chunk_idx,
                    )

                    raw_binary_count = len(binary)
                    raw_hyper_count = len(hyper)

                    filtered_binary = filter_binary_relations(binary, entity_dicts)
                    filtered_hyper = filter_hyperedges(hyper, entity_dicts)
                    _attach_endpoint_ids(filtered_binary, filtered_hyper, entity_dicts)

                    self._debug_stats["raw_binary_total"] += raw_binary_count
                    self._debug_stats["raw_hyper_total"] += raw_hyper_count
                    self._debug_stats["filtered_binary_total"] += len(filtered_binary)
                    self._debug_stats["filtered_hyper_total"] += len(filtered_hyper)
                    self._debug_stats["chunks_processed"] += 1
                    _alias_map: Dict[str, List[str]] = {}
                    for e in entity_dicts:
                        _names = [e.get("name") or ""]
                        _names += [e.get("normalized_name") or ""]
                        _names += list(e.get("original_names") or [])
                        _alias_map[entity_compare_key(e.get("name") or "")] = [
                            n for n in _names if n
                        ]
                    for h in filtered_hyper:
                        missing = unverified_members(h, content, _alias_map)
                        if missing:
                            h.setdefault("properties", {})["unverified_members"] = missing

                    return filtered_binary, filtered_hyper, raw_binary_count, raw_hyper_count, True

                except Exception as e:
                    logger.error(
                        f"[{self.name}] Chunk {chunk_idx} attempt {attempt + 1} failed: {type(e).__name__}: {e}"
                    )
                    if attempt < self.max_retries_per_chunk - 1:
                        await asyncio.sleep(2 ** (attempt + 1))
                    else:
                        self._debug_stats["chunks_failed"] += 1
                        self._failed_chunk_ids.add(chunk_idx)
                        self._incomplete_chunk_ids.add(chunk_idx)
                        logger.error(
                            f"[{self.name}] Chunk {chunk_idx} failed after {self.max_retries_per_chunk} attempts"
                        )
                        return [], [], 0, 0, False

            return [], [], 0, 0, False

        semaphore = asyncio.Semaphore(self.max_concurrent_chunks)

        from ..logging_utils import make_progress

        pbar = make_progress("Relation extraction", len(text_sources), "chunk")

        async def worker(s: Dict) -> Tuple[List[Dict], List[Dict]]:
            async with semaphore:
                result = await extract_one(s)
            if pbar is not None:
                pbar.update(1)
            return result[0], result[1]

        results = await asyncio.gather(*(worker(s) for s in text_sources), return_exceptions=True)
        if pbar is not None:
            pbar.close()

        for i, result in enumerate(results):
            if isinstance(result, BaseException):
                logger.warning(f"[{self.name}] Worker {i} failed: {result}")
                continue
            if result:
                binary, hyper = result
                all_binary.extend(binary)
                all_hyper.extend(hyper)

        if target_chunk_ids is not None:
            target = {int(x) for x in target_chunk_ids}
            present = {int(_text_source_chunk_id(s)) for s in text_sources}
            drop = (target & present) - self._incomplete_chunk_ids
            existing_binary = [
                b
                for b in (io.all_binary)
                if keep_after_dropping_chunks(b, drop)
            ]
            existing_hyper = [
                h
                for h in (io.all_hyperedges)
                if keep_after_dropping_chunks(h, drop)
            ]

            new_binary = to_binary_relations(
                all_binary, io.source_file, self.name, evidence_source
            )
            new_hyper = to_hyperedges(all_hyper, io.source_file, self.name, evidence_source)

            merged_binary = _dedupe_relations(new_binary + existing_binary)
            merged_hyper = _dedupe_hyper_objects(new_hyper + existing_hyper)
            io.binary_relations = merged_binary
            io.aligned_binary = merged_binary
            io.final_binary = merged_binary
            io.hyperedges = merged_hyper
            io.aligned_hyperedges = merged_hyper
            io.final_hyperedges = merged_hyper
        else:
            io.binary_relations = to_binary_relations(
                all_binary, io.source_file, self.name, evidence_source
            )
            io.hyperedges = to_hyperedges(all_hyper, io.source_file, self.name, evidence_source)

        if diagnosis:
            self.clear_diagnosis()

        io.metadata["relation_extraction_stats"] = {
            **self._debug_stats,
            "failed_chunk_ids": sorted(self._failed_chunk_ids),
        }

        self._log_step(
            io,
            f"Extracted {len(io.binary_relations)} binary + {len(io.hyperedges)} hyperedge "
            f"(chunks processed={self._debug_stats['chunks_processed']}, "
            f"skipped_short={self._debug_stats['chunks_skipped_short']}, "
            f"skipped_lt2_entities={self._debug_stats['chunks_skipped_entities']}, "
            f"failed={self._debug_stats['chunks_failed']}, "
            f"raw={self._debug_stats['raw_binary_total']}/{self._debug_stats['raw_hyper_total']}, "
            f"filtered={self._debug_stats['filtered_binary_total']}/{self._debug_stats['filtered_hyper_total']}, "
            f"source={evidence_source})",
            time.time() - t_start,
        )
        return io
