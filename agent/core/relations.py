import asyncio
import json
import time
import logging
from typing import Dict, List, Any, Optional, Tuple

from pydantic import BaseModel, Field, ConfigDict, field_validator
from langchain_core.messages import SystemMessage, HumanMessage

from ..base_agent import BaseAgent
from ..data_types import (
    IntermediateOutput,
    BinaryRelation,
    Hyperedge,
    KGEntity,
    source_chunk_ids as _chunk_ids_of,
)
from ..llm_factory import LLMFactory
from ..config import PipelineConfig, entity_compare_key
from ..json_utils import repair_json_text
from .extraction import _ALLOWED_TYPES, _TYPE_BY_UPPER
from .annotator import reannotate_with_entities

logger = logging.getLogger(__name__)


class BinaryRelationModel(BaseModel):
    source: str = Field(default="", max_length=100)
    source_type: str = Field(default="Other", max_length=30)
    target: str = Field(default="", max_length=100)
    target_type: str = Field(default="Other", max_length=30)
    relation: str = Field(default="", max_length=100)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    clarity: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_sentence: str = Field(default="", max_length=500)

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
    entities: List[HyperEdgeEntityModel] = Field(default_factory=list)
    description: str = Field(default="", max_length=500)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    clarity: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_sentence: str = Field(default="", max_length=500)

    model_config = ConfigDict(extra="forbid")


# 输出解析：容忍模型"跑飞"。模型偶发确定性重复循环（temp=0.0 下重试会复现同一循环），
# 同一条记录被连吐 N 遍，撞上上下文上限后 JSON 被截断，整体 json.loads 失败 → 整块作废。
# 限制输出长度只会截断得更早，所以改为：
#   1) 拿**原始文本**自己解析，不走 OpenAI SDK 的 structured parse（Ollama 不认
#      response_format）；
#   2) 整体解析失败时用括号配平抠出已闭合的数组元素（抢救）；
#   3) 无论哪条路径都按内容去重，循环产生的重复会塌缩回一条。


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
    """按模型字段裁剪 + 截断超长字符串后校验成 dict；校验不过返回 None。"""
    fields = set(model_cls.model_fields.keys())
    clean = {k: v for k, v in item.items() if k in fields}

    for k in ("source", "target", "relation"):
        if isinstance(clean.get(k), str) and len(clean[k]) > 100:
            clean[k] = clean[k][:100]
    for k in ("description", "evidence_sentence"):
        if isinstance(clean.get(k), str) and len(clean[k]) > 500:
            clean[k] = clean[k][:500]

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


# 流式"跑飞"守卫：生成过程中边收边扫，发现模型在复读同一条记录就立刻断开，改用已收到
# 的部分做抢救。判的是**输出退化**（在重复自己）而非输出长度，正常回答不受影响。
# 下面三个常量是判据：单条重复次数、启用去重率判据的最少条数、去重率下限。

#: 同一条记录重复出现几次就判定跑飞
LOOP_GUARD_REPEAT_LIMIT = 3
#: 至少凑够这么多条才启用"去重率"判据
LOOP_GUARD_MIN_ITEMS = 8
#: 去重率低于这个值就判定跑飞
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
Common relation patterns (examples, not an exhaustive list):
- INHIBITION: inhibits, suppresses, blocks, down-regulates, reduces, prevents
- ACTIVATION: activates, stimulates, up-regulates, enhances, promotes, induces
- CAUSATION: causes, leads to, results in, triggers, contributes to
- ASSOCIATION: associated with, correlated with, linked to, related to
- THERAPEUTIC: treats, alleviates, ameliorates, prevents, cures, mitigates
- REGULATION: regulates, controls, modulates, governs, mediates
- INTERACTION: interacts with, binds to, complexes with, targets
- METABOLISM: metabolizes, converts, synthesizes, degrades, cleaves

Use the most specific relation that describes the relationship.
"""

    negation_rules = """
Negation:
- Do not extract relationships from negated statements.
- Negation indicators: "does not", "no evidence", "fails to", "absence of", "not
  observed", "without", "lack of", "contrary to", "despite", "unable to", "not
  associated", "no correlation", "independent of", "not mediated by".
- Examples:
  * "Drug X does not inhibit protein Y" -> no relation.
  * "No association was found between gene A and disease B" -> no relation.
  * "Drug X failed to reduce symptom Y" -> no relation.
- When a sentence holds both a negation and a positive statement, extract the positive
  part only.
- When negation is unclear, prefer not to extract.
"""

    evidence_quality = """
Evidence quality:
- Support every relation with a direct evidence sentence from the text.
- The evidence sentence should contain both the source and the target entity.
- Ambiguous evidence, or evidence that only implies the relation, gets lower confidence
  (0.3-0.5).
- Direct explicit statements get higher confidence (0.7-0.9).
- Quantitative evidence (p-values, fold-changes, IC50 values) raises confidence.
"""

    scope_constraint = """
Extraction scope:
- Extract only relationships between biomedical entities (genes, proteins, drugs,
  diseases, and so on).
- Do not extract relationships involving administrative entities (authors, institutions,
  grants).
- Do not extract relationships describing publication metadata.
- Do not extract relationships that are purely methodological without biological
  significance.
- If the source or target entity is not clearly biomedical, skip the relationship.
"""

    return f"""Extract binary relationships from the text below.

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
      "relation": "", "confidence": 0.0, "clarity": 0.0, "relevance": 0.0, "evidence_sentence": ""}}
]}}

Rules:
- If no binary relations exist in the text, return {{"relations": []}}
- All confidence/clarity/relevance scores MUST be between 0.0 and 1.0
- Evidence sentence MUST be a direct quote from the text
- Do NOT extract relations from negated statements
- Do NOT extract relations involving non-biomedical entities
- Do NOT include explanations, markdown, or any text outside the JSON object"""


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
- A hyperedge represents a meaningful multi-entity relationship: a biological process,
  pathway or regulatory network.
- Do not extract hyperedges that are purely administrative or methodological.
"""

    return f"""Extract hyperedges (n-ary relationships involving 3 or more entities) from the text below.

{scope_constraint}

Available entities (each hyperedge needs 3+ entities from this list):
{entity_list}

{feedback_section}
{diagnosis_section}
{annotation_note}
{negation_rules}

Each hyperedge: entities (list of name+type), description (a sentence), confidence (0-1),
clarity (0-1), relevance (0-1), evidence_sentence.

Text:
{text}

Output a single JSON object with this schema:
{{"hyperedges": [
    {{"entities": [{{"name":"", "type":""}}], "description":"", 
      "confidence":0.0, "clarity":0.0, "relevance":0.0, "evidence_sentence":""}}
]}}

Rules:
- Each hyperedge contains at least 3 entities from the list above
- The description is one clear sentence describing the relationship
- All scores are between 0.0 and 1.0
- The evidence sentence is a direct quote from the text
- If the text holds no hyperedges, return {{"hyperedges": []}}
- Output the JSON object only, with no explanation, markdown or other text"""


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

    if len(entities) < 3:
        logger.debug(f"[Chunk {chunk_index}] Skipping: only {len(entities)} entities (<3)")
        return [], []

    llm_binary = llm_factory.create(model=model, temperature=temperature, timeout=timeout)
    llm_hyper = llm_factory.create(model=model, temperature=temperature, timeout=timeout)

    #: 候选实体数决定候选实体对的数量（n 个实体 → n(n-1) 对），直接影响模型会不会"穷举式"过度生成。
    max_entities = int(config.get("max_entities_in_context", 80) or 80)
    loop_guard = bool(config.get("loop_guard", True))
    loop_guard_repeat_limit = int(
        config.get("loop_guard_repeat_limit", LOOP_GUARD_REPEAT_LIMIT) or LOOP_GUARD_REPEAT_LIMIT
    )
    binary_prompt = build_binary_prompt(
        chunk_text, entities, feedback_context, diagnosis, max_entities=max_entities
    )
    hyper_prompt = build_hyperedge_prompt(
        chunk_text, entities, feedback_context, diagnosis, max_entities=max_entities
    )

    async def call_binary():
        # 单次调用即可：重试策略归 RelationExtractionAgent.extract_one 管，传输层错误由
        # _RetryingChat 兜，这里再套重试只会成倍放大调用次数。
        #
        # 走流式 + 跑飞守卫，且不走 with_structured_output —— 后者把解析交给 OpenAI SDK，
        # 撞上上下文上限时直接抛 LengthFinishReasonError，原始文本拿不回来。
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

    results = await asyncio.gather(call_binary(), call_hyper(), return_exceptions=True)
    binary_relations, hyperedges = results[0], results[1]

    # 一个分支失败不连坐另一个：已抽到的结果保留，两边都挂才抛出，交由上层重试。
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
    # 端点白名单：source/target 必须落在**本块抽出的实体表**里（用实体比较键比较，
    # 大小写、空白、连字符与单复数差异都不算）。端点不在表里的关系接不上任何节点，
    # 还会白白撑大下游 dedup 的候选量（max_embedding_candidates 是静默截断）。
    entity_keys = {entity_compare_key(e.get("name", "")) for e in entities if e.get("name")}
    entity_keys.discard("")

    MIN_CONFIDENCE = 0.3

    filtered = []
    dropped = 0
    dropped_low_confidence = 0
    dropped_invalid = 0
    dropped_endpoint = 0
    for r in relations or []:
        if r is None:
            continue

        if r.get("confidence", 0) < MIN_CONFIDENCE:
            dropped += 1
            dropped_low_confidence += 1
            logger.debug(
                f"Filtered relation due to low confidence: {r.get('confidence', 0):.2f} < {MIN_CONFIDENCE}"
            )
            continue

        source = r.get("source", "").strip()
        target = r.get("target", "").strip()
        if not source or not target or not r.get("relation"):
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
            f"low_confidence={dropped_low_confidence}, invalid={dropped_invalid}, "
            f"endpoint_not_in_chunk={dropped_endpoint})"
        )
    return filtered


def filter_hyperedges(hyperedges: List[Dict], entities: List[Dict]) -> List[Dict]:
    # 与二分关系同一套端点白名单与比较键：超边成员不在本块实体表里就不算数。
    entity_keys = {entity_compare_key(e.get("name", "")) for e in entities if e.get("name")}
    entity_keys.discard("")

    MIN_CONFIDENCE = 0.3

    filtered = []
    dropped = 0
    dropped_low_confidence = 0
    dropped_invalid = 0
    dropped_endpoint = 0
    for h in hyperedges or []:
        if h is None:
            continue

        if h.get("confidence", 0) < MIN_CONFIDENCE:
            dropped += 1
            dropped_low_confidence += 1
            logger.debug(
                f"Filtered hyperedge due to low confidence: {h.get('confidence', 0):.2f} < {MIN_CONFIDENCE}"
            )
            continue

        raw = h.get("entities", [])
        if len(raw) < 3 or not h.get("description"):
            dropped += 1
            dropped_invalid += 1
            continue
        matched = []
        unmatched = 0
        for e in raw:
            name = e.get("name", "").strip()
            if name and entity_compare_key(name) in entity_keys:
                matched.append({"name": name, "type": e.get("type", "Other")})
            else:
                unmatched += 1
        if len(matched) >= 3:
            h["entities"] = matched
            filtered.append(h)
        else:
            dropped += 1
            dropped_endpoint += 1
            logger.debug(
                f"Filtered hyperedge: {raw} (only {len(matched)}/{len(raw)} entities "
                f"in list, {unmatched} outside the chunk entity table)"
            )
    if dropped > 0:
        logger.debug(
            f"filter_hyperedges: kept {len(filtered)}/{len(hyperedges)} (dropped {dropped}: "
            f"low_confidence={dropped_low_confidence}, invalid={dropped_invalid}, "
            f"endpoint_not_in_chunk={dropped_endpoint})"
        )
    return filtered


def to_binary_relations(
    dicts: List[Dict], source_file: str = None, agent_name: str = "RelationExtractionAgent"
) -> List[BinaryRelation]:
    seen = set()
    results = []
    for d in dicts or []:
        if d is None:
            continue
        key = f"{d.get('source', '').lower()}__{d.get('relation', '').lower()}__{d.get('target', '').lower()}"
        if key in seen:
            continue
        seen.add(key)

        has_conf = d.get("confidence") is not None
        has_clar = d.get("clarity") is not None
        has_rel = d.get("relevance") is not None
        chunk_id = d.get("chunk_index", -1)

        results.append(
            BinaryRelation(
                head=d.get("source", ""),
                relation=d.get("relation", ""),
                tail=d.get("target", ""),
                confidence=d.get("confidence", 0.0) if has_conf else 0.0,
                clarity=d.get("clarity", 0.0) if has_clar else 0.0,
                relevance=d.get("relevance", 0.0) if has_rel else 0.0,
                source=agent_name,
                evidence_sentence=d.get("evidence_sentence", ""),
                head_type=d.get("source_type", "Other"),
                tail_type=d.get("target_type", "Other"),
                has_confidence=has_conf,
                has_clarity=has_clar,
                has_relevance=has_rel,
                properties={
                    "score_source": "llm" if (has_conf and has_clar and has_rel) else "partial"
                },
                source_file=source_file,
                source_chunk_ids=[chunk_id] if chunk_id >= 0 else [],
            )
        )
    return results


def to_hyperedges(
    dicts: List[Dict], source_file: str = None, agent_name: str = "RelationExtractionAgent"
) -> List[Hyperedge]:
    seen = set()
    results = []
    for d in dicts or []:
        if d is None:
            continue
        entities = d.get("entities", [])
        names = [e.get("name", "") for e in entities]
        types = [e.get("type", "Other") for e in entities]
        if len(names) < 3 or not all(str(n).strip() for n in names):
            # Hyperedges carrying a blank member cannot be resolved to any node.
            continue
        key = "|".join(sorted([n.lower() for n in names]))
        if key in seen:
            continue
        seen.add(key)

        has_conf = d.get("confidence") is not None
        has_clar = d.get("clarity") is not None
        has_rel = d.get("relevance") is not None
        chunk_id = d.get("chunk_index", -1)

        results.append(
            Hyperedge(
                entities=names,
                entity_types=types,
                description=d.get("description", ""),
                confidence=d.get("confidence", 0.0) if has_conf else 0.0,
                clarity=d.get("clarity", 0.0) if has_clar else 0.0,
                relevance=d.get("relevance", 0.0) if has_rel else 0.0,
                source=agent_name,
                evidence_sentence=d.get("evidence_sentence", ""),
                has_confidence=has_conf,
                has_clarity=has_clar,
                has_relevance=has_rel,
                properties={
                    "score_source": "llm" if (has_conf and has_clar and has_rel) else "partial"
                },
                source_file=source_file,
                source_chunk_ids=[chunk_id] if chunk_id >= 0 else [],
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
        self.quality_threshold = config.get("chunk_quality_threshold", 0.5)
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
        enable_correction = io.metadata.get("enable_correction", False)

        if diagnosis:
            self._diagnosis = diagnosis

        self._debug_stats = {k: 0 for k in self._debug_stats}

        entities = io.normalized_entities or io.entities
        if not entities:
            raise RuntimeError(f"[{self.name}] No entities available")

        chunk_entity_map = {}
        for e in entities:
            for chunk_id in _chunk_ids_of(e):
                if chunk_id is not None and chunk_id >= 0:
                    chunk_entity_map.setdefault(chunk_id, []).append(e)

        if not chunk_entity_map:
            raise RuntimeError(f"[{self.name}] No entities with source_chunk_ids")

        if self.use_summary and io.summaries:
            text_sources = io.summaries
        elif io.relevant_segments:
            text_sources = io.relevant_segments
        else:
            text_sources = io.segments

        if not text_sources:
            raise RuntimeError(f"[{self.name}] No text sources available")

        if target_chunk_ids is not None:
            text_sources = [s for s in text_sources if s.get("chunk_index", -1) in target_chunk_ids]
            if not text_sources:
                logger.info(
                    f"[{self.name}] No chunks to process for target_chunk_ids={target_chunk_ids}"
                )
                return io

        if len(text_sources) > self.max_chunks:
            text_sources = text_sources[: self.max_chunks]

        all_binary, all_hyper = [], []

        def _build_entity_dicts(chunk_entities: List[KGEntity]) -> List[Dict]:
            entity_dicts = []
            for e in chunk_entities:
                if isinstance(e, KGEntity):
                    entity_dicts.append(
                        {
                            "name": e.name,
                            "type": e.entity_type,
                            "description": e.description,
                            "properties": e.properties,
                            "confidence": e.quality.confidence,
                            "clarity": e.quality.clarity,
                            "relevance": e.quality.relevance,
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
                chunk_idx = s.get("chunk_index", -1)
            else:
                content = str(s) if s else ""
                chunk_idx = -1

            if not content or len(content) < 30:
                logger.debug(
                    f"[{self.name}] Chunk {chunk_idx}: content too short ({len(content)} chars)"
                )
                self._debug_stats["chunks_skipped_short"] += 1
                return [], [], 0, 0, False

            chunk_entities = chunk_entity_map.get(chunk_idx, [])
            if len(chunk_entities) < 3:
                logger.debug(
                    f"[{self.name}] Chunk {chunk_idx}: only {len(chunk_entities)} entities (<3)"
                )
                self._debug_stats["chunks_skipped_entities"] += 1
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

                    self._debug_stats["raw_binary_total"] += raw_binary_count
                    self._debug_stats["raw_hyper_total"] += raw_hyper_count
                    self._debug_stats["filtered_binary_total"] += len(filtered_binary)
                    self._debug_stats["filtered_hyper_total"] += len(filtered_hyper)
                    self._debug_stats["chunks_processed"] += 1

                    if enable_correction:
                        all_rels = filtered_binary + filtered_hyper
                        if all_rels:
                            avg_conf = sum(r.get("confidence", 0) for r in all_rels) / len(all_rels)
                            if (
                                avg_conf < self.quality_threshold
                                and attempt < self.max_retries_per_chunk - 1
                            ):
                                await asyncio.sleep(2 ** (attempt + 1))
                                continue

                    return filtered_binary, filtered_hyper, raw_binary_count, raw_hyper_count, True

                except Exception as e:
                    logger.error(
                        f"[{self.name}] Chunk {chunk_idx} attempt {attempt + 1} failed: {type(e).__name__}: {e}"
                    )
                    if attempt < self.max_retries_per_chunk - 1:
                        await asyncio.sleep(2 ** (attempt + 1))
                    else:
                        self._debug_stats["chunks_failed"] += 1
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
            existing_binary = []
            for b in io.final_binary or io.aligned_binary or io.binary_relations:
                if not any(cid in target_chunk_ids for cid in _chunk_ids_of(b)):
                    existing_binary.append(b)
            existing_hyper = []
            for h in io.final_hyperedges or io.aligned_hyperedges or io.hyperedges:
                if not any(cid in target_chunk_ids for cid in _chunk_ids_of(h)):
                    existing_hyper.append(h)

            new_binary = to_binary_relations(all_binary, io.source_file, self.name)
            new_hyper = to_hyperedges(all_hyper, io.source_file, self.name)

            io.binary_relations = existing_binary + new_binary
            io.aligned_binary = existing_binary + new_binary
            io.final_binary = existing_binary + new_binary
            io.hyperedges = existing_hyper + new_hyper
            io.aligned_hyperedges = existing_hyper + new_hyper
            io.final_hyperedges = existing_hyper + new_hyper
        else:
            io.binary_relations = to_binary_relations(all_binary, io.source_file, self.name)
            io.hyperedges = to_hyperedges(all_hyper, io.source_file, self.name)

        if diagnosis:
            self.clear_diagnosis()

        io.metadata["relation_extraction_stats"] = dict(self._debug_stats)

        # `_debug_stats` 从来没有人读，这里落一条日志，让逐块的产出
        # （raw → filtered → kept）在调抽取时可见。
        self._log_step(
            io,
            f"Extracted {len(io.binary_relations)} binary + {len(io.hyperedges)} hyperedge "
            f"(chunks processed={self._debug_stats['chunks_processed']}, "
            f"skipped_short={self._debug_stats['chunks_skipped_short']}, "
            f"skipped_lt3_entities={self._debug_stats['chunks_skipped_entities']}, "
            f"failed={self._debug_stats['chunks_failed']}, "
            f"raw={self._debug_stats['raw_binary_total']}/{self._debug_stats['raw_hyper_total']}, "
            f"filtered={self._debug_stats['filtered_binary_total']}/{self._debug_stats['filtered_hyper_total']})",
            time.time() - t_start,
        )
        return io
