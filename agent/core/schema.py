# pyright: reportAttributeAccessIssue=false
import asyncio
import json
import time
import logging
from typing import Dict, List, Any, Tuple

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput, merge_into
from ..llm_factory import LLMFactory
from ..config import PipelineConfig
from ..logging_utils import make_progress

logger = logging.getLogger(__name__)


class NormalizedRelation(BaseModel):
    normalized_relation: str = Field(
        default="",
        description="Normalized relation phrase, keeping the head-to-tail direction; keep "
        "the original wording when unsure",
    )


class BatchItem(BaseModel):
    index: int = Field(default=0, description="1-based index of the input relation")
    normalized_relation: str = Field(
        default="", description="Normalized relation phrase, direction preserved"
    )


class BatchNormalizeResult(BaseModel):
    results: List[BatchItem] = Field(
        default_factory=list, description="Normalization result for each input relation"
    )


RULES = (
    "Do not reverse the direction. The head and tail entities define it; keep the "
    "relation phrase consistent with the given order.\n"
    "Rules:\n"
    "1. Passive voice -> preposition form (keep direction): "
    "'was inhibited by' -> 'inhibited_by', 'is activated by' -> 'activated_by', "
    "'is associated to' -> 'associated_with', 'is mediated by' -> 'mediated_by'\n"
    "2. Keep specific modifiers: 'allosterically inhibits' -> keep as-is\n"
    "3. Vague relations with type-based heuristics: "
    "DRUG->DISEASE 'affects' -> 'treats' or 'causes'; "
    "GENE/PROTEIN->* 'affects' -> 'regulates'; default -> 'associated_with'\n"
    "4. Compress redundancy: 'has been shown to inhibit' -> 'inhibits' (only if direction is correct)\n"
    "5. If uncertain, keep the original"
)

NORMALIZE_PROMPT = f"""Normalize the relation phrase. Output a valid JSON object with a single key "normalized_relation".

{RULES}

Relation: {{relation}}
Head type: {{head_type}}
Tail type: {{tail_type}}

Output ONLY valid JSON. Do NOT include any explanation or markdown.
Example: {{"normalized_relation": "inhibits"}}"""

NORMALIZE_BATCH_PROMPT = (
    "Normalize each relation phrase below. Output a valid JSON object with a single key 'results'.\n\n"
    + RULES
    + "\n\n"
    "Relations:\n{relations_block}\n\n"
    "Return ONLY valid JSON. Do NOT include any explanation or markdown.\n"
    'Example: {{"results": [{{"index": 1, "normalized_relation": "inhibits"}}]}}'
)


def _r3(r: Any) -> float:
    if isinstance(r, dict):
        return (r.get("confidence", 0.0) + r.get("clarity", 0.0) + r.get("relevance", 0.0)) / 3.0
    return (r.confidence + r.clarity + r.relevance) / 3.0


#: 合并证据句的上限：表 5 的"来源忠实度"审计与人工复核要看多条证据，
#: 但不设上限会让证据字段无限膨胀（跨块/跨文档的同一关系会被合并很多次）。
MAX_MERGED_EVIDENCE = 5
MAX_MERGED_EVIDENCE_CHARS = 800


def _evidence_of(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("evidence_sentence") or "")
    return str(getattr(item, "evidence_sentence", "") or "")


def _combine_evidence(texts: List[str]) -> str:
    """去重后按出现顺序拼接证据句，最多 5 条 / 800 字。

    只保留打分最高的那条证据会丢掉其它来源的支撑句；字段名与类型保持不变，
    仍是字符串，多条用 '; ' 连接。历史合并结果本身就是 '; ' 拼过的，先按分隔符
    拆开再逐句去重 —— 否则同一条关系被反复合并时，同一句话会被重复追加。
    """
    seen = set()
    picked: List[str] = []
    for raw in texts:
        for part in str(raw or "").split(";"):
            text = part.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            picked.append(text)
            if len(picked) >= MAX_MERGED_EVIDENCE:
                break
        if len(picked) >= MAX_MERGED_EVIDENCE:
            break
    joined = "; ".join(picked)
    if len(joined) > MAX_MERGED_EVIDENCE_CHARS:
        joined = joined[:MAX_MERGED_EVIDENCE_CHARS].rstrip()
    return joined


def _merge_sources(keep: Any, drop: Any) -> None:
    """合并来源（文件 ↔ 分块索引 成对），支持 dict 和对象。

    只并分块索引是不够的：跨文档合并后编号集合与文件集合来自不同来源，
    (file, chunk_id) 配对失效，将无法再从 KG 回溯原文。
    """
    try:
        merge_into(keep, drop)
    except Exception as e:
        logger.warning(f"[schema dedup] merge sources failed: {e}")

    merged = _combine_evidence([_evidence_of(keep), _evidence_of(drop)])
    if not merged:
        return
    if isinstance(keep, dict):
        keep["evidence_sentence"] = merged
    else:
        keep.evidence_sentence = merged


class SchemaAlignmentAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="SchemaAlignmentAgent")
        scfg = PipelineConfig().agent_chain.get("schema_alignment", {})

        self.temperature = config.get("temperature", scfg.get("temperature", 0.0))
        self.timeout = config.get("timeout", scfg.get("timeout", 30.0))
        self.batch_size = int(scfg.get("batch_size", config.get("batch_size", 20)))
        self.batch_concurrency = int(
            scfg.get("batch_concurrency", config.get("batch_concurrency", 3))
        )

        self._stats = {"total": 0, "changed": 0, "kept": 0, "deduped": 0, "llm_calls": 0}

    def _quick_dedup(self, relations: List, hyperedges: List) -> int:
        n_removed = 0

        keep_r: Dict[tuple, Any] = {}
        for r in relations:
            if isinstance(r, dict):
                key = (
                    str(r.get("head", "")).strip().lower(),
                    str(r.get("relation", "")).strip().lower(),
                    str(r.get("tail", "")).strip().lower(),
                )
            else:
                key = (r.head.strip().lower(), r.relation.strip().lower(), r.tail.strip().lower())
            score = _r3(r)
            if key in keep_r:
                n_removed += 1
                best, bs = keep_r[key]
                if score > bs + 1e-9:
                    _merge_sources(r, best)
                    keep_r[key] = (r, score)
                else:
                    _merge_sources(best, r)
            else:
                keep_r[key] = (r, score)
        relations[:] = [x[0] for x in keep_r.values()]

        keep_h: Dict[tuple, Any] = {}
        for h in hyperedges:
            if isinstance(h, dict):
                names = sorted(
                    {
                        (n or "").strip().lower()
                        for n in (h.get("entities") or [])
                        if n and str(n).strip()
                    }
                )
            else:
                names = sorted(
                    {(n or "").strip().lower() for n in (h.entities or []) if n and str(n).strip()}
                )
            key = tuple(names)
            if not key:
                continue
            score = _r3(h)
            if key in keep_h:
                n_removed += 1
                best, bs = keep_h[key]
                if score > bs + 1e-9:
                    _merge_sources(h, best)
                    keep_h[key] = (h, score)
                else:
                    _merge_sources(best, h)
            else:
                keep_h[key] = (h, score)
        hyperedges[:] = [x[0] for x in keep_h.values()]

        if n_removed:
            logger.info(f"[{self.name}] quick dedup removed {n_removed} duplicate binary/hyperedge")
        return n_removed

    async def _normalize_batch(self, rows: List[Tuple[str, str, str]]) -> List[str]:
        if not rows:
            return []

        block = "\n\n".join(
            f"[Relation {i + 1}]\nRelation: {r}\nHead type: {h or 'unknown'}\nTail type: {t or 'unknown'}"
            for i, (r, h, t) in enumerate(rows)
        )
        prompt = NORMALIZE_BATCH_PROMPT.format(relations_block=block)

        try:
            llm = self._build_llm(temperature=self.temperature)
            structured_llm = llm.with_structured_output(BatchNormalizeResult, include_raw=True)
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(
                        content="You are a biomedical relation normalization expert. Always output valid JSON."
                    ),
                    HumanMessage(content=prompt),
                ],
            )

            # 处理返回结果（可能是 Pydantic 对象或 dict）
            if hasattr(response, "results"):
                results_dict = {
                    item.index: item.normalized_relation for item in (response.results or [])
                }
                return [
                    (results_dict.get(i + 1) or r).strip() for i, (r, _h, _t) in enumerate(rows)
                ]

            if isinstance(response, dict) and "results" in response:
                results_dict = {}
                for item in response.get("results", []):
                    if isinstance(item, dict) and "index" in item:
                        results_dict[item["index"]] = item.get("normalized_relation", "").strip()
                if results_dict:
                    return [
                        results_dict.get(i + 1, r).strip() for i, (r, _h, _t) in enumerate(rows)
                    ]

            logger.warning(
                f"[{self.name}] batch normalize: no results extracted, falling back per-relation"
            )
            results = []
            for r, h, t in rows:
                results.append(await self._normalize_single(r, h, t))
            return results

        except Exception as e:
            logger.warning(f"[{self.name}] batch normalize failed ({e}); falling back per-relation")
            results = []
            for r, h, t in rows:
                results.append(await self._normalize_single(r, h, t))
            return results

    async def _normalize_single(
        self, relation: str, head_type: str = "", tail_type: str = ""
    ) -> str:
        if not relation or not relation.strip():
            return relation

        cleaned = relation.strip()
        try:
            llm = self._build_llm(temperature=self.temperature)
            structured_llm = llm.with_structured_output(NormalizedRelation, include_raw=True)
            prompt = NORMALIZE_PROMPT.format(
                relation=cleaned,
                head_type=head_type or "unknown",
                tail_type=tail_type or "unknown",
            )
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(
                        content="You are a biomedical relation normalization expert. Always output valid JSON."
                    ),
                    HumanMessage(content=prompt),
                ],
            )

            if hasattr(response, "normalized_relation"):
                result = (response.normalized_relation or "").strip()
                if result:
                    return result

            if isinstance(response, dict) and "normalized_relation" in response:
                result = response.get("normalized_relation", "").strip()
                if result:
                    return result

            # 如果 response 是字符串，尝试从中提取
            if isinstance(response, str):
                try:
                    data = json.loads(response)
                    if isinstance(data, dict) and "normalized_relation" in data:
                        result = data["normalized_relation"].strip()
                        if result:
                            return result
                except json.JSONDecodeError:
                    pass

            logger.warning(
                f"[{self.name}] single normalize: could not extract result, keeping original: {cleaned}"
            )
            return cleaned

        except Exception as e:
            logger.warning(f"[{self.name}] single normalize failed: {e}")
            return cleaned

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        self._stats = {"total": 0, "changed": 0, "kept": 0, "deduped": 0, "llm_calls": 0}

        self._stats["deduped"] = self._quick_dedup(io.binary_relations, io.hyperedges)

        batch_size = max(1, self.batch_size)
        concurrency = max(1, self.batch_concurrency)
        semaphore = asyncio.Semaphore(concurrency)
        pbar = make_progress("Relation alignment", len(io.binary_relations), "rel")

        pending = []
        for b in io.binary_relations:
            if isinstance(b, dict):
                rel, ht, tt = b.get("relation", ""), b.get("head_type", ""), b.get("tail_type", "")
            else:
                rel, ht, tt = b.relation, b.head_type, b.tail_type
            self._stats["total"] += 1
            if rel and rel.strip():
                pending.append((rel.strip(), ht, tt, b))
            else:
                if pbar is not None:
                    pbar.update(1)

        if pending:

            def _chunks(lst, n):
                for i in range(0, len(lst), n):
                    yield lst[i : i + n]

            async def process_group(group):
                async with semaphore:
                    rows = [(r, h, t) for (r, h, t, _b) in group]
                    self._stats["llm_calls"] += 1
                    norms = await self._normalize_batch(rows)
                    for (r, _h, _t, b), norm in zip(group, norms):
                        self._set_relation(b, norm)
                        if norm != r:
                            self._stats["changed"] += 1
                        else:
                            self._stats["kept"] += 1
                        if pbar is not None:
                            pbar.update(1)

            groups = list(_chunks(pending, batch_size))
            await asyncio.gather(*(process_group(g) for g in groups))

        if pbar is not None:
            pbar.close()

        io.aligned_binary = io.binary_relations
        io.aligned_hyperedges = io.hyperedges
        # Keep the `final_*` fallbacks in step with the deduplicated lists. Both
        # IntermediateOutput.all_binary and Orchestrator._build_result prefer
        # io.final_* over io.aligned_*, so a stale pre-dedup list left there by the
        # block-correction path silently undid this deduplication step.
        io.final_binary = io.binary_relations
        io.final_hyperedges = io.hyperedges

        logger.info(
            f"[{self.name}] total={self._stats['total']}, "
            f"changed={self._stats['changed']}, kept={self._stats['kept']}, "
            f"deduped={self._stats['deduped']}, llm_calls={self._stats['llm_calls']}"
        )
        self._log_step(
            io,
            f"changed {self._stats['changed']} relations "
            f"({self._stats['deduped']} deduped, {self._stats['llm_calls']} llm calls)",
            time.time() - t_start,
        )
        return io

    def _set_relation(self, b: Any, norm: str) -> None:
        if isinstance(b, dict):
            b["relation"] = norm
        else:
            b.relation = norm
