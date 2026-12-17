"""Schema 对齐与批量归一化智能体。把抽取结果映射到统一类型并合并重复项。"""
from __future__ import annotations

import asyncio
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

class BatchItem(BaseModel):
    index: int = Field(default=0, description="1-based index of the input relation")
    normalized_relation: str = Field(
        default="", description="Normalized relation phrase, direction preserved"
    )
    swap_endpoints: bool = Field(
        default=False,
        description="True when the phrase is passive and head/tail must be exchanged",
    )

class BatchNormalizeResult(BaseModel):
    results: List[BatchItem] = Field(
        default_factory=list, description="Normalization result for each input relation"
    )

RULES = (
    "The triple is read as head -> relation -> tail, so the phrase MUST be an active verb\n"
    "phrase whose subject is the head and whose object is the tail.\n"
    "Rules:\n"
    "1. Passive or reversed phrasing: 'X is inhibited by Y', 'X expression was altered by Y',\n"
    "   'X is mediated by Y'. Here the tail acts on the head. Set swap_endpoints=true and\n"
    "   return the ACTIVE phrase, so that after exchanging head/tail the triple reads\n"
    "   Y -> relation -> X ('inhibits', 'alters_expression_of', 'mediates').\n"
    "2. Symmetric phrases never swap: 'associated with', 'correlates with', 'interacts with',\n"
    "   'belongs to'. Set swap_endpoints=false and normalise the wording only\n"
    "   ('is associated to' -> 'associated_with').\n"
    "3. Keep specific modifiers: 'allosterically inhibits' -> keep as-is.\n"
    "4. Vague relations with type-based heuristics: "
    "DRUG->DISEASE 'affects' -> 'treats' or 'causes'; "
    "GENE/PROTEIN->* 'affects' -> 'regulates'; default -> 'associated_with'.\n"
    "5. Compress redundancy: 'has been shown to inhibit' -> 'inhibits'.\n"
    "6. Never emit category names (ACTIVATION, INHIBITION, CAUSATION, REGULATION,\n"
    "   ASSOCIATION, INTERACTION); always emit the verb phrase.\n"
    "7. If uncertain whether the phrase is reversed, keep the original wording and set\n"
    "   swap_endpoints=false."
)

NORMALIZE_BATCH_PROMPT = (
    "Normalize each relation phrase below. Output a valid JSON object with a single key 'results'.\n\n"
    + RULES
    + "\n\n"
    "Relations:\n{relations_block}\n\n"
    "Return ONLY valid JSON. Do NOT include any explanation or markdown.\n"
    'Example: {{"results": [{{"index": 1, "normalized_relation": "inhibits", '
    '"swap_endpoints": true}}]}}'
)

def _dedup_priority(r: Any) -> float:
    """重复条目里留哪条：证据句更长的优先。

    抽取阶段没有模型自评分，不能用模型给的分数给重复项排序；证据长度是这里唯一
    可核验的代理量（覆盖的原文更多），同分时保持输入顺序。
    """
    return float(len(_evidence_of(r)))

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

        def _rel_key(r: Any) -> tuple:
            if isinstance(r, dict):
                props = r.get("properties") or {}
                head = str(props.get("head_id") or r.get("head", "")).strip().lower()
                tail = str(props.get("tail_id") or r.get("tail", "")).strip().lower()
                rel = str(r.get("relation", "")).strip().lower()
            else:
                props = getattr(r, "properties", {}) or {}
                head = str(props.get("head_id") or r.head).strip().lower()
                tail = str(props.get("tail_id") or r.tail).strip().lower()
                rel = r.relation.strip().lower()
            return (head, rel, tail)

        def _hyper_key(h: Any) -> tuple:
            if isinstance(h, dict):
                ids = (h.get("properties") or {}).get("entity_ids") or []
                names = [str(x or "").strip().lower() for x in (h.get("entities") or [])]
            else:
                ids = (getattr(h, "properties", {}) or {}).get("entity_ids") or []
                names = [str(x or "").strip().lower() for x in (h.entities or [])]
            desc = " ".join(str((h.get("description") if isinstance(h, dict) else getattr(h, "description", "")) or "").lower().split())
            if ids and len(ids) == len(names):
                members = tuple(sorted(str(i or n) for i, n in zip(ids, names)))
            else:
                members = tuple(sorted({n for n in names if n}))
            return members + (desc,)

        keep_r: Dict[tuple, Any] = {}
        for r in relations:
            key = _rel_key(r)
            score = _dedup_priority(r)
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
            key = _hyper_key(h)
            if not key:
                continue
            score = _dedup_priority(h)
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

    async def _normalize_batch(
        self, rows: List[Tuple[str, str, str, str, str]]
    ) -> List[Tuple[str, bool]]:
        """返回 (规范短语, 是否交换头尾)。行格式：(relation, head, tail, head_type, tail_type)。"""
        if not rows:
            return []

        block = "\n\n".join(
            f"[Relation {i + 1}]\nRelation: {r}\nHead entity: {hd or 'unknown'}\n"
            f"Tail entity: {tl or 'unknown'}\nHead type: {h or 'unknown'}\n"
            f"Tail type: {t or 'unknown'}"
            for i, (r, hd, tl, h, t) in enumerate(rows)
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

            results_map: dict = {}
            if hasattr(response, "results"):
                results_map = {
                    item.index: (item.normalized_relation, bool(item.swap_endpoints))
                    for item in (response.results or [])
                }
            elif isinstance(response, dict) and "results" in response:
                for item in response.get("results", []):
                    if isinstance(item, dict) and "index" in item:
                        results_map[item["index"]] = (
                            str(item.get("normalized_relation", "")).strip(),
                            bool(item.get("swap_endpoints", False)),
                        )

            if results_map:
                out: List[Tuple[str, bool]] = []
                for i, (r, hd, tl, h, t) in enumerate(rows):
                    hit = results_map.get(i + 1)
                    if hit and (hit[0] or "").strip():
                        out.append((hit[0].strip(), hit[1]))
                        continue
                    out.append(await self._normalize_single(r, h, t, hd, tl))
                return out

            logger.warning(
                f"[{self.name}] batch normalize: no results extracted, falling back per-relation"
            )
            results = []
            for r, hd, tl, h, t in rows:
                results.append(await self._normalize_single(r, h, t, hd, tl))
            return results

        except Exception as e:
            logger.warning(f"[{self.name}] batch normalize failed ({e}); falling back per-relation")
            results = []
            for r, hd, tl, h, t in rows:
                results.append(await self._normalize_single(r, h, t, hd, tl))
            return results

    async def _normalize_single(
        self,
        relation: str,
        head_type: str = "",
        tail_type: str = "",
        head: str = "",
        tail: str = "",
    ) -> Tuple[str, bool]:
        """批量归一化失败时的逐条降级路径：保持原短语、不交换头尾。

        这里原来调 LLM 逐条归一化，用的单条提示词是 f-string：源码里的
        ``{{...}}`` 在 f-string 阶段已折成单大括号，随后 ``.format()`` 必抛
        ``KeyError``（示例 JSON 那段），所以那条 LLM 调用从未成功过，每次都落到
        异常兜底返回 ``(cleaned, False)``。删掉死提示词后直接返回同一个兜底结果，
        对外可观察行为不变。
        """
        if not relation or not relation.strip():
            return relation, False
        return relation.strip(), False

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        self._stats = {
            "total": 0,
            "changed": 0,
            "kept": 0,
            "deduped": 0,
            "llm_calls": 0,
            "swapped": 0,
        }

        self._stats["deduped"] = self._quick_dedup(io.binary_relations, io.hyperedges)

        batch_size = max(1, self.batch_size)
        concurrency = max(1, self.batch_concurrency)
        semaphore = asyncio.Semaphore(concurrency)
        pbar = make_progress("Relation alignment", len(io.binary_relations), "rel")

        pending = []
        for b in io.binary_relations:
            if isinstance(b, dict):
                rel, ht, tt = b.get("relation", ""), b.get("head_type", ""), b.get("tail_type", "")
                hd, tl = b.get("head", ""), b.get("tail", "")
            else:
                rel, ht, tt = b.relation, b.head_type, b.tail_type
                hd, tl = b.head, b.tail
            self._stats["total"] += 1
            if rel and rel.strip():
                pending.append((rel.strip(), hd, tl, ht, tt, b))
            else:
                if pbar is not None:
                    pbar.update(1)

        if pending:

            def _chunks(lst, n):
                for i in range(0, len(lst), n):
                    yield lst[i : i + n]

            async def process_group(group):
                async with semaphore:
                    rows = [(r, hd, tl, h, t) for (r, hd, tl, h, t, _b) in group]
                    self._stats["llm_calls"] += 1
                    norms = await self._normalize_batch(rows)
                    for (r, _hd, _tl, _h, _t, b), (norm, swap) in zip(group, norms):
                        if swap:
                            self._swap_ends(b)
                            self._stats["swapped"] += 1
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
        io.final_binary = io.binary_relations
        io.final_hyperedges = io.hyperedges

        logger.info(
            f"[{self.name}] total={self._stats['total']}, "
            f"changed={self._stats['changed']}, kept={self._stats['kept']}, "
            f"swapped={self._stats['swapped']}, "
            f"deduped={self._stats['deduped']}, llm_calls={self._stats['llm_calls']}"
        )
        self._log_step(
            io,
            f"changed {self._stats['changed']} relations, swapped {self._stats['swapped']} "
            f"({self._stats['deduped']} deduped, {self._stats['llm_calls']} llm calls)",
            time.time() - t_start,
        )
        return io

    def _set_relation(self, b: Any, norm: str) -> None:
        if isinstance(b, dict):
            b["relation"] = norm
        else:
            b.relation = norm

    def _swap_ends(self, b: Any) -> None:
        """被动语态的关系：把 head/tail 换回"施动者 -> 受体"的方向。

        实体节点不动，但 endpoint id 必须一起交换，否则同名多义时会把引用接错节点。
        """
        if isinstance(b, dict):
            hd, tl = b.get("head", ""), b.get("tail", "")
            ht, tt = b.get("head_type", ""), b.get("tail_type", "")
            b["head"], b["tail"] = tl, hd
            b["head_type"], b["tail_type"] = tt, ht
            props = b.get("properties") or {}
            if "head_id" in props or "tail_id" in props:
                h_id, t_id = props.get("head_id"), props.get("tail_id")
                props["head_id"], props["tail_id"] = t_id, h_id
                b["properties"] = props
        else:
            b.head, b.tail = b.tail, b.head
            b.head_type, b.tail_type = b.tail_type, b.head_type
            props = b.properties or {}
            if "head_id" in props or "tail_id" in props:
                h_id, t_id = props.get("head_id"), props.get("tail_id")
                props["head_id"], props["tail_id"] = t_id, h_id
                b.properties = props
