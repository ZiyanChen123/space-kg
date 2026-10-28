# pyright: reportAttributeAccessIssue=false
import time
import logging
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput, BinaryRelation, Hyperedge
from ..llm_factory import LLMFactory
from ..config import PipelineConfig
from .verdict_cache import get_verdict_cache, content_key

logger = logging.getLogger(__name__)

#: 判定提示词版本号。提示词一改，缓存键就跟着变，否则会回放到旧口径的判定结果。
PROMPT_REVISION = "v1"


def _binary_verdict_key(items: List[BinaryRelation]) -> str:
    """冲突组的缓存键：头/关系/尾 + 置信度 + 证据句，顺序敏感（下标即坐标系）。"""
    parts = [
        f"{r.head} --[{r.relation}]--> {r.tail} (conf={r.confidence:.2f}) "
        f"Evidence: {(r.evidence_sentence or '')[:200]}"
        for r in items
    ]
    return content_key(f"conflict-binary@{PROMPT_REVISION}", parts)


def _hyperedge_verdict_key(items: List[Hyperedge]) -> str:
    """超边冲突组的缓存键：实体集 + 描述 + 置信度 + 证据句。"""
    parts = [
        f"Entities: {', '.join(h.entities or [])} Description: {(h.description or '')[:200]} "
        f"(conf={h.confidence:.2f}) Evidence: {(h.evidence_sentence or '')[:200]}"
        for h in items
    ]
    return content_key(f"conflict-hyperedge@{PROMPT_REVISION}", parts)


def _cached_retain(cache, key: str, n_items: int) -> Optional[List[int]]:
    """命中缓存则回放合法化后的 retain 下标；未命中/缓存无效返回 ``None``。

    空列表一律视为未命中：调用方把"模型没给出保留索引"解释为"全部保留"，
    所以空判定不进缓存，也不从缓存回放。
    """
    verdict = cache.get(key)
    if not verdict:
        return None
    retain = [
        i for i in (verdict.get("retain_indices") or []) if isinstance(i, int) and 0 <= i < n_items
    ]
    return retain or None


class RetainDecision(BaseModel):
    retain_indices: List[int] = Field(
        description="1-based indices of the relations or hyperedges to keep"
    )
    reasoning: str = Field(default="", description="Why these were kept")


class ConflictResolutionAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="ConflictResolutionAgent")
        cr_cfg = PipelineConfig().conflict_resolution

        self.use_llm = config.get("use_llm", cr_cfg.get("use_llm", True))
        self.hyperedge_threshold = config.get("hyperedge_threshold", 0.8)

        self._conflict_log: List[Dict] = []

        self._stats = {
            "binary_candidates": 0,
            "binary_discarded": 0,
            "hyperedge_candidates": 0,
            "hyperedge_discarded": 0,
        }

        self.system_prompt = (
            "You are a Conflict Resolution Agent for a biomedical knowledge graph.\n"
            "Your task is to examine a set of relationships (or hyperedge descriptions) that share the same head and tail (or same entity set).\n"
            "Some of them may be CONTRADICTORY (cannot both be true in the same context), while others may be COMPLEMENTARY (different contexts, can coexist) or DUPLICATE (same meaning).\n"
            "You must decide which ones to KEEP and which to DISCARD.\n\n"
            "RULES:\n"
            "1. If all are complementary or duplicate, keep ALL of them (duplicates will be handled later by a deduplication agent).\n"
            "2. If one (or a few) contradict the majority, discard ONLY the contradictory ones, keep the rest.\n"
            "3. A contradiction example: 'Gene A inhibits Disease B' vs 'Gene A activates Disease B' (same gene, same disease).\n"
            "4. A complementary example: 'Wild-type p53 inhibits cancer' vs 'Mutant p53 activates cancer' (different conditions).\n"
            "5. Do not discard relationships just because they are less confident – only discard if they are truly contradictory.\n\n"
            "Output a JSON object with:\n"
            "  - retain_indices: a list of 1-based indices of the items you want to KEEP.\n"
            "  - reasoning: a brief explanation of your decision.\n"
            "If all should be kept, list all indices."
        )

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()

        binary_before = io.aligned_binary or io.binary_relations
        hyper_before = io.aligned_hyperedges or io.hyperedges
        logger.info(
            f"[{self.name}] Entering process: binary={len(binary_before)}, hyper={len(hyper_before)}"
        )

        self._stats = {
            "binary_candidates": 0,
            "binary_discarded": 0,
            "hyperedge_candidates": 0,
            "hyperedge_discarded": 0,
        }

        binary = io.aligned_binary or io.binary_relations
        hyperedges = io.aligned_hyperedges or io.hyperedges

        if binary:
            resolved_binary = await self._resolve_binary_conflicts(binary)
            self._stats["binary_candidates"] = len(binary)
        else:
            resolved_binary = []
            self._stats["binary_candidates"] = 0
            self._stats["binary_discarded"] = 0

        if hyperedges:
            resolved_hyperedges = await self._resolve_hyperedge_conflicts(hyperedges)
            self._stats["hyperedge_candidates"] = len(hyperedges)
        else:
            resolved_hyperedges = []
            self._stats["hyperedge_candidates"] = 0
            self._stats["hyperedge_discarded"] = 0

        io.aligned_binary = resolved_binary
        io.aligned_hyperedges = resolved_hyperedges

        io.metadata["conflict_stats"] = self._stats
        io.metadata["binary_conflict_interception_rate"] = self._stats["binary_discarded"] / max(
            1, self._stats["binary_candidates"]
        )
        io.metadata["hyperedge_conflict_interception_rate"] = self._stats[
            "hyperedge_discarded"
        ] / max(1, self._stats["hyperedge_candidates"])

        logger.info(f"[{self.name}] After process: conflict_stats={self._stats}")

        elapsed = time.time() - t_start
        self._log_step(
            io,
            f"Binary: {len(resolved_binary)} kept, {self._stats['binary_discarded']} discarded. "
            f"Hyperedge: {len(resolved_hyperedges)} kept, {self._stats['hyperedge_discarded']} discarded.",
            elapsed,
        )
        return io

    async def _resolve_binary_conflicts(
        self, relations: List[BinaryRelation]
    ) -> List[BinaryRelation]:
        if not relations:
            return relations

        groups: Dict[Tuple[str, str], List[BinaryRelation]] = defaultdict(list)
        for rel in relations:
            key = (rel.head.lower().strip(), rel.tail.lower().strip())
            groups[key].append(rel)

        self._stats["binary_candidates"] = len(relations)

        resolved = []
        discarded_count = 0

        for (head_lower, tail_lower), items in groups.items():
            if len(items) == 1:
                resolved.append(items[0])
                continue

            retain_indices = await self._judge_binary_group(items)
            if retain_indices is None:
                retain_indices = list(range(len(items)))
                logger.warning(
                    f"[{self.name}] LLM judgment failed for group ({head_lower}, {tail_lower}); keeping all"
                )

            keep_set = set(retain_indices)
            kept = [items[i] for i in range(len(items)) if i in keep_set]
            discarded = [items[i] for i in range(len(items)) if i not in keep_set]
            discarded_count += len(discarded)

            if discarded:
                self._conflict_log.append(
                    {
                        "type": "binary_contradiction",
                        "head": items[0].head,
                        "tail": items[0].tail,
                        "kept": [r.relation for r in kept],
                        "discarded": [r.relation for r in discarded],
                        "reasoning": "LLM decision",
                    }
                )

            resolved.extend(kept)

        self._stats["binary_discarded"] = discarded_count
        return resolved

    async def _judge_binary_group(self, items: List[BinaryRelation]) -> Optional[List[int]]:
        if len(items) <= 1:
            return list(range(len(items)))

        if not self.use_llm:
            sorted_items = sorted(enumerate(items), key=lambda x: x[1].confidence, reverse=True)
            if sorted_items[0][1].confidence - sorted_items[-1][1].confidence > 0.3:
                return [sorted_items[0][0]]
            else:
                return list(range(len(items)))

        # LLM 判定按组内容缓存：重建全局图时同一批冲突组不再重复问模型。
        cache = get_verdict_cache()
        cache_key = _binary_verdict_key(items)
        cached = _cached_retain(cache, cache_key, len(items))
        if cached is not None:
            logger.debug(f"[{self.name}] 冲突判定命中缓存: {items[0].head} -- {items[0].tail}")
            return cached

        lines = []
        for i, rel in enumerate(items):
            lines.append(
                f"{i + 1}. {rel.head} --[{rel.relation}]--> {rel.tail}  (conf={rel.confidence:.2f})"
                f"\n   Evidence: {rel.evidence_sentence[:200] if rel.evidence_sentence else 'N/A'}"
            )
        items_text = "\n".join(lines)

        prompt = f"""You are given a set of relationships that share the same head and tail entities.

HEAD: {items[0].head}
TAIL: {items[0].tail}

Relationships:
{items_text}

Please decide which of these relationships should be KEPT.
- Keep all that are complementary or duplicate (different contexts, or same meaning).
- If two or more items directly contradict each other and cannot coexist (e.g. one activates
  while another inhibits the same head-tail pair), keep the most reliable one — the one with
  the highest confidence — and discard the rest.
- Only keep contradictory items together when their evidence explicitly states different
  conditions (different dose, cell type, tissue, or time point).
- If you are unsure WHETHER two items contradict, keep them. Uncertainty about which of two
  contradicting items to trust is NOT a reason to keep both.

Output a JSON object with:
- "retain_indices": a list of 1-based indices you want to keep.
- "reasoning": a brief explanation.

Example output: {{"retain_indices": [1], "reasoning": "Item 2 contradicts item 1 because it says 'inhibits' while item 1 says 'activates'; item 1 has higher confidence, so item 2 is discarded."}}"""

        try:
            cache.note_llm_call(f"conflict-binary@{PROMPT_REVISION}")
            llm = self._build_llm(temperature=0.0)
            structured_llm = llm.with_structured_output(RetainDecision)
            response = await self._call_llm(
                structured_llm,
                [SystemMessage(content=self.system_prompt), HumanMessage(content=prompt)],
            )
            retain = [idx - 1 for idx in response.retain_indices if 1 <= idx <= len(items)]
            retain = sorted(set(retain))
            if not retain:
                # 空结果不等于"全部保留"：说明没拿到有效决策，必须留痕
                logger.warning(
                    f"[{self.name}] 判定未给出任何保留索引，暂按全部保留: "
                    f"{items[0].head} --[{items[0].relation}]--> {items[0].tail}, "
                    f"reasoning={getattr(response, 'reasoning', '')!r}"
                )
                return list(range(len(items)))
            cache.set(
                cache_key,
                {
                    "retain_indices": retain,
                    "reasoning": getattr(response, "reasoning", "") or "",
                    "group": [f"{r.head} --[{r.relation}]--> {r.tail}" for r in items],
                },
            )
            return retain
        except Exception as e:
            logger.warning(f"[{self.name}] LLM judgment failed: {e}")
            return None

    async def _resolve_hyperedge_conflicts(self, hyperedges: List[Hyperedge]) -> List[Hyperedge]:
        if not hyperedges:
            return hyperedges

        exact_groups: Dict[Tuple[str, ...], List[Hyperedge]] = defaultdict(list)
        for h in hyperedges:
            key = tuple(sorted([e.lower().strip() for e in h.entities if e]))
            if key:
                exact_groups[key].append(h)

        self._stats["hyperedge_candidates"] = len(hyperedges)

        processed_indices = set()
        resolved = []
        discarded_count = 0

        for key, items in exact_groups.items():
            if len(items) == 1:
                resolved.append(items[0])
                for h in items:
                    processed_indices.add(id(h))
                continue

            for h in items:
                processed_indices.add(id(h))

            retain_indices = await self._judge_hyperedge_group(items)
            if retain_indices is None:
                retain_indices = list(range(len(items)))
                logger.warning(
                    f"[{self.name}] LLM judgment failed for exact hyperedge group {key}; keeping all"
                )

            keep_set = set(retain_indices)
            kept = [items[i] for i in range(len(items)) if i in keep_set]
            discarded = [items[i] for i in range(len(items)) if i not in keep_set]
            discarded_count += len(discarded)

            if discarded:
                self._conflict_log.append(
                    {
                        "type": "hyperedge_contradiction_exact",
                        "entities": list(key),
                        "kept": [h.description[:100] for h in kept],
                        "discarded": [h.description[:100] for h in discarded],
                        "reasoning": "LLM decision",
                    }
                )

            resolved.extend(kept)

        unprocessed = [h for h in hyperedges if id(h) not in processed_indices]
        if len(unprocessed) >= 2:
            fuzzy_groups = self._fuzzy_cluster_hyperedges(unprocessed)

            for group_idx, items in enumerate(fuzzy_groups):
                for h in items:
                    processed_indices.add(id(h))

                if len(items) < 2:
                    resolved.extend(items)
                    continue

                retain_indices = await self._judge_hyperedge_group(items)
                if retain_indices is None:
                    retain_indices = list(range(len(items)))
                    logger.warning(
                        f"[{self.name}] LLM judgment failed for fuzzy hyperedge group {group_idx}; keeping all"
                    )

                keep_set = set(retain_indices)
                kept = [items[i] for i in range(len(items)) if i in keep_set]
                discarded = [items[i] for i in range(len(items)) if i not in keep_set]
                discarded_count += len(discarded)

                if discarded:
                    self._conflict_log.append(
                        {
                            "type": "hyperedge_contradiction_fuzzy",
                            "entities": [e for h in items for e in h.entities[:3]],
                            "kept": [h.description[:100] for h in kept],
                            "discarded": [h.description[:100] for h in discarded],
                            "reasoning": "LLM decision",
                        }
                    )

                resolved.extend(kept)

        for h in hyperedges:
            if id(h) not in processed_indices:
                resolved.append(h)

        self._stats["hyperedge_discarded"] = discarded_count
        return resolved

    def _fuzzy_cluster_hyperedges(self, hyperedges: List[Hyperedge]) -> List[List[Hyperedge]]:
        if len(hyperedges) < 2:
            return [[h] for h in hyperedges]

        n = len(hyperedges)
        entity_sets = []
        for h in hyperedges:
            es = set([e.lower().strip() for e in h.entities if e and e.strip()])
            entity_sets.append(es)

        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                set1 = entity_sets[i]
                set2 = entity_sets[j]
                if not set1 or not set2:
                    continue
                inter = len(set1 & set2)
                union_size = len(set1 | set2)
                if union_size == 0:
                    continue
                jaccard = inter / union_size
                if jaccard >= self.hyperedge_threshold:
                    pairs.append((i, j, jaccard))

        if not pairs:
            return [[h] for h in hyperedges]

        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for i, j, _ in pairs:
            union(i, j)

        groups = defaultdict(list)
        for idx in range(n):
            root = find(idx)
            groups[root].append(idx)

        # Index the pair similarities once: the previous nested scan was
        # O(g^2 * |pairs|) per group.
        pair_sim = {(min(i, j), max(i, j)): sim for i, j, sim in pairs}

        result = []
        for indices in groups.values():
            if len(indices) >= 2:
                sims = [
                    pair_sim[(min(a, b), max(a, b))]
                    for pos, a in enumerate(indices)
                    for b in indices[pos + 1 :]
                    if (min(a, b), max(a, b)) in pair_sim
                ]
                avg_sim = sum(sims) / len(sims) if sims else 0.0
                sorted_indices = sorted(indices, key=lambda x: x)
                result.append((sorted_indices, avg_sim))
            else:
                result.append((indices, 0.0))

        result.sort(key=lambda x: x[1], reverse=True)

        output = []
        for indices, _ in result:
            group = [hyperedges[idx] for idx in indices]
            output.append(group)

        return output

    async def _judge_hyperedge_group(self, items: List[Hyperedge]) -> Optional[List[int]]:
        if len(items) <= 1:
            return list(range(len(items)))

        if not self.use_llm:
            sorted_items = sorted(enumerate(items), key=lambda x: x[1].confidence, reverse=True)
            if sorted_items[0][1].confidence - sorted_items[-1][1].confidence > 0.25:
                return [sorted_items[0][0]]
            else:
                return list(range(len(items)))

        # 与二关系判定同一套缓存：键覆盖整组内容，回放的就是调用方坐标系下的下标。
        cache = get_verdict_cache()
        cache_key = _hyperedge_verdict_key(items)
        cached = _cached_retain(cache, cache_key, len(items))
        if cached is not None:
            logger.debug(f"[{self.name}] 超边冲突判定命中缓存: {len(items)} 条")
            return cached

        MAX_GROUP_SIZE = 15
        if len(items) > MAX_GROUP_SIZE:
            # Judge the most confident subset, but keep the returned indices in the
            # coordinate system of the caller's list; everything outside the window
            # is retained below.
            window = sorted(range(len(items)), key=lambda i: items[i].confidence, reverse=True)[
                :MAX_GROUP_SIZE
            ]
        else:
            window = list(range(len(items)))
        judged = [items[i] for i in window]

        lines = []
        for pos, h in enumerate(judged):
            entities_str = ", ".join(h.entities[:5]) + ("..." if len(h.entities) > 5 else "")
            lines.append(
                f"{pos + 1}. Entities: {entities_str}\n   Description: {h.description[:200]}\n   Evidence: {h.evidence_sentence[:200] if h.evidence_sentence else 'N/A'}"
            )
        items_text = "\n".join(lines)

        prompt = f"""You are given a set of hyperedge descriptions that share the same entity set (or highly similar entity sets).

Entity set: {", ".join(items[window[0]].entities[:10])}

Descriptions:
{items_text}

Please decide which descriptions should be KEPT.
- Keep all that are complementary (different aspects) or duplicate (same meaning).
- Discard only those that directly contradict the others and cannot coexist.
- If uncertain, prefer to keep.

Output JSON with "retain_indices" (1-based) and "reasoning"."""

        try:
            cache.note_llm_call(f"conflict-hyperedge@{PROMPT_REVISION}")
            llm = self._build_llm(temperature=0.0)
            structured_llm = llm.with_structured_output(RetainDecision)
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(
                        content=self.system_prompt.replace(
                            "relationships", "hyperedge descriptions"
                        )
                    ),
                    HumanMessage(content=prompt),
                ],
            )
            kept_positions = {idx - 1 for idx in response.retain_indices if 1 <= idx <= len(judged)}
            if not kept_positions:
                logger.warning(f"[{self.name}] 超边判定未给出任何保留索引，暂按全部保留")
                return list(range(len(items)))
            # Hyper-edges outside the judged window were never shown to the model,
            # so they are retained rather than silently dropped.
            kept = {window[pos] for pos in kept_positions} | (set(range(len(items))) - set(window))
            kept = sorted(kept)
            cache.set(
                cache_key,
                {
                    "retain_indices": kept,
                    "reasoning": getattr(response, "reasoning", "") or "",
                    "group": [", ".join(h.entities or []) for h in items],
                },
            )
            return kept
        except Exception as e:
            logger.warning(f"[{self.name}] LLM judgment failed: {e}")
            return None

    @staticmethod
    async def resolve_globally(
        relations: List[BinaryRelation], llm_factory: LLMFactory, use_llm: bool = True
    ) -> List[BinaryRelation]:
        if not relations or len(relations) < 2:
            return relations

        groups = defaultdict(list)
        for rel in relations:
            key = (rel.head.lower().strip(), rel.tail.lower().strip())
            groups[key].append(rel)

        resolved = []
        temp_agent = ConflictResolutionAgent(llm_factory, {"use_llm": use_llm})

        for items in groups.values():
            if len(items) == 1:
                resolved.append(items[0])
                continue

            retain_indices = await temp_agent._judge_binary_group(items)
            if retain_indices is None:
                resolved.extend(items)
            else:
                keep_set = set(retain_indices)
                resolved.extend([items[i] for i in range(len(items)) if i in keep_set])

        return resolved

    @staticmethod
    async def resolve_hyperedges_globally(
        hyperedges: List[Hyperedge], llm_factory: LLMFactory, use_llm: bool = True
    ) -> List[Hyperedge]:
        if not hyperedges or len(hyperedges) < 2:
            return hyperedges

        temp_agent = ConflictResolutionAgent(llm_factory, {"use_llm": use_llm})
        return await temp_agent._resolve_hyperedge_conflicts(hyperedges)
