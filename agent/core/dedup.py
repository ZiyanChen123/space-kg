# pyright: reportAttributeAccessIssue=false
import asyncio
import os
import time
import logging
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from collections import defaultdict

import numpy as np
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from ..base_agent import BaseAgent
from ..data_types import (
    IntermediateOutput,
    KGEntity,
    BinaryRelation,
    Hyperedge,
    merge_into,
    get_source_entries,
    set_source_entries,
)
from ..llm_factory import LLMFactory
from ..config import get_config, normalize_entity_type, normalize_entity_name, entity_compare_key
from .resolution import ConflictResolutionAgent
from .verdict_cache import get_verdict_cache, content_key

logger = logging.getLogger(__name__)

#: 判定提示词版本号。提示词一改，缓存键就跟着变，否则会回放到旧口径的判定结果。
JUDGE_PROMPT_REVISION = "v1"


def _merge_verdict_key(kind: str, member_texts: List[str]) -> str:
    """合并判定的缓存键：就是喂给模型的那份成员文本，顺序敏感（下标是组内坐标）。"""
    return content_key(f"{kind}@{JUDGE_PROMPT_REVISION}", member_texts)


def _replay_merge_groups(groups, original_indices: List[int], n_members: int) -> List[List[int]]:
    """把模型给出的 1-based 组内下标映射回调用方列表的坐标。

    命中缓存与现场判定走的是同一条路径，保证"回放"与"重算"逐位一致。
    """
    out: List[List[int]] = []
    for group in groups or []:
        mapped = [original_indices[idx - 1] for idx in group if 1 <= idx <= n_members]
        if len(mapped) >= 2:
            out.append(mapped)
    return out


#: 实体向量 = 0.8×名字 + 0.2×类型（iText2KG 的做法）。权重之和为 1 且只对单位向量
#: 加权，所以合成向量与单文本向量同尺度 —— 现有余弦阈值不需要跟着调整。
ENTITY_NAME_WEIGHT = 0.8
ENTITY_TYPE_WEIGHT = 0.2


def combine_entity_vector(name_vector, type_vector):
    """按 0.8/0.2 加权名字与类型的单位向量，结果再 L2 归一化。

    名字向量必须存在（空名实体不参与语义相似）；没有类型信息时退化为纯名字向量。
    """
    if name_vector is None:
        return None
    if type_vector is None:
        return name_vector
    combined = ENTITY_NAME_WEIGHT * name_vector + ENTITY_TYPE_WEIGHT * type_vector
    norm = float(np.linalg.norm(combined))
    return combined / norm if norm > 0 else name_vector


class MergeDecision(BaseModel):
    merge_groups: List[List[int]] = Field(
        default_factory=list,
        description="Each group is a sublist of the 1-based member indices to merge, "
        "for example [[1,2,3], [4], [5,6]]",
    )
    reasoning: str = Field(default="", description="Why this grouping was chosen")


class EmbeddingCache:
    MAX_CACHE_SIZE = 5000
    # Writing the whole ~90 MB cache on every 50th insert blocked the event loop and
    # rewrote the file dozens of times per run; batch the flushes instead.
    FLUSH_EVERY = 500

    def __init__(self, cache_dir: Path = None):
        if cache_dir is None:
            cache_dir = Path("cache/embeddings")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, List[float]] = {}
        self._pending = 0
        self._load_cache()

    def _get_cache_file(self) -> Path:
        return self.cache_dir / "embeddings.json"

    def _load_cache(self):
        cache_file = self._get_cache_file()
        if not cache_file.exists():
            return
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                self._cache = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load embedding cache {cache_file}: {e}")
            self._cache = {}
            return
        if len(self._cache) > self.MAX_CACHE_SIZE:
            keys_to_keep = list(self._cache.keys())[-self.MAX_CACHE_SIZE :]
            self._cache = {k: self._cache[k] for k in keys_to_keep}

    def _save_cache(self):
        cache_file = self._get_cache_file()
        tmp_file = cache_file.with_suffix(".tmp")
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                # Machine-only file: compact separators, no indent.
                json.dump(self._cache, f, separators=(",", ":"))
            os.replace(tmp_file, cache_file)
        except Exception as e:
            logger.warning(f"Failed to save embedding cache: {e}")
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError:
                pass

    def get(self, key: str) -> Optional[List[float]]:
        return self._cache.get(key)

    def set(self, key: str, embedding: List[float]):
        self._cache[key] = embedding

        if len(self._cache) > self.MAX_CACHE_SIZE:
            # 删除最早的 1000 条（依赖 dict 保持插入顺序）
            to_remove = list(self._cache.keys())[:1000]
            for k in to_remove:
                del self._cache[k]
            self._pending = self.FLUSH_EVERY
            logger.debug(
                f"EmbeddingCache: evicted {len(to_remove)} entries, current size: {len(self._cache)}"
            )

        self._pending += 1
        if self._pending >= self.FLUSH_EVERY:
            self.save()

    def save(self):
        if self._pending or self._cache:
            self._pending = 0
            self._save_cache()


class DedupAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="DedupAgent")

        dd_cfg = get_config().deduplication

        def setting(key: str, default):
            value = config.get(key)
            return dd_cfg.get(key, default) if value is None else value

        self.entity_similarity_threshold = setting("entity_similarity_threshold", 0.9)
        self.hyperedge_similarity_threshold = setting("hyperedge_similarity_threshold", 0.85)
        self.binary_similarity_threshold = setting("binary_similarity_threshold", 0.85)
        self.embedding_model_name = setting("embedding_model", "BAAI/bge-m3")
        # `max_candidates` bounds only the O(n^2) character fallback; the embedding
        # path compares vectors with a blocked matrix product over the whole graph.
        self.max_candidates = setting("max_candidates", 200)
        self.max_embedding_candidates = setting("max_embedding_candidates", 20000)

        self.entity_max_group_size = setting("entity_max_group_size", 30)
        self.binary_max_group_size = setting("binary_max_group_size", 30)
        self.hyperedge_max_group_size = setting("hyperedge_max_group_size", 30)

        self.use_embedding = setting("use_embedding", True)
        self.use_global_conflict_resolution = setting("use_global_conflict_resolution", True)

        self._embedding_client = None
        self._embedding_cache = EmbeddingCache()
        self._vector_cache: Dict[str, np.ndarray] = {}
        self._vector_cache_limit = 10000

        self._dedup_stats = {
            "entity_merged": 0,
            "binary_merged": 0,
            "hyperedge_merged": 0,
        }

        self.entity_system_prompt = (
            "You are a KG deduplication expert. Determine which entities in the group "
            "refer to the same concept and should be merged.\n\n"
            "Rules:\n"
            "1. Merge only when highly confident they refer to the same concept\n"
            "2. If uncertain, keep separate\n"
            "3. Consider: name similarity, synonyms, abbreviations, type, ontology\n\n"
            'Output JSON: {"merge_groups": [[1,2,3], [4], [5,6]], "reasoning": "..."}\n'
            "Each sublist contains 1-based indices of members that should be merged."
        )

        self.hyperedge_system_prompt = (
            "You are a KG deduplication expert. Determine which hyperedges in the group "
            "refer to the same relationship/process and should be merged.\n\n"
            "Rules:\n"
            "1. Merge only when highly confident they describe the same relationship\n"
            "2. If uncertain, keep separate\n"
            "3. Consider: entity set overlap, description similarity, context\n\n"
            'Output JSON: {"merge_groups": [[1,2,3], [4], [5,6]], "reasoning": "..."}\n'
            "Each sublist contains 1-based indices of members that should be merged."
        )

        self.binary_system_prompt = (
            "You are a KG deduplication expert. Determine which binary relations in the group "
            "describe the SAME relationship (semantically identical, synonyms) and should be merged.\n\n"
            "Rules:\n"
            "1. Merge only when highly confident they express the same relationship\n"
            "2. Consider synonyms (e.g., 'inhibits' vs 'suppresses'), but do NOT merge if direction differs\n"
            "3. If uncertain, keep separate\n\n"
            'Output JSON: {"merge_groups": [[1,2,3], [4], [5,6]], "reasoning": "..."}\n'
            "Each sublist contains 1-based indices of members that should be merged."
        )

    def _get_embedding_client(self):
        if self._embedding_client is None:
            try:
                self._embedding_client = self.llm_factory.create_embedding(
                    model=self.embedding_model_name
                )
                logger.info(
                    f"[{self.name}] Embedding client initialized with model: {self.embedding_model_name}"
                )
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to initialize embedding client: {e}")
                self.use_embedding = False
        return self._embedding_client

    def assert_embeddings_ready(self) -> None:
        """硬校验 embedding 可用；不可用就报错，**不允许静默降级**。

        ``_get_embedding_client`` 失败时会把 ``use_embedding`` 置 False，去重随后退回
        字符相似度（``max_candidates`` 上限 200，且语义完全变了）。正常抽取流水线里
        这种降级只是让某次运行差一点；但"从逐篇缓存重建全局图"时它会安静地产出一份
        与主线不可比的结果，所以这里必须直接失败。
        """
        if not self.use_embedding:
            raise RuntimeError(
                "去重未启用 embedding（deduplication.use_embedding=false）；"
                "重建全局图不允许静默降级为字符相似度"
            )
        client = self._get_embedding_client()
        if client is None or not self.use_embedding:
            raise RuntimeError(
                f"无法构造 embedding 客户端（模型 {self.embedding_model_name}）："
                "请检查 EMBEDDING_BASE_URL / EMBEDDING_API_KEY 与网络"
            )
        try:
            probe = client.embed_query("embedding availability probe")
        except Exception as e:
            raise RuntimeError(
                f"embedding 服务不可用（模型 {self.embedding_model_name}）：{e}"
            ) from e
        if not probe:
            raise RuntimeError(f"embedding 服务返回空向量（模型 {self.embedding_model_name}）")
        logger.info(f"[{self.name}] embedding 可用性校验通过（模型 {self.embedding_model_name}）")

    def _build_entity_name_text(self, entity: Dict) -> str:
        """实体向量只由"名字"和"类型"两段构成，描述不进去。

        把"名字 + 类型 + 描述"拼成一条文本再 embed 时，长描述会把类型信息摊薄：
        同一实体因写法不同（T-cell / T cell）而描述各异时，余弦常掉到阈值以下，
        候选集里根本看不到它们。名字与类型分开嵌入再按权重合成可以避免这一点。
        """
        return str(entity.get("name") or "").strip()

    def _build_entity_type_text(self, entity: Dict) -> str:
        etype = normalize_entity_type(entity.get("type")) or entity.get("type")
        return str(etype or "").strip()

    def _build_hyperedge_text(self, hyperedge: Dict) -> str:
        parts = []
        nodes = hyperedge.get("entities", [])
        if nodes:
            parts.append("Nodes: " + ", ".join(nodes[:10]))
        if hyperedge.get("description"):
            parts.append(hyperedge.get("description", ""))
        if hyperedge.get("evidence_sentence"):
            parts.append("Evidence: " + hyperedge.get("evidence_sentence", "")[:100])
        return " ".join(parts)

    def _build_binary_text(self, binary: Dict) -> str:
        parts = []
        head = binary.get("head", "")
        relation = binary.get("relation", "")
        tail = binary.get("tail", "")
        if head:
            parts.append(head)
        if relation:
            parts.append(relation)
        if tail:
            parts.append(tail)
        evidence = binary.get("evidence_sentence", "")
        if evidence:
            parts.append("Evidence: " + evidence[:100])
        return " ".join(parts)

    def _get_entity_name_cache_key(self, entity: Dict) -> str:
        # 缓存键必须带上向量来源（name/type）与新文本形态：旧缓存里的向量是按
        # "名字+类型+描述"拼接文本算的，复用同一批键会读到语义不同的旧向量。
        return f"entname_{str(entity.get('name') or '').strip().lower()}"

    def _get_entity_type_cache_key(self, entity: Dict) -> str:
        return f"enttype_{self._build_entity_type_text(entity).lower()}"

    @staticmethod
    def _norm_entity_name(name: str) -> str:
        """实体名的"同一性归一"：大小写、空格、连字符、下划线都不算差异。"""
        return normalize_entity_name(name)

    def _deterministic_entity_merge_map(self, entities: List[Dict]) -> Dict[str, str]:
        """同名同类型 → 直接合并，**不过 LLM**。

        候选对靠 embedding 相似度生成，同名不同写法的两条记录描述各异、余弦常掉到
        阈值以下，从来不进候选，所以这里按 (比较键, 类型) 分桶直接合并。比较键先做
        NFKC + 大小写/空白/连字符归一，再做保守单数化：`mice`/`mouse`、
        `kinases`/`kinase` 这类只差单复数的写法在这里就合掉，不去烧 LLM 判定。
        跨类型不合并，以免污染类型（IL-6 是 CHEMICAL_OR_DRUG 而 IL6 是 GENE）。
        规范名取最长 → 连字符更多 → 字典序。
        """
        buckets: Dict[Tuple[str, str], List[str]] = {}
        types_of: Dict[str, set] = {}
        for e in entities:
            name = str(e.get("name") or "").strip()
            key = entity_compare_key(name)
            if not name or not key:
                continue
            etype = normalize_entity_type(e.get("type")) or str(e.get("type") or "")
            buckets.setdefault((key, etype), []).append(name)
            types_of.setdefault(key, set()).add(etype)

        merge_map: Dict[str, str] = {}
        for (_key, _etype), names in buckets.items():
            uniq = sorted(set(names))
            if len(uniq) < 2:
                continue
            canonical = max(uniq, key=lambda s: (len(s), s.count("-"), s))
            for n in uniq:
                if n != canonical:
                    merge_map[n] = canonical

        cross = sorted(k for k, ts in types_of.items() if len(ts) > 1)
        if cross:
            logger.info(
                f"[{self.name}] 归一化后同名但分属多种类型 {len(cross)} 个"
                f"（各类型内部仍各自合并，跨类型不合并）: {', '.join(cross[:5])}"
                + (" …" if len(cross) > 5 else "")
            )
        return merge_map

    def _get_hyperedge_cache_key(self, hyperedge: Dict) -> str:
        nodes = hyperedge.get("entities", [])
        names = sorted([n.lower().strip() for n in nodes if n])
        desc = hyperedge.get("description", "").strip()
        evidence = hyperedge.get("evidence_sentence", "").strip()[:50]
        return f"hyper_{'|'.join(names)}|{desc[:100]}|{evidence}"

    def _get_binary_cache_key(self, binary: Dict) -> str:
        head = binary.get("head", "").strip().lower()
        relation = binary.get("relation", "").strip().lower()
        tail = binary.get("tail", "").strip().lower()
        return f"bin_{head}|{relation}|{tail}"

    async def _embed_batch(
        self,
        items: List[Dict],
        build_text,
        cache_key_fn,
    ) -> List[Optional[np.ndarray]]:
        """Resolve L2-normalised embeddings for many items, batching the misses.

        Cache misses are collected and sent as a single ``embed_documents`` call.
        """
        if not items or not self.use_embedding:
            return [None] * len(items)
        client = self._get_embedding_client()
        if client is None:
            return [None] * len(items)

        keys = [cache_key_fn(item) for item in items]
        vectors: List[Optional[np.ndarray]] = [None] * len(items)
        miss_positions: List[int] = []
        miss_keys: List[str] = []
        miss_texts: List[str] = []
        queued_keys: set = set()

        for pos, (item, key) in enumerate(zip(items, keys)):
            cached = self._vector_cache.get(key)
            if cached is not None:
                vectors[pos] = cached
                continue
            stored = self._embedding_cache.get(key)
            if stored:
                vector = np.asarray(stored, dtype=np.float32)
                self._vector_cache[key] = vector
                vectors[pos] = vector
                continue
            if key in queued_keys:
                # 同一个缓存键（实体向量里"同一个类型字符串"会被成百上千条共用）
                # 只送一次嵌入；其余位置在下面从向量缓存统一回填。
                continue
            text = build_text(item)
            if not text:
                continue
            queued_keys.add(key)
            miss_positions.append(pos)
            miss_keys.append(key)
            miss_texts.append(text)

        if not miss_texts:
            return vectors

        loop = asyncio.get_running_loop()
        try:
            raw = await loop.run_in_executor(None, client.embed_documents, miss_texts)
        except Exception as e:
            # A single oversized/odd document must not disable semantic matching for
            # the whole run, so retry the batch item by item before giving up.
            logger.warning(
                f"[{self.name}] Batch embedding of {len(miss_texts)} items failed ({e}); "
                f"retrying individually"
            )
            raw = []
            for text in miss_texts:
                try:
                    raw.append(await loop.run_in_executor(None, client.embed_query, text))
                except Exception as item_error:
                    logger.debug(f"[{self.name}] Embedding failed for one item: {item_error}")
                    raw.append(None)

        stored_count = 0
        for pos, key, embedding in zip(miss_positions, miss_keys, raw):
            if embedding is None:
                continue
            vector = np.asarray(embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vector = vector / norm
            vectors[pos] = vector
            stored_count += 1
            if len(self._vector_cache) >= self._vector_cache_limit:
                for stale in list(self._vector_cache.keys())[:1000]:
                    del self._vector_cache[stale]
            self._vector_cache[key] = vector
            self._embedding_cache.set(key, vector.tolist())

        # 回填与已嵌入项共用同一个缓存键的位置（同一类型字符串的其余实体）。
        for pos, key in enumerate(keys):
            if vectors[pos] is None:
                vectors[pos] = self._vector_cache.get(key)

        missing = len(miss_texts) - stored_count
        if missing:
            logger.warning(
                f"[{self.name}] {missing}/{len(miss_texts)} items could not be embedded; "
                f"they are excluded from semantic similarity"
            )
        return vectors

    def _similar_pairs(
        self,
        indices: List[int],
        vectors: List[np.ndarray],
        threshold: float,
    ) -> List[Tuple[int, int, float]]:
        """All above-threshold pairs, computed with blocked matrix products."""
        if len(vectors) < 2:
            return []
        matrix = np.vstack(vectors)
        n = matrix.shape[0]
        pairs: List[Tuple[int, int, float]] = []
        block_size = 1024
        for start in range(0, n, block_size):
            end = min(n, start + block_size)
            similarity = matrix[start:end] @ matrix.T
            for local in range(end - start):
                row_index = start + local
                row = similarity[local, row_index + 1 :]
                if row.size == 0:
                    continue
                for offset in np.nonzero(row >= threshold)[0]:
                    column = row_index + 1 + int(offset)
                    pairs.append((indices[row_index], indices[column], float(row[offset])))
        pairs.sort(key=lambda item: item[2], reverse=True)
        return pairs

    def _jaccard_similarity(self, s1: str, s2: str) -> float:
        if s1 == s2:
            return 1.0
        t1 = set(s1[i : i + 3] for i in range(len(s1) - 2))
        t2 = set(s2[i : i + 3] for i in range(len(s2) - 2))
        if not t1 or not t2:
            return 0.0
        return len(t1 & t2) / len(t1 | t2)

    def _cluster_pairs(
        self, pairs: List[Tuple[int, int, float]], n_entities: int
    ) -> List[List[int]]:
        if not pairs:
            return []
        parent = list(range(n_entities))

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
        for idx in range(n_entities):
            root = find(idx)
            groups[root].append(idx)
        result = [g for g in groups.values() if len(g) >= 2]
        result.sort(key=len, reverse=True)
        return result

    async def _judge_with_recursive_split(
        self,
        all_indices: List[int],
        items: List[Dict],
        judge_func,
        max_group_size: int,
    ) -> List[List[int]]:
        members = [items[idx] for idx in all_indices]

        if len(all_indices) <= max_group_size:
            return await judge_func(all_indices, members)

        logger.info(
            f"[{self.name}] Splitting large group of {len(all_indices)} into chunks of {max_group_size}"
        )
        result_groups = []

        for i in range(0, len(all_indices), max_group_size):
            chunk_indices = all_indices[i : i + max_group_size]
            if len(chunk_indices) < 2:
                continue

            chunk_members = [items[idx] for idx in chunk_indices]
            chunk_result = await judge_func(chunk_indices, chunk_members)

            for group in chunk_result:
                if len(group) >= 2:
                    result_groups.append(group)

        if len(result_groups) > 1:
            flat_indices = []
            for g in result_groups:
                flat_indices.extend(g)
            # 必须真的变小才继续递归：分块后如果每组又各自合并成一个 max_group_size
            # 的组，flat_indices 会和进来时一模一样，递归就成了自己调自己（RecursionError，
            # 中间白烧上千次 LLM 调用）。没缩小说明分组已经稳定，按当前结果返回。
            if len(set(flat_indices)) < len(set(all_indices)):
                return await self._judge_with_recursive_split(
                    flat_indices, items, judge_func, max_group_size
                )
            logger.info(
                f"[{self.name}] 递归分组未再缩小（{len(set(flat_indices))} 个成员），"
                f"按当前分组返回，不再拆分"
            )

        return result_groups

    async def _deduplicate_entities(self, io: IntermediateOutput) -> Dict[str, str]:
        entities = io.normalized_entities or io.entities
        if not entities or len(entities) < 2:
            return {}

        entity_dicts = [e.to_dict() if isinstance(e, KGEntity) else e for e in entities]
        entity_dicts = [e for e in entity_dicts if isinstance(e, dict)]

        if len(entity_dicts) < 2:
            return {}

        # ① 确定性合并（同名同类型）先做，后面的候选生成与 LLM 判定在合并后的表上跑
        det_map = self._deterministic_entity_merge_map(entity_dicts)
        if det_map:
            logger.info(
                f"[{self.name}] Merging {len(det_map)} entities (same name + same type, no LLM)"
            )
            io.entities = self._apply_entity_map(io.entities, det_map)
            if io.normalized_entities:
                io.normalized_entities = self._apply_entity_map(io.normalized_entities, det_map)
            self._dedup_stats["entity_merged_deterministic"] = len(det_map)
            entities = io.normalized_entities or io.entities
            entity_dicts = [e.to_dict() if isinstance(e, KGEntity) else e for e in entities]
            entity_dicts = [e for e in entity_dicts if isinstance(e, dict)]

        llm_map: Dict[str, str] = {}
        if len(entity_dicts) >= 2:
            llm_map = await self._deduplicate_entities_by_similarity(io, entity_dicts)

        # 返回**合并后**的完整映射：调用方要用它去重写二元关系与超边成员，
        # 少了确定性合并那部分，就会留下指向旧名字的悬挂引用。
        return {**det_map, **llm_map}

    async def _deduplicate_entities_by_similarity(
        self, io: IntermediateOutput, entity_dicts: List[Dict]
    ) -> Dict[str, str]:
        """② 相似度候选 + LLM 判定。"""
        entity_pairs = await self._find_similar_entities(entity_dicts)
        if not entity_pairs:
            return {}

        entity_groups = self._cluster_pairs(entity_pairs, len(entity_dicts))
        if not entity_groups:
            return {}

        all_merge_groups = []

        for group in entity_groups:
            if len(group) <= 1:
                continue
            groups = await self._judge_with_recursive_split(
                group,
                entity_dicts,
                lambda idxs, mems: self._judge_entity_group(mems, idxs, 0),
                self.entity_max_group_size,
            )
            all_merge_groups.extend(groups)

        merge_map = self._build_merge_map(all_merge_groups, entity_dicts)

        if merge_map:
            logger.info(f"[{self.name}] Merging {len(merge_map)} entities")
            io.entities = self._apply_entity_map(io.entities, merge_map)
            if io.normalized_entities:
                io.normalized_entities = self._apply_entity_map(io.normalized_entities, merge_map)
            self._dedup_stats["entity_merged"] = len(merge_map)

        return merge_map

    async def _find_similar_entities(self, entities: List[Dict]) -> List[Tuple[int, int, float]]:
        if len(entities) < 2:
            return []
        if self.use_embedding:
            if len(entities) > self.max_embedding_candidates:
                logger.warning(
                    f"[{self.name}] Entity dedup capped at {self.max_embedding_candidates} "
                    f"of {len(entities)} entities (deduplication.max_embedding_candidates)"
                )
                entities = entities[: self.max_embedding_candidates]
            return await self._find_similar_entities_embedding(entities)
        return self._find_similar_entities_character(entities[: self.max_candidates])

    async def _find_similar_entities_embedding(
        self, entities: List[Dict]
    ) -> List[Tuple[int, int, float]]:
        vectors = await self._embed_entity_vectors(entities)
        available = [(i, v) for i, v in enumerate(vectors) if v is not None]
        if len(available) < 2:
            return self._find_similar_entities_character(entities[: self.max_candidates])
        return self._similar_pairs(
            [i for i, _ in available],
            [v for _, v in available],
            self.entity_similarity_threshold,
        )

    async def _embed_entity_vectors(self, entities: List[Dict]) -> List[Optional[np.ndarray]]:
        """实体向量 = 0.8×名字 + 0.2×类型，各自先归一，合成后再归一。

        类型向量按类型字符串缓存，同一类型全图只嵌入一次（成本可忽略）；没有名字的
        实体拿不到向量（与单文本实现一致，不参与语义相似），没有类型则退化为纯名字。
        """
        name_vectors = await self._embed_batch(
            entities, self._build_entity_name_text, self._get_entity_name_cache_key
        )
        type_vectors = await self._embed_batch(
            entities, self._build_entity_type_text, self._get_entity_type_cache_key
        )
        return [
            combine_entity_vector(name_vector, type_vectors[pos])
            for pos, name_vector in enumerate(name_vectors)
        ]

    def _find_similar_entities_character(
        self, entities: List[Dict]
    ) -> List[Tuple[int, int, float]]:
        n = min(len(entities), 500)
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                e1, e2 = entities[i], entities[j]
                n1, n2 = e1.get("name", "").lower(), e2.get("name", "").lower()
                if not n1 or not n2:
                    continue
                t1, t2 = (
                    normalize_entity_type(e1.get("type")),
                    normalize_entity_type(e2.get("type")),
                )
                if t1 and t2 and t1 != t2:
                    continue
                sim = self._jaccard_similarity(n1, n2)
                if sim >= self.entity_similarity_threshold:
                    pairs.append((i, j, sim))
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs

    async def _judge_entity_group(
        self, members: List[Dict], original_indices: List[int], group_id: int
    ) -> List[List[int]]:
        if len(members) < 2:
            return []

        member_texts = [self._format_entity_member_text(i, m) for i, m in enumerate(members)]
        cache = get_verdict_cache()
        cache_key = _merge_verdict_key("dedup-entity", member_texts)
        cached = cache.get(cache_key)
        if cached is not None:
            return _replay_merge_groups(cached.get("merge_groups"), original_indices, len(members))
        prompt = f"""
Determine which of the following {len(members)} entities refer to the same concept and should be merged.

{chr(10).join(member_texts)}

Rules:
1. Merge only when highly confident they refer to the same concept
2. Keep separate if uncertain
3. Consider abbreviations, synonyms, spelling variants

Output JSON:
{{"merge_groups": [[1,2,3], [4], [5,6]], "reasoning": "..."}}
Each sublist contains 1-based indices (1-{len(members)}) of members that should be merged.
"""
        try:
            cache.note_llm_call("dedup-entity")
            llm = self._build_llm(temperature=0.0).with_structured_output(MergeDecision)
            response = await self._call_llm(
                llm,
                [SystemMessage(content=self.entity_system_prompt), HumanMessage(content=prompt)],
            )
            groups = list(response.merge_groups)
            cache.set(
                cache_key,
                {
                    "merge_groups": groups,
                    "reasoning": getattr(response, "reasoning", "") or "",
                    "group": [m.get("name", "") for m in members],
                },
            )
            return _replay_merge_groups(groups, original_indices, len(members))
        except Exception as e:
            logger.warning(
                f"[{self.name}] LLM judgment failed for entity group: {e}. Skipping merge for this group."
            )
            return []

    def _format_entity_member_text(self, idx: int, entity: Dict) -> str:
        name = entity.get("name", "Unknown")
        etype = normalize_entity_type(entity.get("type")) or "Unknown"
        desc = entity.get("description", "")[:150]
        evidence = entity.get("evidence_sentence", "")[:150]
        lines = [f"{idx + 1}. {name} ({etype})"]
        if desc:
            lines.append(f"   Description: {desc}")
        if evidence:
            lines.append(f"   Evidence: {evidence}")
        return "\n".join(lines)

    async def _deduplicate_hyperedges(self, io: IntermediateOutput) -> Dict[str, str]:
        hyperedges = io.final_hyperedges or io.aligned_hyperedges or io.hyperedges
        if not hyperedges or len(hyperedges) < 2:
            return {}

        hyper_dicts = []
        original_objects = {}

        for h in hyperedges:
            if isinstance(h, Hyperedge):
                original_objects[h.id] = h
                hyper_dicts.append(h.to_dict())
            elif isinstance(h, dict):
                hyper_dicts.append(h)
            else:
                continue

        if len(hyper_dicts) < 2:
            return {}

        hyper_pairs = await self._find_similar_hyperedges(hyper_dicts)
        if not hyper_pairs:
            return {}

        hyper_groups = self._cluster_pairs(hyper_pairs, len(hyper_dicts))
        if not hyper_groups:
            return {}

        all_merge_groups = []

        for group in hyper_groups:
            if len(group) <= 1:
                continue
            groups = await self._judge_with_recursive_split(
                group,
                hyper_dicts,
                lambda idxs, mems: self._judge_hyperedge_group(mems, idxs, 0),
                self.hyperedge_max_group_size,
            )
            all_merge_groups.extend(groups)

        merge_map = self._build_merge_map(all_merge_groups, hyper_dicts, id_field="id")

        if merge_map:
            logger.info(f"[{self.name}] Merging {len(merge_map)} hyperedges")
            io.final_hyperedges = self._collapse_hyperedge_duplicates(
                io.final_hyperedges, merge_map
            )
            io.aligned_hyperedges = self._collapse_hyperedge_duplicates(
                io.aligned_hyperedges, merge_map
            )
            io.hyperedges = self._collapse_hyperedge_duplicates(io.hyperedges, merge_map)
            self._dedup_stats["hyperedge_merged"] = len(merge_map)

        return merge_map

    async def _find_similar_hyperedges(
        self, hyperedges: List[Dict]
    ) -> List[Tuple[int, int, float]]:
        if len(hyperedges) < 2:
            return []
        if self.use_embedding:
            if len(hyperedges) > self.max_embedding_candidates:
                logger.warning(
                    f"[{self.name}] Hyperedge dedup capped at {self.max_embedding_candidates} "
                    f"of {len(hyperedges)} hyperedges"
                )
                hyperedges = hyperedges[: self.max_embedding_candidates]
            return await self._find_similar_hyperedges_embedding(hyperedges)
        return self._find_similar_hyperedges_character(hyperedges[: self.max_candidates])

    async def _find_similar_hyperedges_embedding(
        self, hyperedges: List[Dict]
    ) -> List[Tuple[int, int, float]]:
        vectors = await self._embed_batch(
            hyperedges, self._build_hyperedge_text, self._get_hyperedge_cache_key
        )
        available = [(i, v) for i, v in enumerate(vectors) if v is not None]
        if len(available) < 2:
            return self._find_similar_hyperedges_character(hyperedges[: self.max_candidates])
        return self._similar_pairs(
            [i for i, _ in available],
            [v for _, v in available],
            self.hyperedge_similarity_threshold,
        )

    def _find_similar_hyperedges_character(
        self, hyperedges: List[Dict]
    ) -> List[Tuple[int, int, float]]:
        n = min(len(hyperedges), 500)
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                h1, h2 = hyperedges[i], hyperedges[j]
                nodes1, nodes2 = set(h1.get("entities", [])), set(h2.get("entities", []))
                if not nodes1 or not nodes2:
                    continue
                jaccard = len(nodes1 & nodes2) / len(nodes1 | nodes2)
                desc_sim = self._jaccard_similarity(
                    h1.get("description", "").lower(), h2.get("description", "").lower()
                )
                sim = 0.6 * jaccard + 0.4 * desc_sim
                if sim >= self.hyperedge_similarity_threshold:
                    pairs.append((i, j, sim))
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs

    async def _judge_hyperedge_group(
        self, members: List[Dict], original_indices: List[int], group_id: int
    ) -> List[List[int]]:
        if len(members) < 2:
            return []

        member_texts = [self._format_hyperedge_member_text(i, m) for i, m in enumerate(members)]
        cache = get_verdict_cache()
        cache_key = _merge_verdict_key("dedup-hyperedge", member_texts)
        cached = cache.get(cache_key)
        if cached is not None:
            return _replay_merge_groups(cached.get("merge_groups"), original_indices, len(members))
        prompt = f"""
Determine which of the following {len(members)} hyperedges describe the same relationship/process and should be merged.

{chr(10).join(member_texts)}

Rules:
1. Merge only when highly confident they describe the same relationship
2. Keep separate if uncertain
3. Consider: entity set overlap, description similarity, context

Output JSON:
{{"merge_groups": [[1,2,3], [4], [5,6]], "reasoning": "..."}}
Each sublist contains 1-based indices (1-{len(members)}) of members that should be merged.
"""
        try:
            cache.note_llm_call("dedup-hyperedge")
            llm = self._build_llm(temperature=0.0).with_structured_output(MergeDecision)
            response = await self._call_llm(
                llm,
                [SystemMessage(content=self.hyperedge_system_prompt), HumanMessage(content=prompt)],
            )
            groups = list(response.merge_groups)
            cache.set(
                cache_key,
                {
                    "merge_groups": groups,
                    "reasoning": getattr(response, "reasoning", "") or "",
                    "group": [", ".join(m.get("entities") or []) for m in members],
                },
            )
            return _replay_merge_groups(groups, original_indices, len(members))
        except Exception as e:
            logger.warning(
                f"[{self.name}] LLM judgment failed for hyperedge group: {e}. Skipping merge for this group."
            )
            return []

    def _format_hyperedge_member_text(self, idx: int, hyperedge: Dict) -> str:
        nodes = hyperedge.get("entities", [])
        node_str = ", ".join(nodes[:10]) + ("..." if len(nodes) > 10 else "")
        desc = hyperedge.get("description", "")[:150]
        evidence = hyperedge.get("evidence_sentence", "")[:150]
        lines = [f"{idx + 1}. Hyperedge", f"   Nodes: {node_str}"]
        if desc:
            lines.append(f"   Description: {desc}")
        if evidence:
            lines.append(f"   Evidence: {evidence}")
        return "\n".join(lines)

    def _collapse_hyperedge_duplicates(
        self, hyperedges: List[Any], id_map: Dict[str, str]
    ) -> List[Any]:
        if not id_map or not hyperedges:
            return hyperedges

        original_objects = {}
        dict_list = []
        for h in hyperedges:
            if isinstance(h, Hyperedge):
                original_objects[h.id] = h
                dict_list.append(h.to_dict())
            elif isinstance(h, dict):
                dict_list.append(h)
            else:
                return hyperedges

        by_id = {h.get("id"): h for h in dict_list if h.get("id")}
        dropped = set(id_map.keys())
        result_dicts = []
        for h in dict_list:
            hid = h.get("id")
            if hid in dropped:
                continue
            if hid in id_map.values():
                for dup_id in (k for k, v in id_map.items() if v == hid):
                    dup = by_id.get(dup_id)
                    if dup:
                        if dup.get("evidence_sentence"):
                            h["evidence_sentence"] = (
                                (h.get("evidence_sentence", "") + "; " + dup["evidence_sentence"])
                                if h.get("evidence_sentence")
                                else dup["evidence_sentence"]
                            )
                        merge_into(h, dup)
                        if dup.get("confidence", 0) > h.get("confidence", 0):
                            h["confidence"] = dup["confidence"]
            result_dicts.append(h)

        result_objects = []
        for d in result_dicts:
            hid = d.get("id")
            if hid in original_objects:
                obj = original_objects[hid]
                obj.entities = d.get("entities", obj.entities)
                obj.entity_types = d.get("entity_types", obj.entity_types)
                obj.description = d.get("description", obj.description)
                obj.confidence = d.get("confidence", obj.confidence)
                obj.clarity = d.get("clarity", obj.clarity)
                obj.relevance = d.get("relevance", obj.relevance)
                obj.evidence_sentence = d.get("evidence_sentence", obj.evidence_sentence)
                result_objects.append(obj)
            else:
                try:
                    result_objects.append(
                        Hyperedge(
                            id=hid,
                            entities=d.get("entities", []),
                            entity_types=d.get("entity_types", []),
                            description=d.get("description", ""),
                            confidence=d.get("confidence", 0.0),
                            clarity=d.get("clarity", 0.0),
                            relevance=d.get("relevance", 0.0),
                            source=d.get("source", "dedup"),
                            evidence_sentence=d.get("evidence_sentence", ""),
                            has_confidence=d.get("has_confidence", False),
                            has_clarity=d.get("has_clarity", False),
                            has_relevance=d.get("has_relevance", False),
                            properties=d.get("properties", {}),
                            source_files=get_source_entries(d),
                        )
                    )
                except Exception as e:
                    logger.warning(f"[{self.name}] Failed to reconstruct Hyperedge: {e}")
                    continue

        return result_objects

    async def _deduplicate_binary_relations(self, relations: List[Any]) -> List[Any]:
        if not relations or len(relations) < 2:
            return relations

        rel_dicts = []
        original_objects = {}

        for r in relations:
            if isinstance(r, BinaryRelation):
                original_objects[r.id] = r
                rel_dicts.append(r.to_dict())
            elif isinstance(r, dict):
                rel_dicts.append(r)

        if len(rel_dicts) < 2:
            return relations

        def _norm(value: Any) -> str:
            return str(value or "").strip().lower()

        # Group by (head, tail); the relation phrase is only merged *within* such a
        # group. Canonicalising by phrase string alone would let a synonym decision
        # taken for one head/tail pair relabel every relation with the same phrase.
        groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for idx, d in enumerate(rel_dicts):
            head, tail = _norm(d.get("head")), _norm(d.get("tail"))
            if not head or not tail:
                continue
            groups[(head, tail)].append(idx)

        canonical: Dict[int, str] = {}

        for indices in groups.values():
            if len(indices) == 1:
                continue

            by_relation: Dict[str, List[int]] = defaultdict(list)
            for idx in indices:
                by_relation[_norm(rel_dicts[idx].get("relation"))].append(idx)

            merge_groups: List[List[int]] = []
            if len(by_relation) > 1:
                dicts_only = [rel_dicts[i] for i in indices]
                pairs = await self._find_similar_binary(dicts_only)
                if pairs:
                    raw_indices = list(indices)
                    for cluster in self._cluster_pairs(pairs, len(dicts_only)):
                        if len(cluster) < 2:
                            continue
                        mapped = [raw_indices[i] for i in cluster]
                        merge_groups.extend(
                            await self._judge_with_recursive_split(
                                mapped,
                                rel_dicts,
                                lambda idxs, mems: self._judge_binary_group(mems, idxs),
                                self.binary_max_group_size,
                            )
                        )
            # Identical relation strings are duplicates regardless of what the LLM
            # decided, so they are always collapsed.
            merge_groups.extend(list(v) for v in by_relation.values() if len(v) > 1)

            for group in merge_groups:
                if len(group) < 2:
                    continue
                best = max(group, key=lambda i: rel_dicts[i].get("confidence", 0.0))
                best_rel = _norm(rel_dicts[best].get("relation"))
                for idx in group:
                    canonical[idx] = best_rel

        deduped: List[Dict] = []
        seen: Dict[Tuple[str, str, str], Dict] = {}
        merged_count = 0
        for idx, d in enumerate(rel_dicts):
            relation = canonical.get(idx, _norm(d.get("relation")))
            if canonical.get(idx):
                d["relation"] = canonical[idx]
            key = (_norm(d.get("head")), relation, _norm(d.get("tail")))
            keeper = seen.get(key)
            if keeper is not None:
                self._merge_relation_sources(keeper, d)
                merged_count += 1
                continue
            seen[key] = d
            deduped.append(d)

        self._dedup_stats["binary_merged"] = merged_count

        result_objects = []
        for d in deduped:
            hid = d.get("id")
            if hid in original_objects:
                obj = original_objects[hid]
                obj.relation = d.get("relation", obj.relation)
                obj.confidence = d.get("confidence", obj.confidence)
                obj.clarity = d.get("clarity", obj.clarity)
                obj.relevance = d.get("relevance", obj.relevance)
                obj.evidence_sentence = d.get("evidence_sentence", obj.evidence_sentence)
                set_source_entries(obj, get_source_entries(d))
                result_objects.append(obj)
            else:
                try:
                    result_objects.append(
                        BinaryRelation(
                            id=hid,
                            head=d.get("head", ""),
                            relation=d.get("relation", ""),
                            tail=d.get("tail", ""),
                            confidence=d.get("confidence", 0.0),
                            clarity=d.get("clarity", 0.0),
                            relevance=d.get("relevance", 0.0),
                            source=d.get("source", "dedup"),
                            evidence_sentence=d.get("evidence_sentence", ""),
                            head_type=d.get("head_type", "Other"),
                            tail_type=d.get("tail_type", "Other"),
                            has_confidence=d.get("has_confidence", False),
                            has_clarity=d.get("has_clarity", False),
                            has_relevance=d.get("has_relevance", False),
                            properties=d.get("properties", {}),
                            source_files=get_source_entries(d),
                        )
                    )
                except Exception as e:
                    logger.warning(f"[{self.name}] Failed to reconstruct BinaryRelation: {e}")
                    continue

        return result_objects

    @staticmethod
    def _merge_relation_sources(keeper: Dict, duplicate: Dict) -> None:
        """Fold a dropped duplicate's sources into the relation being kept.

        来源必须**成对**合并（文件 ↔ 分块索引）：只并分块索引会让不同文档的
        编号混在一起，(file, chunk_id) 配对失去意义，之后无法再从 KG 回到原文。
        """
        merge_into(keeper, duplicate)

        keep_ev = keeper.get("evidence_sentence", "") or ""
        dup_ev = duplicate.get("evidence_sentence", "") or ""
        if dup_ev and dup_ev not in keep_ev:
            keeper["evidence_sentence"] = f"{keep_ev}; {dup_ev}" if keep_ev else dup_ev

        if duplicate.get("confidence", 0) > keeper.get("confidence", 0):
            for field in ("confidence", "clarity", "relevance"):
                keeper[field] = duplicate.get(field, keeper.get(field))

    async def _find_similar_binary(self, binaries: List[Dict]) -> List[Tuple[int, int, float]]:
        if len(binaries) < 2:
            return []
        if self.use_embedding:
            if len(binaries) > self.max_embedding_candidates:
                logger.warning(
                    f"[{self.name}] Binary dedup capped at {self.max_embedding_candidates} "
                    f"of {len(binaries)} relations"
                )
                binaries = binaries[: self.max_embedding_candidates]
            return await self._find_similar_binary_embedding(binaries)
        return self._find_similar_binary_character(binaries[: self.max_candidates])

    async def _find_similar_binary_embedding(
        self, binaries: List[Dict]
    ) -> List[Tuple[int, int, float]]:
        vectors = await self._embed_batch(
            binaries, self._build_binary_text, self._get_binary_cache_key
        )
        available = [(i, v) for i, v in enumerate(vectors) if v is not None]
        if len(available) < 2:
            return self._find_similar_binary_character(binaries[: self.max_candidates])
        return self._similar_pairs(
            [i for i, _ in available],
            [v for _, v in available],
            self.binary_similarity_threshold,
        )

    def _find_similar_binary_character(self, binaries: List[Dict]) -> List[Tuple[int, int, float]]:
        n = min(len(binaries), 500)
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                b1, b2 = binaries[i], binaries[j]
                h1, h2 = b1.get("head", "").lower(), b2.get("head", "").lower()
                t1, t2 = b1.get("tail", "").lower(), b2.get("tail", "").lower()
                if h1 != h2 or t1 != t2:
                    continue
                r1, r2 = b1.get("relation", "").lower(), b2.get("relation", "").lower()
                if r1 == r2:
                    pairs.append((i, j, 1.0))
                    continue
                sim = self._jaccard_similarity(r1, r2)
                if sim >= 0.6:
                    pairs.append((i, j, sim))
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs

    async def _judge_binary_group(
        self, members: List[Dict], original_indices: List[int]
    ) -> List[List[int]]:
        if len(members) < 2:
            return []

        member_texts = []
        for i, b in enumerate(members):
            head = b.get("head", "Unknown")
            relation = b.get("relation", "Unknown")
            tail = b.get("tail", "Unknown")
            evidence = b.get("evidence_sentence", "")[:150]
            lines = [
                f"{i + 1}. {head} --[{relation}]--> {tail}",
                f"   Evidence: {evidence if evidence else 'N/A'}",
            ]
            member_texts.append("\n".join(lines))

        cache = get_verdict_cache()
        cache_key = _merge_verdict_key("dedup-binary", member_texts)
        cached = cache.get(cache_key)
        if cached is not None:
            return _replay_merge_groups(cached.get("merge_groups"), original_indices, len(members))

        prompt = f"""
Determine which of the following {len(members)} binary relations describe the SAME relationship and should be merged.

{chr(10).join(member_texts)}

Rules:
1. Merge only when highly confident they describe the same relationship (synonyms, same direction)
2. Keep separate if they are different (different direction, different meaning)
3. If uncertain, keep separate

Output JSON:
{{"merge_groups": [[1,2,3], [4], [5,6]], "reasoning": "..."}}
Each sublist contains 1-based indices (1-{len(members)}) of members that should be merged.
"""
        try:
            cache.note_llm_call("dedup-binary")
            llm = self._build_llm(temperature=0.0).with_structured_output(MergeDecision)
            response = await self._call_llm(
                llm,
                [SystemMessage(content=self.binary_system_prompt), HumanMessage(content=prompt)],
            )
            groups = list(response.merge_groups)
            cache.set(
                cache_key,
                {
                    "merge_groups": groups,
                    "reasoning": getattr(response, "reasoning", "") or "",
                    "group": [
                        f"{m.get('head', '')} --[{m.get('relation', '')}]--> {m.get('tail', '')}"
                        for m in members
                    ],
                },
            )
            return _replay_merge_groups(groups, original_indices, len(members))
        except Exception as e:
            logger.warning(
                f"[{self.name}] LLM judgment failed for binary group: {e}. Skipping merge for this group."
            )
            return []

    def _build_merge_map(
        self, merge_groups: List[List[int]], items: List[Dict], id_field: str = "id"
    ) -> Dict[str, str]:
        if not merge_groups:
            return {}
        merge_map = {}
        for group in merge_groups:
            if len(group) <= 1:
                continue
            # 组内统一取"最长的名字"作为规范名，然后**组里每一个不等于它的成员都要
            # 映射过去，group[0] 也不例外** —— 否则最长名不在 group[0] 时循环里每个
            # old_name 都等于 best_name，一条映射都不产生，整组原封不动。
            names = {}
            for idx in group:
                name = items[idx].get("name", "") or items[idx].get(id_field, "")
                names[idx] = name
            best_name = max(names.values(), key=len, default="")
            if not best_name:
                continue
            for idx in group:
                old_name = names[idx]
                if old_name and old_name != best_name:
                    merge_map[old_name] = best_name
        return merge_map

    def _apply_entity_map(self, entities: List[Any], mapping: Dict[str, str]) -> List[Any]:
        if not mapping or not entities:
            return entities
        result = []
        for e in entities:
            if isinstance(e, KGEntity):
                target = mapping.get(e.name, e.name)
                existing = next(
                    (r for r in result if isinstance(r, KGEntity) and r.name == target), None
                )
                if existing:
                    merge_into(existing, e)
                    if (
                        e.evidence_sentence
                        and e.evidence_sentence not in existing.evidence_sentence
                    ):
                        existing.evidence_sentence = (
                            existing.evidence_sentence + "; " + e.evidence_sentence
                            if existing.evidence_sentence
                            else e.evidence_sentence
                        )
                    if e.original_names:
                        existing.original_names = list(
                            set(existing.original_names + e.original_names)
                        )
                    if e.quality.aggregated() > existing.quality.aggregated():
                        existing.quality = e.quality
                        existing.description = e.description or existing.description
                    continue
                e.name = target
                result.append(e)
            elif isinstance(e, dict):
                target = mapping.get(e.get("name", ""), e.get("name", ""))
                e["name"] = target
                existing = next(
                    (r for r in result if isinstance(r, dict) and r.get("name") == target), None
                )
                if existing:
                    merge_into(existing, e)
                    if e.get("evidence_sentence"):
                        existing["evidence_sentence"] = (
                            existing.get("evidence_sentence", "") + "; " + e["evidence_sentence"]
                            if existing.get("evidence_sentence")
                            else e["evidence_sentence"]
                        )
                    continue
                result.append(e)
            else:
                result.append(e)
        return result

    def _apply_entity_map_to_hyperedges(
        self, hyperedges: List[Any], mapping: Dict[str, str]
    ) -> List[Any]:
        if not mapping or not hyperedges:
            return hyperedges
        result = []
        for h in hyperedges:
            if isinstance(h, Hyperedge):
                new_entities = [mapping.get(e, e) for e in h.entities]
                h.entities = new_entities
                result.append(h)
            elif isinstance(h, dict):
                entities = h.get("entities", [])
                new_entities = [mapping.get(e, e) for e in entities]
                h["entities"] = new_entities
                result.append(h)
            else:
                result.append(h)
        return result

    def _apply_rel_map(self, relations: List[Any], mapping: Dict[str, str]) -> List[Any]:
        if not mapping:
            return relations

        for r in relations:
            if isinstance(r, BinaryRelation):
                old_head = r.head
                old_tail = r.tail
                r.head = mapping.get(old_head, old_head)
                r.tail = mapping.get(old_tail, old_tail)

            elif isinstance(r, dict):
                old_head = r.get("head", "")
                old_tail = r.get("tail", "")
                if old_head:
                    r["head"] = mapping.get(old_head, old_head)
                if old_tail:
                    r["tail"] = mapping.get(old_tail, old_tail)
            else:
                continue
        return relations

    async def process(
        self, io: IntermediateOutput, no_conflict: bool = False
    ) -> IntermediateOutput:
        t_start = time.time()
        self._dedup_stats = {"entity_merged": 0, "binary_merged": 0, "hyperedge_merged": 0}

        logger.info(
            f"[{self.name}] Entering process: entities={len(io.entities)}, binary={len(io.binary_relations)}, hyper={len(io.hyperedges)}, no_conflict={no_conflict}"
        )

        entity_merge_map = await self._deduplicate_entities(io)

        binary = io.final_binary or io.aligned_binary or io.binary_relations
        if binary and entity_merge_map:
            binary = self._apply_rel_map(binary, entity_merge_map)

        hyperedges = io.final_hyperedges or io.aligned_hyperedges or io.hyperedges
        if hyperedges and entity_merge_map:
            hyperedges = self._apply_entity_map_to_hyperedges(hyperedges, entity_merge_map)

        def _sanitize_item(item: Any) -> Any:
            try:
                set_source_entries(item, get_source_entries(item))
            except Exception as exc:  # 来源缺失不应阻断冲突消解
                logger.debug(f"[{self.name}] sanitize item sources failed: {exc}")
            return item

        if binary and self.use_global_conflict_resolution and len(binary) > 1 and not no_conflict:
            binary = [_sanitize_item(b) for b in binary]
            logger.info(
                f"[{self.name}] Running global conflict resolution on {len(binary)} binary relations"
            )
            try:
                binary = await ConflictResolutionAgent.resolve_globally(
                    binary, self.llm_factory, use_llm=self.config.get("use_llm", True)
                )
            except Exception as e:
                logger.warning(
                    f"[{self.name}] Conflict resolution failed for binary: {e}. Skipping."
                )

        if (
            hyperedges
            and self.use_global_conflict_resolution
            and len(hyperedges) > 1
            and not no_conflict
        ):
            hyperedges = [_sanitize_item(h) for h in hyperedges]
            logger.info(
                f"[{self.name}] Running global conflict resolution on {len(hyperedges)} hyperedges"
            )
            try:
                hyperedges = await ConflictResolutionAgent.resolve_hyperedges_globally(
                    hyperedges, self.llm_factory, use_llm=self.config.get("use_llm", True)
                )
            except Exception as e:
                logger.warning(
                    f"[{self.name}] Conflict resolution failed for hyperedges: {e}. Skipping."
                )

        if binary:
            binary = await self._deduplicate_binary_relations(binary)
            io.final_binary = binary
            io.aligned_binary = binary
            io.binary_relations = binary

        if hyperedges:
            io.final_hyperedges = hyperedges
            io.aligned_hyperedges = hyperedges
            io.hyperedges = hyperedges
        hyperedge_merge_map = await self._deduplicate_hyperedges(io)

        dedup_map = {}
        if entity_merge_map:
            dedup_map.update(entity_merge_map)
        if hyperedge_merge_map:
            dedup_map.update(hyperedge_merge_map)
        io.deduplication_map = dedup_map

        io.metadata["dedup_stats"] = self._dedup_stats
        io.metadata["no_conflict_applied"] = no_conflict
        # Persist anything the batched flushes have not written yet.
        self._embedding_cache.save()
        logger.info(
            f"[{self.name}] After process: dedup_stats={self._dedup_stats}, no_conflict={no_conflict}"
        )

        elapsed = time.time() - t_start
        self._log_step(
            io,
            f"Entity merges: {self._dedup_stats['entity_merged']} "
            f"(+{self._dedup_stats.get('entity_merged_deterministic', 0)} same-name/same-type), "
            f"Binary merges: {self._dedup_stats['binary_merged']}, "
            f"Hyperedge merges: {self._dedup_stats['hyperedge_merged']}, "
            f"no_conflict={no_conflict}",
            elapsed,
        )
        return io
