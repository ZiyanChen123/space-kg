"""
intent_agent.py — 意图识别智能体
将自然语言问题解析为结构化查询条件
"""

import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..llm_factory import LLMFactory
from ..core.dedup import EmbeddingCache
from ..config import PipelineConfig
from .kg_interface import KGInterface
from .json_utils import extract_json_object
from .entity_index import EntityVectorIndex, normalize_text

logger = logging.getLogger(__name__)

#: 概念各自召回时的最低相似度。实测真实概念的第一名在 0.97~0.9999，
#: 设 0.5 只是拦掉彻底对不上的查询，真正的截断靠"相对阈值"（见 _recall_by_concepts）。
CONCEPT_MIN_SIMILARITY = 0.5

#: 概念抽取提示词。要求写成图谱里常见的**英文规范术语**：
#: 实体名多为英文，而问题可能是中文，这一步是跨语言对齐的落点。
CONCEPT_PROMPT = """Extract 2-4 core concepts from the scientific question below. They are used to
retrieve entities from a biomedical knowledge graph.

Question: {query}

Requirements:
- Write each concept as the canonical English term used in the knowledge graph.
- Cover the subject, the process and the key variables of the question. Do not extract
  only one of them, and do not put the whole question into a single concept.
- Keep each concept to 1-4 words. No questions, no sentences.
- Output JSON only: {{"concepts": ["...", "..."]}}
"""


class IntentAgent:
    """
    意图识别智能体
    将用户问题转换为结构化查询条件
    """

    def __init__(self, llm_factory: LLMFactory, kg_interface: KGInterface):
        self.llm_factory = llm_factory
        self.kg = kg_interface
        self._embedding_cache = EmbeddingCache()
        self._vector_cache: Dict[str, np.ndarray] = {}
        # 实体向量索引（批量 + 并发 + 独立持久化）
        self._entity_index = EntityVectorIndex()
        self._entity_index_built = False
        # 嵌入服务连续失败若干次后彻底停用，回退到字符串相似度
        self._embedding_failures = 0
        self._embedding_disabled = False

        self.config = PipelineConfig()
        self.entity_type_definitions = self.config.entity_definitions
        #: 最近一次概念拆分召回的结果（概念 / 图谱里无对应实体的概念 / 候选数），
        #: 供日志与上层记录"图谱缺哪个概念"这个事实。
        self.last_concepts: Dict[str, object] = {}

    def _build_llm(self, temperature: float = 0.0):
        return self.llm_factory.create(temperature=temperature)

    def _get_embedding(self, text: str, entity_type: str = "") -> Optional[np.ndarray]:
        if not text or self._embedding_disabled:
            return None

        # 规范化必须在**取缓存和发请求之前**做，而且两者用同一个字符串。
        # 原实现把缓存键写成 text.lower()、却把**原始大小写文本**送去嵌入，
        # 于是 'DNA methylation' 与 'dna methylation' 共用一个缓存槽却对应不同向量：
        # 先来的那个把向量写进去，后来的直接拿到错的。而 bge-m3 在这个端点上
        # 对大小写异常敏感（实测两者余弦只有 0.39），索引里的名字又是全小写的
        # KG 键 —— 结果就是实体召不回自己（实测排名 9206/10659）。
        text = normalize_text(text)
        name_key = text
        cache_key = f"ent_{name_key}|{entity_type.upper()}" if entity_type else f"ent_{name_key}"

        if cache_key in self._vector_cache:
            return self._vector_cache[cache_key]

        cached = self._embedding_cache.get(cache_key)
        if cached:
            vector = np.array(cached, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            self._vector_cache[cache_key] = vector
            return vector

        try:
            embedding_client = self.llm_factory.create_embedding()
            vec = embedding_client.embed_query(text)
            vector = np.array(vec, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            self._vector_cache[cache_key] = vector
            self._embedding_cache.set(cache_key, vector.tolist())
            self._embedding_failures = 0
            return vector
        except Exception as e:
            self._embedding_failures += 1
            if self._embedding_failures == 1:
                print(f"[IntentAgent] 嵌入计算失败: {e}")
            if self._embedding_failures >= 3:
                # 连续失败说明嵌入服务不可用：停用向量通路，
                # 后续改用字符串相似度，避免把上千次失败请求打到事件循环上
                self._embedding_disabled = True
                print("[IntentAgent] 嵌入服务连续失败，已切换为字符串相似度回退")
            return None

    # ------------------------------------------------------------------
    # 实体向量索引（批量）
    # ------------------------------------------------------------------
    def _build_entity_index(self) -> bool:
        """
        为全部实体名构建归一化向量索引。

        原实现是"每个实体名单独发一次嵌入请求"，并把结果写进去重模块的共享
        磁盘缓存（该缓存每 50 次插入重写整个 JSON），在 7000+ 实体的图谱上
        会导致数百秒的构建时间。现改为 :class:`EntityVectorIndex`：
        批量 + 并发 + 独立原子持久化；失败则整体回退到字符串相似度。
        """
        if self._entity_index_built:
            return self._entity_index is not None and self._entity_index.ready
        self._entity_index_built = True

        if self._embedding_disabled or not self.llm_factory:
            return False

        names = [n for n in self.kg.get_all_entity_names() if n]
        if not names:
            return False

        types = [(self.kg.get_entity(n) or {}).get("type", "") for n in names]
        try:
            ok = self._entity_index.build(
                names=names, types=types, llm_factory=self.llm_factory
            )
        except Exception as exc:
            print(f"[IntentAgent] 实体向量索引构建失败，回退字符串相似度: {exc}")
            ok = False

        if not ok:
            self._embedding_disabled = True
            return False
        return True

    def _get_type_hierarchy_prompt(self) -> str:
        """构建实体类型体系的 Prompt 描述（仅列出类型，不做任何推荐）"""
        if not self.entity_type_definitions:
            return "(no entity type definitions configured)"

        lines = ["Available entity types:"]
        for etype, desc in self.entity_type_definitions.items():
            lines.append(f"  - {etype}: {desc}")
        return "\n".join(lines)

    def _get_candidate_entities(
        self,
        query: str,
        top_k: int = 50,
        min_similarity: float = 0.1,
        concepts: Optional[List[str]] = None,
    ) -> List[Tuple[str, float, str]]:
        """获取与用户问题相关的候选实体列表（按相似度排序）。

        **为什么不再用整句问题当查询**（实测）：整句中文问题与英文实体名的余弦
        区分不开相关与离题，`bone loss` 连英文问题 "Does microgravity cause bone
        loss?" 都进不了 top-50，而一堆 `simulated microgravity conditions` 这类
        词面相近的变体把 50 个名额占满。9B 只能从这个池子里挑，于是挑出
        `combination spaceflight exposures` + `MARS 500 habitat`，问题里的核心概念
        `DNA methylation` 从未进入候选 —— 下游链条因此写成 `fluoride treatment → TOS`。

        现在的通路：**先把问题拆成概念词，再对每个概念各自做向量召回**。
        实测概念各自召回能把 `dna methylation` / `spaceflight` / `bone loss`
        精确排到第 1 名（0.97~0.9999）。
        """
        all_names = self.kg.get_all_entity_names()
        if not all_names:
            return []

        if not self._build_entity_index():
            # 嵌入服务不可用时退回字符串相似度（整句词重叠），保证功能可用
            return self._keyword_candidates(query, all_names, top_k)

        if concepts:
            merged, gaps = self._recall_by_concepts(concepts)
            self.last_concepts = {"concepts": list(concepts), "gaps": gaps,
                                  "n_candidates": len(merged)}
            if merged:
                return merged[:top_k]
            # 所有概念在图谱里都没有对应实体 → 记录事实，并退回整句召回兜底
            self.last_concepts["fallback"] = True

        q_vec = self._get_embedding(query)
        if q_vec is not None:
            results = self._entity_index.search(
                q_vec, top_k=top_k, min_similarity=min_similarity
            )
            if results:
                return results

        # 最后兜底：字符串相似度
        return self._keyword_candidates(query, all_names, top_k)

    # ------------------------------------------------------------------
    # 概念拆分召回
    # ------------------------------------------------------------------
    def _recall_by_concepts(
        self,
        concepts: Sequence[str],
        per_concept: int = 8,
        margin: float = 0.10,
    ) -> Tuple[List[Tuple[str, float, str]], List[str]]:
        """每个概念各自召回，合并成候选；返回 ``(候选, 未命中概念)``。

        两条截断规则都是实测逼出来的：

        1. **相对阈值**（top1 − ``margin``）：概念各次召回的第一名就在 0.97~0.9999，
           而第 2~8 名是 0.72~0.78 的无关项（`mnc formation`、`sleuth`…）。
           用绝对阈值分不开，用"比第一名低多少"一截就干净。
        2. **词元重叠**：图谱里没有对应实体的概念（如 `species`）会召回一批
           1.0000 的退化短名（ros / sm / eyes / flight）—— 那是嵌入对超短串的退化，
           不是语义相似。要求概念与实体名有共现词元（或互为子串）才收，这类噪声全灭。
           没命中的概念记成 gap 返回，**不硬塞实体**。
        """
        merged: Dict[str, Tuple[float, str]] = {}
        gaps: List[str] = []
        for concept in concepts:
            q_vec = self._get_embedding(concept)
            if q_vec is None:
                gaps.append(concept)
                continue
            hits = self._entity_index.search(
                q_vec, top_k=per_concept, min_similarity=CONCEPT_MIN_SIMILARITY
            )
            if not hits:
                gaps.append(concept)
                continue
            cutoff = max(CONCEPT_MIN_SIMILARITY, float(hits[0][1]) - margin)
            kept = [(n, s, t) for n, s, t in hits
                    if s >= cutoff and self._lexically_related(concept, n)]
            if not kept:
                gaps.append(concept)
                continue
            for name, sim, etype in kept:
                prev = merged.get(name)
                if prev is None or sim > prev[0]:
                    merged[name] = (sim, etype)
        ordered = sorted(merged.items(), key=lambda kv: -kv[1][0])
        return [(n, s, t) for n, (s, t) in ordered], gaps

    @staticmethod
    def _lexically_related(concept: str, name: str) -> bool:
        """概念与实体名是否有词元重叠（或互为子串）。"""
        c = normalize_text(concept)
        n = normalize_text(name)
        if not c or not n:
            return False
        if c in n or n in c:
            return True
        return bool(IntentAgent._token_set(c) & IntentAgent._token_set(n))

    async def _extract_concepts(self, query: str) -> List[str]:
        """把问题拆成 2~4 个核心概念词（英文规范术语优先）。

        提示词刻意要求写成图谱里常见的英文规范名，并按"概念词个数"限制在 4 个以内：
        概念太多会把图谱里没有的词也拉进来，太少（如整句）就退化成实测那种噪声召回。
        """
        try:
            llm = self._build_llm(temperature=0.0)
            response = await llm.ainvoke(CONCEPT_PROMPT.format(query=query))
            text = str(getattr(response, "content", response))
            data = extract_json_object(text) or {}
            raw = data.get("concepts") or []
            out: List[str] = []
            seen = set()
            for item in raw:
                c = normalize_text(item)
                if c and c not in seen:
                    seen.add(c)
                    out.append(c)
            return out[:4]
        except Exception as exc:  # noqa: BLE001 - 抽不出概念就退回整句召回
            logger.warning("[IntentAgent] 概念抽取失败，退回整句召回: %s", exc)
            return []


    @staticmethod
    def _token_set(text: str) -> set:
        """把文本切成词元集合（大小写不敏感，各类标点都是分隔符）。

        分隔符必须包含**连字符**：化学名/修饰位点在实体名里可能写成
        ``5-methylcytosine``，概念词却可能写成 ``5 methylcytosine``，
        不切开就一个词元都对不上。非 ASCII 字符（中文/其它文字）保持原样，
        不能当分隔符切掉，否则中文实体名会直接变成空集。
        """
        lowered = (text or "").lower()
        parts = re.split(r"""[\s,;:()\[\]{}/\\|+*&^%$#@!?"'`~<>=_\-]+""", lowered)
        return {t for t in parts if t}

    def _keyword_candidates(
        self, query: str, all_names: List[str], top_k: int
    ) -> List[Tuple[str, float, str]]:
        """基于词重叠的候选实体检索（嵌入不可用时的回退方案）。"""
        q_tokens = self._token_set(query)
        q_lower = (query or "").lower().strip()
        scored: List[Tuple[float, str, str]] = []
        for name in all_names:
            n_lower = name.lower()
            score = 0.0
            if q_lower and (q_lower in n_lower or n_lower in q_lower):
                score = 0.8
            else:
                n_tokens = self._token_set(name)
                if q_tokens and n_tokens:
                    inter = len(q_tokens & n_tokens)
                    if inter:
                        score = 0.6 * inter / len(q_tokens | n_tokens)
            if score > 0:
                entity = self.kg.get_entity(name)
                scored.append((score, name, (entity or {}).get("type", "")))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(n, s, t) for s, n, t in scored[:top_k]]

    def _build_entity_list_with_types(self, candidates: List[Tuple[str, float, str]]) -> str:
        """构建带类型的实体列表描述"""
        lines = []
        for i, (name, sim, etype) in enumerate(candidates, 1):
            type_hint = f" (type: {etype})" if etype else ""
            lines.append(f"  {i}. {name}{type_hint} (similarity: {sim:.3f})")
        return "\n".join(lines)

    def _build_intent_prompt(
        self,
        query: str,
        candidate_entities: List[Tuple[str, float, str]],
        context: Optional[Dict] = None,
    ) -> str:
        """构建意图识别的 Prompt"""
        entity_list = self._build_entity_list_with_types(candidate_entities)
        relation_list = "\n".join([f"  - {r}" for r in self.kg.get_all_relation_types()[:50]])
        type_hierarchy = self._get_type_hierarchy_prompt()

        return f"""You parse a scientific question into a structured query for a biomedical
knowledge graph.

Question: {query}

Context: {context if context else "none"}

Entity types:
{type_hierarchy}

Candidate entities (ranked by embedding similarity to the question):
{entity_list}

Available relation types (sample):
{relation_list}

Pick the 1-3 candidate entities that best serve as observed entities, meaning the objects
the question is about.

Output JSON:
{{
    "observations": ["entity name 1", "entity name 2"],
    "target_entity_types": ["target entity type"],
    "relation_constraints": [],
    "entity_constraints": [],
    "max_depth": 2,
    "prefer_hyperedges": true
}}

Return JSON only."""

    async def parse_intent(self, query: str, context: Optional[Dict] = None) -> Dict:
        # 先拆概念，再用每个概念各自召回 —— 整句召回实测区分不开相关与离题，
        # 会把问题里的核心概念（DNA methylation）整条丢掉。
        concepts = await self._extract_concepts(query)
        candidates = self._get_candidate_entities(
            query, top_k=50, min_similarity=0.1, concepts=concepts
        )
        if concepts:
            logger.info("[IntentAgent] 概念=%s 候选=%d 图谱无对应实体的概念=%s",
                        concepts, len(candidates),
                        (self.last_concepts or {}).get("gaps"))

        if not candidates:
            return {
                "observations": [],
                "target_entity_types": [],
                "relation_constraints": [],
                "entity_constraints": [],
                "max_depth": 2,
                "prefer_hyperedges": True,
                "concepts": concepts,
                "concept_gaps": list((self.last_concepts or {}).get("gaps") or []),
                "error": "No relevant entities found for query",
            }

        prompt = self._build_intent_prompt(query, candidates, context)

        llm = self._build_llm(temperature=0.0)
        response = await llm.ainvoke(prompt)

        result = self._parse_response(response.content)

        observations = result.get("observations", [])
        candidate_names = [name for name, _, _ in candidates]
        validated = []
        for name in observations:
            if name in candidate_names:
                validated.append(name)
            else:
                search_result = self.kg.search_entity(name, fuzzy=True, top_k=1)
                if search_result:
                    matched_name = search_result[0].get("name", "")
                    if matched_name in candidate_names or self.kg.get_entity(matched_name):
                        validated.append(matched_name)

        result["observations"] = validated if validated else candidate_names[:1]
        result["concepts"] = concepts
        result["concept_gaps"] = list((self.last_concepts or {}).get("gaps") or [])
        return result

    def _parse_response(self, content: str) -> Dict:
        data = extract_json_object(content)
        if data:
            data.setdefault("observations", [])
            data.setdefault("target_entity_types", [])
            data.setdefault("relation_constraints", [])
            data.setdefault("entity_constraints", [])
            data.setdefault("max_depth", 2)
            data.setdefault("prefer_hyperedges", True)
            if not isinstance(data.get("observations"), list):
                data["observations"] = []
            return data

        return {
            "observations": [],
            "target_entity_types": [],
            "relation_constraints": [],
            "entity_constraints": [],
            "max_depth": 2,
            "prefer_hyperedges": True,
        }