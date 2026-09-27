"""
generator.py — 批量假说生成

导师需求（第 4 条）：让用户划定一个**模糊的范围**，程序自动列一个表，
批量提出 100~200 条假说，便于专家评分与实验同学挑选。

"模糊范围"的表达方式（三种，可组合）
------------------------------------
1. **主题关键词**：如 ``["microgravity", "bone"]`` —— 从 KG 中检索相关实体作为种子。
2. **实体类型**：如 ``{"disease": 30, "chemical_or_drug": 20}`` —— 按类型配额采样。
3. **自由文本范围描述**：如 "微重力对骨代谢与免疫系统的影响" —— 用嵌入检索定位种子实体。

流程
----
``种子实体 → 查询构造 → 假说生成（KG 结构通路 / 可选 LLM 通路） → 内部执行 → 外部断言核验 → 打分排名``

两种生成通路
------------
- **structure**（默认，完全离线、可复现）：在知识超图上做 2~3 跳机制路径挖掘，
  把"尚未在图中直接出现的实体对 + 共同机制锚点"作为候选假说。
  优点：每条假说都自带可追溯的文献路径，无需 LLM；适合大批量（数百条）。
- **llm**：调用推理模块的 :class:`HypothesisGenerator` 生成开放式假说。
  质量更高但慢且消耗 API 配额，适合小批量精修。
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..logging_utils import make_progress
from ..reasoning.kg_interface import KGInterface

logger = logging.getLogger(__name__)


# ======================================================================
# 种子实体排序权重（显式、可调；只影响"挑哪些实体作种子"，不影响假说内容）
# ======================================================================
# 名称命中关键词的加成。取 0.5 是因为"名称里出现关键词"比"描述里出现"
# 强得多的相关性信号：命中比例满分是 1.0，名称命中额外给半个满分。
KEYWORD_NAME_BONUS = 0.50
# 实体三维质量分的加成权重
KEYWORD_QUALITY_WEIGHT = 0.15
# 连接度的加成权重，以及其饱和点（度数达到该值即拿满加成）
KEYWORD_DEGREE_WEIGHT = 0.05
KEYWORD_DEGREE_SATURATION = 10.0


# ======================================================================
# 数据类
# ======================================================================

@dataclass
class HypothesisRecord:
    """一条待评估的假说记录（批量表的一行）。"""

    hid: str
    statement: str
    hypothesis_type: str                 # binary | hyperedge
    query: str = ""
    scope: str = ""
    entities: List[str] = field(default_factory=list)
    entity_types: List[str] = field(default_factory=list)
    relation: str = ""
    description: str = ""
    mechanism_anchors: List[str] = field(default_factory=list)
    internal_confidence: float = 0.0
    internal_evidence: List[Dict[str, Any]] = field(default_factory=list)
    path_length: int = 0
    novelty: str = ""                    # known | extended | novel
    quality_score: float = 0.0           # 内部质量分（置信/清晰/相关加权）
    external_validation: Dict[str, Any] = field(default_factory=dict)
    # 综合排序分
    rank_score: float = 0.0
    generation_mode: str = "structure"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ======================================================================
# 种子实体检索
# ======================================================================

TYPE_ALIASES = {
    "disease": {"DISEASE"},
    "phenotype": {"PHENOTYPE"},
    "anatomy": {"ANATOMY"},
    "cell": {"CELL"},
    "organism": {"ORGANISM"},
    "gene": {"GENE"},
    "protein": {"PROTEIN"},
    "drug": {"CHEMICAL_OR_DRUG"},
    "chemical_or_drug": {"CHEMICAL_OR_DRUG"},
    "process": {"BIOLOGICAL_PROCESS"},
    "biological_process": {"BIOLOGICAL_PROCESS"},
    "method": {"METHOD"},
    "environmental_factor": {"ENVIRONMENTAL_FACTOR"},
    "organization": {"ORGANIZATION"},
}


class SeedSelector:
    """按"模糊范围"从知识图谱中挑选种子实体。"""

    def __init__(self, kg: KGInterface, llm_factory: Optional[Any] = None, seed: int = 42):
        self.kg = kg
        self.llm_factory = llm_factory
        self.rng = random.Random(seed)
        self._embedding_cache: Dict[str, Optional[np.ndarray]] = {}

    # ------------------------------------------------------------------
    def _entity_quality(self, ent: Dict[str, Any]) -> float:
        q = ent.get("quality") or {}
        vals = [
            float(q.get("confidence", ent.get("confidence", 0.0)) or 0.0),
            float(q.get("clarity", ent.get("clarity", 0.0)) or 0.0),
            float(q.get("relevance", ent.get("relevance", 0.0)) or 0.0),
        ]
        return sum(vals) / 3.0

    def _degree(self, name: str) -> int:
        return (
            len(self.kg.get_relations_from(name))
            + len(self.kg.get_relations_to(name))
            + len(self.kg.get_hyperedges_with_entity(name))
        )

    def _embed(self, text: str) -> Optional[np.ndarray]:
        if text in self._embedding_cache:
            return self._embedding_cache[text]
        vec = None
        if self.llm_factory is not None:
            try:
                client = self.llm_factory.create_embedding()
                arr = np.array(client.embed_query(text), dtype=np.float32)
                n = float(np.linalg.norm(arr))
                vec = arr / n if n > 0 else None
            except Exception as exc:
                logger.debug("[SeedSelector] 嵌入失败: %s", exc)
        self._embedding_cache[text] = vec
        return vec

    # ------------------------------------------------------------------
    def by_types(
        self,
        quotas: Dict[str, int],
        min_degree: int = 1,
        min_quality: float = 0.4,
    ) -> List[Dict[str, Any]]:
        """按类型配额采样高质量、有连接的实体。"""
        pools: Dict[str, List[Dict[str, Any]]] = {}
        for ent in self.kg.kg_data.get("knowledge_nodes", []):
            etype = (ent.get("type") or "").upper()
            name = ent.get("name") or ""
            if not name or self._entity_quality(ent) < min_quality:
                continue
            if self._degree(name) < min_degree:
                continue
            pools.setdefault(etype, []).append(ent)

        selected: List[Dict[str, Any]] = []
        for type_key, quota in (quotas or {}).items():
            wanted_types = TYPE_ALIASES.get(type_key.lower(), {type_key.upper()})
            pool: List[Dict[str, Any]] = []
            for t in wanted_types:
                pool.extend(pools.get(t, []))
            pool.sort(key=lambda e: (self._entity_quality(e), self._degree(e.get("name", ""))), reverse=True)
            # 从质量最高的前 3 倍配额里随机采样，保留多样性
            head = pool[: max(quota * 3, quota)]
            self.rng.shuffle(head)
            selected.extend(head[:quota])
        return selected

    def by_keywords(
        self,
        keywords: Sequence[str],
        top_k: int = 40,
        require_all: bool = False,
    ) -> List[Dict[str, Any]]:
        """按关键词在实体名/描述中做（大小写不敏感的）包含匹配。"""
        kws = [k.lower().strip() for k in keywords if k and k.strip()]
        if not kws:
            return []
        hits: List[Tuple[float, Dict[str, Any]]] = []
        for ent in self.kg.kg_data.get("knowledge_nodes", []):
            name = (ent.get("name") or "")
            desc = (ent.get("description") or "")
            hay = f"{name} {desc}".lower()
            matched = [k for k in kws if k in hay]
            if require_all and len(matched) < len(kws):
                continue
            if not matched:
                continue
            # 打分细则（全部为显式、可调的排序权重，只影响种子实体的挑选顺序，
            # 不影响任何假说的内容或验证结论）：
            #   1) 命中关键词比例：0–1
            #   2) 名称命中加成：+KEYWORD_NAME_BONUS（名称命中比描述命中更相关）
            #   3) 实体质量加成：× KEYWORD_QUALITY_WEIGHT
            #   4) 连接度加成：× KEYWORD_DEGREE_WEIGHT（饱和于 KEYWORD_DEGREE_SATURATION）
            score = len(matched) / len(kws)
            if any(k in name.lower() for k in kws):
                score += KEYWORD_NAME_BONUS
            score += KEYWORD_QUALITY_WEIGHT * self._entity_quality(ent)
            score += KEYWORD_DEGREE_WEIGHT * min(
                1.0, self._degree(name) / KEYWORD_DEGREE_SATURATION
            )
            hits.append((score, ent))
        hits.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in hits[:top_k]]

    def by_free_text(self, text: str, top_k: int = 40) -> List[Dict[str, Any]]:
        """
        自由文本范围描述 → 嵌入语义检索种子实体。

        先对全部实体名算嵌入（带缓存），取与描述最相似的 top_k。
        若嵌入服务不可用，则退化为关键词匹配。
        """
        if not text or not text.strip():
            return []
        q_vec = self._embed(text.strip())
        if q_vec is None:
            # 降级：用描述里的英文/中文词做关键词匹配
            tokens = [t for t in text.replace(",", " ").split() if len(t) > 2]
            return self.by_keywords(tokens, top_k=top_k)

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ent in self.kg.kg_data.get("knowledge_nodes", []):
            name = ent.get("name") or ""
            if not name:
                continue
            vec = self._embed(name)
            if vec is None:
                continue
            scored.append((float(np.dot(q_vec, vec)), ent))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]


# ======================================================================
# 假说生成
# ======================================================================

class BatchHypothesisGenerator:
    """
    批量假说生成器。

    用法::

        gen = BatchHypothesisGenerator(kg_interface)
        records = gen.generate(target_count=150, keywords=["microgravity", "bone"])
        records = await gen.generate_with_llm(target_count=20)
    """

    def __init__(
        self,
        kg: KGInterface,
        llm_factory: Optional[Any] = None,
        seed: int = 42,
        max_anchors_per_pair: int = 3,
    ):
        self.kg = kg
        self.llm_factory = llm_factory
        self.rng = random.Random(seed)
        self.selector = SeedSelector(kg, llm_factory=llm_factory, seed=seed)
        self.max_anchors_per_pair = max_anchors_per_pair
        self._entity_types = {
            name: (ent.get("type") or "") for name, ent in kg.entity_by_name.items()
        }

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    @staticmethod
    def _has_direct_relation(kg: KGInterface, a: str, b: str) -> bool:
        """判断 a、b 之间是否已存在直接关系（含超边共现）。"""
        for r in kg.get_relations_between(a, b) + kg.get_relations_between(b, a):
            if r:
                return True
        la, lb = a.lower(), b.lower()
        for h in kg.get_hyperedges_with_entity(a):
            ents = [e.lower() for e in h.get("entities", [])]
            if lb in ents and la in ents:
                return True
        return False

    def _bridges(self, a: str, b: str, max_bridges: int = 12) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        """找出连接 a 与 b 的中间节点（2 跳桥）。"""
        out: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        seen: Set[str] = set()
        for r1 in self.kg.get_relations_from(a) + self.kg.get_relations_to(a):
            mid = r1.get("tail") if r1.get("head", "").lower() == a.lower() else r1.get("head")
            if not mid or mid.lower() in (a.lower(), b.lower()) or mid in seen:
                continue
            seen.add(mid)
            for r2 in self.kg.get_relations_from(mid) + self.kg.get_relations_to(mid):
                other = r2.get("tail") if r2.get("head", "").lower() == mid.lower() else r2.get("head")
                if (other or "").lower() != b.lower():
                    continue
                out.append((mid, r1, r2))
                break
            if len(out) >= max_bridges:
                break
        out.sort(
            key=lambda t: min(
                float(t[1].get("confidence", 0.5) or 0.5),
                float(t[2].get("confidence", 0.5) or 0.5),
            ),
            reverse=True,
        )
        return out

    @staticmethod
    def _quality_of(*records: Dict[str, Any]) -> float:
        vals = []
        for r in records:
            q = r.get("quality") or {}
            vals.append(float(q.get("confidence", r.get("confidence", 0.5)) or 0.5))
        return sum(vals) / len(vals) if vals else 0.0

    # ------------------------------------------------------------------
    # 通路一：结构挖掘（默认、离线、可批量）
    # ------------------------------------------------------------------
    def generate_structural(
        self,
        target_count: int = 150,
        seeds: Optional[Sequence[Dict[str, Any]]] = None,
        quotas: Optional[Dict[str, int]] = None,
        keywords: Optional[Sequence[str]] = None,
        scope_text: str = "",
        min_path_confidence: float = 0.45,
        allow_known: bool = False,
        progress: bool = True,
    ) -> List[HypothesisRecord]:
        """
        基于知识超图结构批量生成假说。

        Args:
            target_count: 目标假说条数
            seeds: 直接指定种子实体（优先于 quotas/keywords/scope_text）
            quotas: 类型配额，如 ``{"disease": 30, "drug": 20}``
            keywords: 主题关键词
            scope_text: 自由文本范围描述
            min_path_confidence: 路径最低置信度门槛
            allow_known: 是否允许已知关系（默认只输出"尚未直接建立"的关系，即真·新假说）
        """
        # 1) 种子
        if seeds:
            seed_ents = list(seeds)
        else:
            seed_ents = []
            if quotas:
                seed_ents.extend(self.selector.by_types(quotas))
            if keywords:
                seed_ents.extend(self.selector.by_keywords(keywords, top_k=60))
            if scope_text:
                seed_ents.extend(self.selector.by_free_text(scope_text, top_k=60))
            if not seed_ents:
                seed_ents = self.selector.by_types(
                    {"disease": 20, "phenotype": 20, "biological_process": 15,
                     "protein": 15, "gene": 10, "chemical_or_drug": 15}
                )
        # 去重
        seen_names: Set[str] = set()
        uniq_seeds: List[Dict[str, Any]] = []
        for e in seed_ents:
            n = (e.get("name") or "").strip()
            if n and n.lower() not in seen_names:
                seen_names.add(n.lower())
                uniq_seeds.append(e)
        seed_ents = uniq_seeds
        logger.info("[BatchGen] 种子实体 %d 个", len(seed_ents))
        if len(seed_ents) < 2:
            return []

        # 2) 两两配对，挖掘桥接路径
        pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for i in range(len(seed_ents)):
            for j in range(i + 1, len(seed_ents)):
                pairs.append((seed_ents[i], seed_ents[j]))
        self.rng.shuffle(pairs)

        records: List[HypothesisRecord] = []
        seen_hyp: Set[Tuple[str, str]] = set()
        bar = make_progress("假说生成", min(len(pairs), target_count * 4), unit="对") if progress else None

        for a_ent, b_ent in pairs:
            if len(records) >= target_count:
                break
            a = (a_ent.get("name") or "").strip()
            b = (b_ent.get("name") or "").strip()
            if not a or not b or a.lower() == b.lower():
                continue
            key = (a.lower(), b.lower())
            if key in seen_hyp:
                continue
            seen_hyp.add(key)

            if bar is not None:
                try:
                    bar.update(1)
                except Exception:
                    pass

            if not allow_known and self._has_direct_relation(self.kg, a, b):
                continue

            bridges = self._bridges(a, b)
            bridges = [
                t for t in bridges
                if min(float(t[1].get("confidence", 0.5) or 0.5),
                       float(t[2].get("confidence", 0.5) or 0.5)) >= min_path_confidence
            ]
            if not bridges:
                continue

            anchors = [t[0] for t in bridges[: self.max_anchors_per_pair]]
            confs = [
                min(float(t[1].get("confidence", 0.5) or 0.5),
                    float(t[2].get("confidence", 0.5) or 0.5))
                for t in bridges
            ]
            internal_conf = sum(confs) / len(confs)
            evidence = []
            for mid, r1, r2 in bridges[:3]:
                evidence.append({
                    "anchor": mid,
                    "relation_1": f"{r1.get('head')} --[{r1.get('relation')}]--> {r1.get('tail')}",
                    "relation_2": f"{r2.get('head')} --[{r2.get('relation')}]--> {r2.get('tail')}",
                    "confidence": min(float(r1.get("confidence", 0.5) or 0.5),
                                      float(r2.get("confidence", 0.5) or 0.5)),
                    "evidence_sentence": (r1.get("evidence_sentence") or r2.get("evidence_sentence") or "")[:300],
                })

            # 判断是不是"表型/疾病方向"的关系，决定关系词
            target_type = (b_ent.get("type") or "").upper()
            if target_type in ("DISEASE", "PHENOTYPE"):
                relation = "may_affect"
                statement = f"({a}) --[may_affect via {', '.join(anchors)}]--> ({b})"
            else:
                relation = "may_associate_with"
                statement = f"({a}) --[may_associate_with via {', '.join(anchors)}]--> ({b})"

            records.append(HypothesisRecord(
                hid=f"H{len(records)+1:04d}",
                statement=statement,
                hypothesis_type="binary",
                entities=[a, b],
                entity_types=[self._entity_types.get(a, ""), self._entity_types.get(b, "")],
                relation=relation,
                mechanism_anchors=anchors,
                internal_confidence=internal_conf,
                internal_evidence=evidence,
                path_length=2,
                quality_score=self._quality_of(a_ent, b_ent),
                generation_mode="structure",
            ))

            # 同时产出一条超边型假说（含机制锚点，n≥3）
            if len(anchors) >= 1 and len(records) < target_count:
                hedge_entities = [a, b] + anchors[:2]
                records.append(HypothesisRecord(
                    hid=f"H{len(records)+1:04d}",
                    statement=f"({', '.join(hedge_entities)}) → 通过 {'、'.join(anchors[:2])} 介导的多元关联",
                    hypothesis_type="hyperedge",
                    entities=hedge_entities,
                    entity_types=[self._entity_types.get(e, "") for e in hedge_entities],
                    description=f"{a} 与 {b} 通过 {', '.join(anchors[:2])} 形成高阶机制关联",
                    mechanism_anchors=anchors[:2],
                    internal_confidence=internal_conf * 0.95,
                    internal_evidence=evidence[:2],
                    path_length=3,
                    quality_score=self._quality_of(a_ent, b_ent),
                    generation_mode="structure",
                ))

        if bar is not None:
            try:
                bar.close()
            except Exception:
                pass

        logger.info("[BatchGen] 结构通路生成假说 %d 条", len(records))
        return records[:target_count]

    # ------------------------------------------------------------------
    # 通路二：LLM 生成（高质量，小批量）
    # ------------------------------------------------------------------
    async def generate_with_llm(
        self,
        target_count: int = 20,
        seeds: Optional[Sequence[Dict[str, Any]]] = None,
        max_concurrency: int = 2,
        progress: bool = True,
    ) -> List[HypothesisRecord]:
        """
        调用推理模块的 :class:`HypothesisGenerator` 为若干种子实体生成开放式假说。
        """
        if self.llm_factory is None:
            logger.warning("[BatchGen] 未提供 LLMFactory，无法走 LLM 通路")
            return []
        try:
            from ..reasoning.generator_agent import HypothesisGenerator
        except Exception as exc:
            logger.warning("[BatchGen] 无法导入假说生成器: %s", exc)
            return []

        if not seeds:
            seeds = self.selector.by_types(
                {"disease": 8, "phenotype": 8, "biological_process": 6, "protein": 6}
            )
        ent_names = [e.get("name", "") for e in seeds if e.get("name")]
        if not ent_names:
            return []

        gen = HypothesisGenerator(self.llm_factory, self.kg)
        sem = asyncio.Semaphore(max(1, max_concurrency))
        results: List[HypothesisRecord] = []
        lock = asyncio.Lock()

        bar = make_progress("LLM假说生成", len(ent_names), unit="实体") if progress else None

        async def _one(name: str):
            async with sem:
                query = f"{name} 的作用机制及其相关的疾病或表型是什么？"
                try:
                    hyp = await gen.generate_initial(query, [name])
                except Exception as exc:
                    logger.warning("[BatchGen] LLM 生成失败 (%s): %s", name, exc)
                    hyp = None
                if hyp is not None:
                    async with lock:
                        n = len(results)
                        for b in hyp.binary_relations:
                            results.append(HypothesisRecord(
                                hid=f"L{n+len(results)+1:04d}",
                                statement=f"({b.head}) --[{b.relation}]--> ({b.tail})",
                                hypothesis_type="binary",
                                query=query,
                                entities=[b.head, b.tail],
                                entity_types=[self._entity_types.get(b.head, ""),
                                              self._entity_types.get(b.tail, "")],
                                relation=b.relation,
                                internal_confidence=float(b.confidence or 0.5),
                                internal_evidence=[{"evidence": (b.evidence or "")[:300]}],
                                generation_mode="llm",
                            ))
                        for h in hyp.hyperedges:
                            results.append(HypothesisRecord(
                                hid=f"L{n+len(results)+1:04d}",
                                statement=f"({', '.join(h.entities)}) → {h.description}",
                                hypothesis_type="hyperedge",
                                query=query,
                                entities=list(h.entities),
                                entity_types=[self._entity_types.get(e, "") for e in h.entities],
                                description=h.description,
                                internal_confidence=float(h.confidence or 0.5),
                                internal_evidence=[{"evidence": (h.evidence or "")[:300]}],
                                generation_mode="llm",
                            ))
                if bar is not None:
                    try:
                        bar.update(1)
                    except Exception:
                        pass

        await asyncio.gather(*[_one(n) for n in ent_names[: max(target_count, 8)]])

        if bar is not None:
            try:
                bar.close()
            except Exception:
                pass

        return results[:target_count]


__all__ = [
    "HypothesisRecord",
    "SeedSelector",
    "BatchHypothesisGenerator",
    "TYPE_ALIASES",
]
