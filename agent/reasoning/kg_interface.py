"""
kg_interface.py — KG查询接口（混合检索增强版）
支持：关键词匹配 + 向量语义检索（Hybrid Search），现已扩展至超边（Hyperedge）
"""

import logging

import numpy as np
from typing import Dict, List, Optional, Sequence, Tuple
from collections import defaultdict

from ..llm_factory import LLMFactory

logger = logging.getLogger(__name__)


class KGInterface:
    """
    知识图谱查询接口
    支持：
    1. 按名称/类型查找实体
    2. 查找实体间的关系
    3. 查找包含指定实体的超边（精确 + 模糊向量检索）
    4. 多跳路径查询
    5. 混合检索（关键词 + 向量语义）
    """

    def __init__(self, kg_data: Dict, llm_factory: Optional[LLMFactory] = None):
        """
        Args:
            kg_data: 完整的KG数据（包含 knowledge_nodes, binary_relations, hyperedges）
            llm_factory: LLMFactory 实例，用于获取嵌入模型（若不提供则回退至纯关键词检索）
        """
        self.kg_data = kg_data
        self.llm_factory = llm_factory

        # 1. 构建基础索引（关键词检索用）
        self._build_indices()

        # 2. 向量检索相关（延迟初始化）
        self._entity_embeddings: Optional[np.ndarray] = None
        self._entity_names_list: List[str] = []  # 与向量矩阵顺序一致

        self._hyperedge_embeddings: Optional[np.ndarray] = None
        self._hyperedge_list: List[Dict] = []  # 与向量矩阵顺序一致

        self._embedding_model = None
        self._embedding_initialized = False
        self._hyperedge_embedding_initialized = False

    def _build_indices(self):
        """构建各类索引，加速查询"""
        # 实体索引
        self.entity_by_name: Dict[str, Dict] = {}
        self.entity_by_type: Dict[str, List[Dict]] = defaultdict(list)
        self.entity_by_id: Dict[str, Dict] = {}

        for e in self.kg_data.get("knowledge_nodes", []):
            name = e.get("name", "").lower().strip()
            if name:
                self.entity_by_name[name] = e
            etype = e.get("type", "Unknown")
            self.entity_by_type[etype].append(e)
            eid = e.get("id", "")
            if eid:
                self.entity_by_id[eid] = e

        # 关系索引
        self.relations_by_head: Dict[str, List[Dict]] = defaultdict(list)
        self.relations_by_tail: Dict[str, List[Dict]] = defaultdict(list)
        self.relations_by_pair: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
        self.relations_by_type: Dict[str, List[Dict]] = defaultdict(list)

        for r in self.kg_data.get("binary_relations", []):
            head = r.get("head", "").lower().strip()
            tail = r.get("tail", "").lower().strip()
            rel_type = r.get("relation", "").lower().strip()
            if head:
                self.relations_by_head[head].append(r)
            if tail:
                self.relations_by_tail[tail].append(r)
            if head and tail:
                self.relations_by_pair[(head, tail)].append(r)
            if rel_type:
                self.relations_by_type[rel_type].append(r)

        # 超边索引（精确匹配用，保留原方法）
        self.hyperedges_by_entity: Dict[str, List[Dict]] = defaultdict(list)
        for h in self.kg_data.get("hyperedges", []):
            for entity_name in h.get("entities", []):
                name = entity_name.lower().strip()
                if name:
                    self.hyperedges_by_entity[name].append(h)

    # ============================================================
    # 向量索引构建（延迟加载）
    # ============================================================
    def _ensure_embeddings(self):
        """确保实体向量索引已构建（带缓存机制）"""
        if self._embedding_initialized:
            return
        if not self.llm_factory:
            logger.warning("未提供 LLMFactory，无法使用向量检索，回退至关键词匹配")
            self._embedding_initialized = True
            return

        try:
            entities = self.kg_data.get("knowledge_nodes", [])
            if not entities:
                self._embedding_initialized = True
                return

            texts = []
            names = []
            for e in entities:
                name = e.get("name", "")
                if not name:
                    continue
                desc = e.get("description", "")
                text = f"{name}. {desc}" if desc else name
                texts.append(text)
                names.append(name)

            if not texts:
                self._embedding_initialized = True
                return

            embedding_client = self.llm_factory.create_embedding()
            # 尝试批量接口（OpenAI 风格）
            try:
                embeddings = embedding_client.embed_documents(texts)
            except AttributeError:
                # 降级为逐个嵌入
                embeddings = [embedding_client.embed_query(t) for t in texts]

            if embeddings:
                self._entity_embeddings = np.array(embeddings, dtype=np.float32)
                # 归一化（便于余弦相似度计算）
                norms = np.linalg.norm(self._entity_embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1e-8
                self._entity_embeddings = self._entity_embeddings / norms
                self._entity_names_list = names
                logger.info(f"向量索引构建完成，共 {len(names)} 个实体")

        except Exception as e:
            logger.warning(f"向量索引构建失败: {e}，回退至关键词匹配")
        finally:
            self._embedding_initialized = True

    def _ensure_hyperedge_embeddings(self):
        """确保超边向量索引已构建"""
        if self._hyperedge_embedding_initialized:
            return
        if not self.llm_factory:
            logger.warning("未提供 LLMFactory，无法使用超边向量检索")
            self._hyperedge_embedding_initialized = True
            return

        try:
            hyperedges = self.kg_data.get("hyperedges", [])
            if not hyperedges:
                self._hyperedge_embedding_initialized = True
                return

            texts = []
            for h in hyperedges:
                entities_str = ", ".join(h.get("entities", []))
                desc = h.get("description", "")
                texts.append(f"Entities: {entities_str}. Description: {desc}")

            embedding_client = self.llm_factory.create_embedding()
            try:
                embeddings = embedding_client.embed_documents(texts)
            except AttributeError:
                embeddings = [embedding_client.embed_query(t) for t in texts]

            if embeddings:
                self._hyperedge_embeddings = np.array(embeddings, dtype=np.float32)
                norms = np.linalg.norm(self._hyperedge_embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1e-8
                self._hyperedge_embeddings = self._hyperedge_embeddings / norms
                self._hyperedge_list = hyperedges
                logger.info(f"超边向量索引构建完成，共 {len(hyperedges)} 条")

        except Exception as e:
            logger.warning(f"超边向量索引构建失败: {e}")
        finally:
            self._hyperedge_embedding_initialized = True

    def _get_query_embedding(self, query: str) -> Optional[np.ndarray]:
        """获取查询向量"""
        if not self.llm_factory or not query:
            return None
        try:
            embedding_client = self.llm_factory.create_embedding()
            vec = embedding_client.embed_query(query)
            vec = np.array(vec, dtype=np.float32)
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 0 else None
        except Exception as e:
            logger.warning(f"查询向量化失败: {e}")
            return None

    # ============================================================
    # 核心检索方法（混合检索）
    # ============================================================
    def search_entity(self, query: str, fuzzy: bool = True, top_k: int = 5) -> List[Dict]:
        """
        混合检索实体：
        1. 关键词精确/模糊匹配（保底召回）
        2. 向量语义匹配（提升召回和排序）
        3. RRF 融合排序
        """
        query = query.lower().strip()
        if not query:
            return []

        # ---------- 阶段1: 关键词匹配 ----------
        keyword_results = []
        keyword_scores = {}

        # 精确匹配直接返回（最高优先级）
        if query in self.entity_by_name:
            return [self.entity_by_name[query]]

        if fuzzy:
            for name, entity in self.entity_by_name.items():
                score = 0.0
                if query in name or name in query:
                    score = 0.9
                elif abs(len(name) - len(query)) <= 2:
                    common = set(name) & set(query)
                    if len(common) >= min(len(name), len(query)) * 0.6:
                        score = 0.5
                if score > 0:
                    keyword_results.append(entity)
                    keyword_scores[entity.get("id", name)] = score

        # ---------- 阶段2: 向量语义匹配 ----------
        self._ensure_embeddings()
        vector_results = []
        vector_scores = {}

        if self._entity_embeddings is not None and len(self._entity_names_list) > 0:
            q_vec = self._get_query_embedding(query)
            if q_vec is not None:
                similarities = np.dot(self._entity_embeddings, q_vec)
                top_n = min(len(self._entity_names_list), top_k * 2)
                top_indices = np.argsort(similarities)[-top_n:][::-1]
                for idx in top_indices:
                    if similarities[idx] > 0.3:  # 相似度阈值，避免乱匹配
                        name = self._entity_names_list[idx]
                        entity = self.entity_by_name.get(name)
                        if entity:
                            vector_results.append(entity)
                            vector_scores[entity.get("id", name)] = float(similarities[idx])

        # ---------- 阶段3: RRF 融合排序 ----------
        rrf_k = 60
        rrf_scores = {}

        for i, entity in enumerate(keyword_results):
            eid = entity.get("id", entity.get("name", ""))
            rrf_scores[eid] = rrf_scores.get(eid, 0) + 1 / (rrf_k + i + 1)

        for i, entity in enumerate(vector_results):
            eid = entity.get("id", entity.get("name", ""))
            rrf_scores[eid] = rrf_scores.get(eid, 0) + 1 / (rrf_k + i + 1)

        # 如果融合结果为空，返回关键词结果（保底）
        if not rrf_scores:
            return keyword_results

        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        final_entities = []
        seen = set()
        for eid in sorted_ids:
            entity = self.entity_by_id.get(eid)
            if not entity:
                # 若 id 匹配不到，尝试通过 name 查找（兼容旧数据）
                for name, e in self.entity_by_name.items():
                    if e.get("id") == eid or name == eid:
                        entity = e
                        break
            if entity and entity.get("name") not in seen:
                seen.add(entity.get("name"))
                final_entities.append(entity)
            if len(final_entities) >= top_k:
                break

        return final_entities

    # ============================================================
    # 超边模糊检索（新增）
    # ============================================================
    def search_hyperedges(
        self,
        query_entities: List[str],
        query_description: str = "",
        top_k: int = 5,
        entity_jaccard_threshold: float = 0.0,
        vector_threshold: float = 0.3,
    ) -> List[Dict]:
        """
        混合检索超边：
        1. 关键词（实体名 Jaccard 相似度）
        2. 向量（描述语义）——若 query_description 非空
        3. RRF 融合排序
        """
        query_ents = set([e.lower().strip() for e in query_entities if e])
        if not query_ents:
            return []

        self._ensure_hyperedge_embeddings()

        # ---- 1. 关键词信号（实体名 Jaccard） ----
        keyword_results = []  # list of (index, score)
        for idx, h in enumerate(self._hyperedge_list):
            h_ents = set([e.lower().strip() for e in h.get("entities", []) if e])
            if not h_ents:
                continue
            inter = len(query_ents & h_ents)
            union = len(query_ents | h_ents)
            score = inter / union if union > 0 else 0.0
            if score > entity_jaccard_threshold:
                keyword_results.append((idx, score))

        # ---- 2. 向量信号（基于描述语义） ----
        vector_results = []
        if query_description and self._hyperedge_embeddings is not None:
            q_vec = self._get_query_embedding(query_description)
            if q_vec is not None:
                similarities = np.dot(self._hyperedge_embeddings, q_vec)
                top_n = min(len(self._hyperedge_list), top_k * 3)
                top_indices = np.argsort(similarities)[-top_n:][::-1]
                for idx in top_indices:
                    if similarities[idx] > vector_threshold:
                        vector_results.append((idx, float(similarities[idx])))

        # ---- 3. RRF 融合 ----
        rrf_k = 60
        rrf_scores = {}
        for rank, (idx, score) in enumerate(keyword_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (rrf_k + rank + 1)
        for rank, (idx, score) in enumerate(vector_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (rrf_k + rank + 1)

        # 若没有融合结果，返回关键词结果
        if not rrf_scores:
            return [self._hyperedge_list[idx] for idx, _ in keyword_results[:top_k]]

        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        result_hyperedges = []
        seen_ids = set()
        for idx in sorted_indices:
            h = self._hyperedge_list[idx]
            hid = h.get("id", hash(str(h)))
            if hid not in seen_ids:
                seen_ids.add(hid)
                result_hyperedges.append(h)
            if len(result_hyperedges) >= top_k:
                break
        return result_hyperedges

    # ============================================================
    # 原有精确匹配方法（保留）
    # ============================================================
    def get_entity(self, name: str) -> Optional[Dict]:
        """按名称获取实体（精确匹配）"""
        return self.entity_by_name.get(name.lower().strip())

    def get_entities_by_type(self, etype: str) -> List[Dict]:
        """按类型获取实体"""
        return self.entity_by_type.get(etype.upper(), [])

    def resolve_name(self, name: str) -> str:
        """
        将用户给出的实体名解析为 KG 中的规范实体名。
        精确匹配失败时退化为模糊搜索，取置信度最高的候选；无匹配则原样返回。
        """
        if not name:
            return name
        entity = self.get_entity(name)
        if entity:
            return entity.get("name", name)
        results = self.search_entity(name, fuzzy=True, top_k=1)
        if results:
            return results[0].get("name", name)
        return name

    def resolve_names(self, names: List[str]) -> List[str]:
        """批量规范化实体名，去重保序。"""
        seen = set()
        out = []
        for n in names:
            r = self.resolve_name(n)
            rl = r.lower().strip()
            if rl and rl not in seen:
                seen.add(rl)
                out.append(r)
        return out

    def get_relations_between(
        self, head: str, tail: str, relation_type: Optional[str] = None
    ) -> List[Dict]:
        """获取两个实体之间的关系"""
        key = (head.lower().strip(), tail.lower().strip())
        results = self.relations_by_pair.get(key, [])

        if relation_type:
            rel_type = relation_type.lower().strip()
            results = [r for r in results if r.get("relation", "").lower().strip() == rel_type]

        results.sort(key=lambda r: r.get("confidence", 0), reverse=True)
        return results

    def get_relations_from(self, head: str) -> List[Dict]:
        """获取从某个实体出发的所有关系"""
        return self.relations_by_head.get(head.lower().strip(), [])

    def get_relations_to(self, tail: str) -> List[Dict]:
        """获取指向某个实体的所有关系"""
        return self.relations_by_tail.get(tail.lower().strip(), [])

    def get_relations_by_type(self, rel_type: str) -> List[Dict]:
        """按关系类型查询"""
        return self.relations_by_type.get(rel_type.lower().strip(), [])

    def get_hyperedges_with_entity(self, entity_name: str) -> List[Dict]:
        """获取包含指定实体的所有超边（精确）"""
        return self.hyperedges_by_entity.get(entity_name.lower().strip(), [])

    def get_hyperedges_with_entities(self, entity_names: List[str]) -> List[Dict]:
        """获取同时包含多个实体的超边（精确匹配所有实体）"""
        entity_names_lower = [n.lower().strip() for n in entity_names]
        results = []
        for h in self.kg_data.get("hyperedges", []):
            h_entities = [e.lower().strip() for e in h.get("entities", [])]
            if all(e in h_entities for e in entity_names_lower):
                results.append(h)
        results.sort(key=lambda h: h.get("confidence", 0), reverse=True)
        return results

    def get_neighborhood(self, entity_name: str, depth: int = 1) -> Dict:
        """
        获取实体的邻域信息
        Returns:
            {
                "entity": 实体信息,
                "out_relations": [关系列表],
                "in_relations": [关系列表],
                "hyperedges": [超边列表],
            }
        """
        entity = self.get_entity(entity_name)
        if not entity:
            return {}

        result = {
            "entity": entity,
            "out_relations": self.get_relations_from(entity_name),
            "in_relations": self.get_relations_to(entity_name),
            "hyperedges": self.get_hyperedges_with_entity(entity_name),
        }

        if depth > 1:
            for r in result["out_relations"]:
                tail = r.get("tail", "")
                if tail:
                    sub = self.get_neighborhood(tail, depth - 1)
                    result[f"via_{r.get('relation', '')}_to_{tail}"] = sub

        return result

    def get_common_relations(
        self, entity_names: List[str], min_confidence: float = 0.4
    ) -> List[Dict]:
        """
        获取多个实体共同参与的关系
        """
        if len(entity_names) < 2:
            return []

        entity_rels = []
        for name in entity_names:
            rels = set()
            for r in self.get_relations_from(name):
                rel_key = (
                    r.get("head", "").lower(),
                    r.get("relation", "").lower(),
                    r.get("tail", "").lower(),
                )
                if r.get("confidence", 0) >= min_confidence:
                    rels.add(rel_key)
            for r in self.get_relations_to(name):
                rel_key = (
                    r.get("head", "").lower(),
                    r.get("relation", "").lower(),
                    r.get("tail", "").lower(),
                )
                if r.get("confidence", 0) >= min_confidence:
                    rels.add(rel_key)
            entity_rels.append(rels)

        common = entity_rels[0]
        for rels in entity_rels[1:]:
            common = common & rels

        results = []
        for head, rel, tail in common:
            results.extend(self.get_relations_between(head, tail, rel))

        return results

    def get_all_entity_names(self) -> List[str]:
        """获取所有实体名称"""
        return list(self.entity_by_name.keys())

    def get_all_relation_types(self) -> List[str]:
        """获取所有关系类型"""
        return list(self.relations_by_type.keys())

    # ============================================================
    # 相关性打分（用于筛掉"离题锚点"）
    # ============================================================

    def relevance_scores(self, query: str, names: Sequence[str]) -> Dict[str, float]:
        """给定实体名列表，返回各自与 ``query`` 的语义相似度。

        为什么需要它：实体召回走的是关键词 + 向量 + RRF 融合，**召回不等于相关**。
        实测导师那个甲基化问题时，召回里混进了 ``fluoride treatment``、
        ``FRTL-5 thyroid cells``、``TOS`` 这类与问题无关的实体，它们又被当成
        "锚点"喂进检索式与生成提示词，于是联网检索跑去查了水稻分蘖期，
        假说链条里也长出了 ``fluoride treatment → TOS`` 这种句子。

        返回值的键是**原样传入的名字**（大小写保持），值域 0~1；
        取不到向量（无 llm_factory / 建索引失败 / 名字不在图谱里）时记 ``-1.0``，
        调用方据此决定"不筛"而不是"判死"。
        """
        out: Dict[str, float] = {str(n): -1.0 for n in (names or [])}
        if not out:
            return out
        self._ensure_embeddings()
        if self._entity_embeddings is None or not self._entity_names_list:
            return out
        q_vec = self._get_query_embedding(query or "")
        if q_vec is None:
            return out
        try:
            index = {n.lower().strip(): i for i, n in enumerate(self._entity_names_list)}
            sims = np.dot(self._entity_embeddings, q_vec)
            for name in out:
                row = index.get(str(name).lower().strip())
                if row is not None:
                    out[name] = float(sims[row])
        except Exception as exc:  # noqa: BLE001 - 打分失败不该影响推理
            logger.debug("[KGInterface] 相关性打分失败: %s", exc)
        return out
