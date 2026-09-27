"""
sources.py — 外部生物医学知识图谱 / 本体数据源适配器

每个适配器只做两件事：
1. ``resolve(name)``  —— 把自由文本实体名解析为外部标准标识符
2. ``relation_evidence(head, relation, tail)`` —— 检索结构化关系证据

设计原则
--------
- **不做类型过滤**：外部图谱的节点/边 schema 与本地 12 类实体定义不同，
  按类型硬过滤会静默丢掉有效实体。所有搜索结果一律返回，按
  「名称完全匹配 + 类型提示匹配」打分排序。
- **优雅降级**：外部服务不可用或查询失败时返回空结果，绝不抛异常。
- 所有查询结果由核验智能体根据证据判断，适配器只负责把原始记录整理成可读形式。
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, quote

from .client import ExternalKGClient, get_shared_client
from .kg_schemas import endpoints_of, load_hetionet_schema, load_spoke_schema

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


# ======================================================================
# 通用数据结构
# ======================================================================

@dataclass
class ResolvedEntity:
    """实体在某个外部数据源中的标准标识符。"""

    source: str
    query_name: str
    identifier: str
    label: str = ""
    entity_kind: str = ""
    confidence: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


KIND_DISEASE = "disease"
KIND_DRUG = "drug"
KIND_GENE = "gene"
KIND_PROTEIN = "protein"
KIND_PATHWAY = "pathway"
KIND_ANATOMY = "anatomy"
KIND_OTHER = "other"


def _score_match(label: str, matched_kind: str, kind_hint: str, query_name: str) -> float:
    """统一的匹配度打分。

    基础分 0.3；名称完全匹配 +0.4；kind_hint 一致 +0.3；上限 0.95。
    不做任何过滤，让调用方按 confidence 排序自行决定取舍。
    """
    score = 0.3
    if label and label.strip().lower() == (query_name or "").strip().lower():
        score += 0.4
    if kind_hint and matched_kind and matched_kind == kind_hint:
        score += 0.3
    return min(0.95, score)


# ======================================================================
# 适配器基类
# ======================================================================

class BaseSource:
    """外部数据源适配器基类。"""

    name: str = "base"
    kind: str = "ontology"

    def __init__(self, client: Optional[ExternalKGClient] = None, enabled: bool = True):
        self.client = client or get_shared_client()
        self.enabled = enabled

    def available(self) -> bool:
        return self.enabled

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        return []

    def relation_evidence(
        self,
        head: str,
        relation: str,
        tail: str,
        head_kind: str = "",
        tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        return []

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip())


# ======================================================================
# 1. BioPortal — 本体映射 / 术语层级
# ======================================================================

class BioPortalSource(BaseSource):
    """
    BioPortal REST API。

    - ``resolve``：``/search`` 端点，返回标准本体 ID（UMLS/MeSH/DOID/CHEBI/GO...）
    - ``relation_evidence``：对层级型关系（is_a / part_of）查询
      ``/ontologies/{acronym}/classes/{id}/ancestors`` 判断包含关系。
    """

    name = "bioportal"
    kind = "ontology"
    BASE = "https://data.bioontology.org"

    # 按 kind_hint 圈定搜索时的本体范围（搜索范围，不是结果过滤）
    _KIND_TO_ONTOLOGIES = {
        KIND_DISEASE: "DOID,MONDO,EFO,MSH,SNOMEDCT",
        KIND_DRUG: "CHEBI,DRON,MSH,SNOMEDCT",
        KIND_GENE: "GO,PR,NCBITAXON",
        KIND_PROTEIN: "GO,PR,NCBITAXON",
        KIND_ANATOMY: "UBERON,FMA,MSH",
    }
    _DEFAULT_ONTOLOGIES = (
        "DOID,MONDO,EFO,MSH,SNOMEDCT,CHEBI,DRON,GO,PR,UBERON,FMA,NCBITAXON"
    )

    _ACRONYM_TO_KIND = {
        "DOID": KIND_DISEASE, "MONDO": KIND_DISEASE, "EFO": KIND_DISEASE,
        "MSH": KIND_OTHER, "SNOMEDCT": KIND_OTHER,
        "CHEBI": KIND_DRUG, "DRON": KIND_DRUG,
        "GO": KIND_PATHWAY, "PR": KIND_PROTEIN, "NCBITAXON": KIND_OTHER,
        "UBERON": KIND_ANATOMY, "FMA": KIND_ANATOMY,
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        client: Optional[ExternalKGClient] = None,
        enabled: bool = True,
        pagesize: int = 8,
    ):
        super().__init__(client, enabled)
        self.api_key = api_key or os.getenv("BIOPORTAL_API_KEY", "").strip()
        self.pagesize = pagesize
        if not self.api_key:
            logger.info("[BioPortal] 未配置 BIOPORTAL_API_KEY，该数据源停用")
            self.enabled = False

    def available(self) -> bool:
        return self.enabled and bool(self.api_key)

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        name = self._norm(name)
        if not name or not self.available():
            return []

        ontologies = self._KIND_TO_ONTOLOGIES.get(kind_hint, self._DEFAULT_ONTOLOGIES)
        data = self.client.get_json(
            self.name,
            f"{self.BASE}/search",
            params={
                "q": name,
                "apikey": self.api_key,
                "pagesize": self.pagesize,
                "ontologies": ontologies,
                "include": "prefLabel,synonym,definition",
            },
        )
        if not data:
            return []

        out: List[ResolvedEntity] = []
        for item in (data.get("collection") or [])[: self.pagesize]:
            pref = (item.get("prefLabel") or "").strip()
            if not pref:
                continue
            raw_id = item.get("@id", "")
            acronym = item.get("acronym") or self._acronym_from_id(raw_id)
            identifier = self._short_id(raw_id, acronym)
            if not identifier:
                continue

            kind = self._ACRONYM_TO_KIND.get(acronym, KIND_OTHER)
            confidence = _score_match(pref, kind, kind_hint, name)
            # 同义词命中额外提升
            for syn in (item.get("synonym") or []):
                if isinstance(syn, str) and syn.strip().lower() == name.lower():
                    confidence = min(0.95, confidence + 0.1)
                    break

            definition = item.get("definition")
            if isinstance(definition, list) and definition:
                definition = definition[0]
            definition = (definition or "")[:300]

            out.append(ResolvedEntity(
                source=self.name,
                query_name=name,
                identifier=identifier,
                label=pref,
                entity_kind=kind,
                confidence=confidence,
                extra={
                    "acronym": acronym,
                    "definition": definition,
                    "synonyms": (item.get("synonym") or [])[:5],
                },
            ))

        out.sort(key=lambda r: r.confidence, reverse=True)
        return out[:8]

    @staticmethod
    def _acronym_from_id(raw_id: str) -> str:
        if not raw_id:
            return ""
        parts = [p for p in raw_id.rstrip("/").split("/") if p]
        for marker in ("ontologies", "ontology"):
            if marker in parts:
                idx = parts.index(marker)
                if idx + 1 < len(parts):
                    cand = parts[idx + 1]
                    if cand.lower() not in ("classes", "search"):
                        return cand.upper()
        return ""

    @staticmethod
    def _short_id(raw_id: str, acronym: str) -> str:
        if not raw_id:
            return ""
        tail = unquote(raw_id.rstrip("/").split("/")[-1])
        if not tail:
            return ""
        if acronym:
            bare = tail.split(":")[-1] if ":" in tail else tail
            return f"{acronym}:{bare}"
        return tail

    _HIERARCHICAL = {
        "is_a", "subtype_of", "type_of", "part_of", "belongs_to",
        "isa", "subclass_of", "kind_of", "包含于", "属于",
    }

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        if not self.available():
            return []
        rel = (relation or "").strip().lower().replace(" ", "_")
        if rel not in self._HIERARCHICAL:
            return []

        head_hits = self.resolve(head, head_kind)
        tail_hits = self.resolve(tail, tail_kind)
        if not head_hits or not tail_hits:
            return []

        head_id = head_hits[0].identifier
        tail_id = tail_hits[0].identifier

        for hit in head_hits[:2]:
            acronym = hit.extra.get("acronym", "")
            bare = hit.identifier.split(":", 1)[-1]
            if not acronym:
                continue
            data = self.client.get_json(
                self.name,
                f"{self.BASE}/ontologies/{acronym}/classes/{bare}/ancestors",
                params={"apikey": self.api_key, "include": "prefLabel"},
            )
            if not data:
                continue
            for anc in data:
                anc_id = self._short_id(anc.get("@id", ""), anc.get("acronym") or acronym)
                if anc_id and anc_id.split(":", 1)[-1] == tail_id.split(":", 1)[-1]:
                    return [{
                        "source": self.name,
                        "type": "ontology_hierarchy",
                        "head_id": head_id,
                        "tail_id": tail_id,
                        "label": f"{head} is_a {tail} (ontology hierarchy)",
                        # 本体层级是事实性关系（祖先关系由接口直接给出），
                        # 原先附的 0.9 是我们自己编的分数，已删除。
                        "confidence": None,
                        "detail": {"acronym": acronym, "ancestor": anc_id,
                                   "edge_type": "is_a"},
                    }]
        return []


# ======================================================================
# 2. Open Targets — 药物–靶点–疾病
# ======================================================================

class OpenTargetsSource(BaseSource):
    """
    Open Targets Platform GraphQL API (v4)。

    - ``resolve``：``search`` 查询，覆盖 disease / drug / target
    - ``relation_evidence``：``drugAndClinicalCandidates`` 判断 drug→disease，
      ``associatedDiseases`` 判断 target→disease
    """

    name = "opentargets"
    kind = "interactions"
    URL = "https://api.platform.opentargets.org/api/v4/graphql"

    _OT_ENTITY_TO_KIND = {
        "disease": KIND_DISEASE,
        "drug": KIND_DRUG,
        "target": KIND_GENE,
    }

    def _gql(self, query: str, variables: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        body: Dict[str, Any] = {"query": query}
        if variables:
            body["variables"] = variables
        data = self.client.post_json(self.name, self.URL, json_body=body)
        if not data or data.get("errors"):
            return None
        return data.get("data")

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        name = self._norm(name)
        if not name or not self.available():
            return []

        # 搜索时按 kind_hint 缩小 API 范围；没传就查全部三类
        entities = ["disease", "drug", "target"]
        if kind_hint == KIND_DISEASE:
            entities = ["disease"]
        elif kind_hint == KIND_DRUG:
            entities = ["drug"]
        elif kind_hint in (KIND_GENE, KIND_PROTEIN):
            entities = ["target"]

        query = """
        query Search($q: String!, $entities: [String!]) {
          search(queryString: $q, entityNames: $entities, page: {index: 0, size: 10}) {
            hits { id name entity }
          }
        }
        """
        data = self._gql(query, {"q": name, "entities": entities})
        if not data:
            return []

        out: List[ResolvedEntity] = []
        for hit in (data.get("search", {}).get("hits") or []):
            label = (hit.get("name") or "").strip()
            ident = hit.get("id") or ""
            if not label or not ident:
                continue
            ot_entity = hit.get("entity", "")
            kind = self._OT_ENTITY_TO_KIND.get(ot_entity, KIND_OTHER)
            confidence = _score_match(label, kind, kind_hint, name)
            out.append(ResolvedEntity(
                source=self.name,
                query_name=name,
                identifier=ident,
                label=label,
                entity_kind=kind,
                confidence=confidence,
                extra={"ot_entity": ot_entity},
            ))

        out.sort(key=lambda r: r.confidence, reverse=True)
        return out[:8]

    def known_drugs_for_disease(self, disease_id: str) -> List[Dict[str, Any]]:
        query = """
        query KnownDrugs($id: String!) {
          disease(efoId: $id) {
            name
            drugAndClinicalCandidates {
              count
              rows { drug { id name } maxClinicalStage }
            }
          }
        }
        """
        data = self._gql(query, {"id": disease_id})
        if not data:
            return []
        disease = data.get("disease") or {}
        container = disease.get("drugAndClinicalCandidates") or {}
        rows = container.get("rows") or []
        return [
            {"drug": row.get("drug") or {}, "phase": row.get("maxClinicalStage"),
             "status": row.get("maxClinicalStage")}
            for row in rows
        ]

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        """按**实体类型**路由到 Open Targets 的对应查询，不按关系关键词路由。

        原先用一张自造的关系关键词表（treats/causes/associate）决定"该查药物–疾病
        还是基因–疾病"。那既不可靠（关键词没覆盖到的关系就查不到），也把我们的词表
        变成了判断依据。Open Targets 的 schema 本身只提供三类关系，而每类的端点类型
        是确定的（drug–disease、target–disease），所以按 resolve 出来的实体类型路由
        才是按 schema 路由；断言的关系词是否与返回的关系语义一致，交给核验智能体。
        """
        if not self.available():
            return []

        # 药物 → 疾病
        drug_hits = self.resolve(head, KIND_DRUG)
        disease_hits = self.resolve(tail, KIND_DISEASE)
        if drug_hits and disease_hits:
            drug_id, drug_name = drug_hits[0].identifier, drug_hits[0].label
            disease_id = disease_hits[0].identifier
            for row in self.known_drugs_for_disease(disease_id):
                drug = row.get("drug") or {}
                if self._same_drug(drug, drug_id, drug_name):
                    return [{
                        "source": self.name, "type": "known_indication",
                        "head_id": drug_id, "tail_id": disease_id,
                        "label": f"{drug_name} → {tail} (Open Targets known drug)",
                        # 不写自造置信度（原为 treats/assoc 两种情形各写 0.9 / 0.75）：
                        # 这是 Open Targets 的"已知适应证"记录，附带的临床阶段才是事实信息。
                        "confidence": None,
                        "detail": {"phase": row.get("phase"), "status": row.get("status"),
                                   "edge_type": "drug_treats_disease",
                                   "asserted_relation": relation or ""},
                    }]

        # 疾病 → 药物（反向）
        disease_hits2 = self.resolve(head, KIND_DISEASE)
        drug_hits2 = self.resolve(tail, KIND_DRUG)
        if disease_hits2 and drug_hits2:
            disease_id = disease_hits2[0].identifier
            drug_id, drug_name = drug_hits2[0].identifier, drug_hits2[0].label
            for row in self.known_drugs_for_disease(disease_id):
                drug = row.get("drug") or {}
                if self._same_drug(drug, drug_id, drug_name):
                    return [{
                        "source": self.name, "type": "known_indication",
                        "head_id": disease_id, "tail_id": drug_id,
                        "label": f"{tail} ← {head} (Open Targets known drug)",
                        "confidence": None,
                        "detail": {"phase": row.get("phase"), "status": row.get("status"),
                                   "edge_type": "drug_treats_disease",
                                   "asserted_relation": relation or ""},
                    }]

        # 基因 → 疾病（同样按实体类型路由，不按关系关键词）
        gene_hits = self.resolve(head, KIND_GENE)
        dis_hits = self.resolve(tail, KIND_DISEASE)
        if gene_hits and dis_hits:
            query = """
            query Assoc($ensembl: String!, $efo: String!) {
              target(ensemblId: $ensembl) {
                approvedSymbol
                associatedDiseases(Bs: [String!], page: {index: 0, size: 50}) {
                  rows { disease { id name } score }
                }
              }
            }
            """
            data = self._gql(query, {
                "ensembl": gene_hits[0].identifier,
                "efo": dis_hits[0].identifier,
            })
            if data:
                rows = (((data.get("target") or {}).get("associatedDiseases") or {}).get("rows")) or []
                for row in rows:
                    dis = row.get("disease") or {}
                    if (dis.get("id") or "").upper() == dis_hits[0].identifier.upper():
                        score = float(row.get("score") or 0)
                        return [{
                            "source": self.name,
                            "type": "target_disease_association",
                            "head_id": gene_hits[0].identifier,
                            "tail_id": dis_hits[0].identifier,
                            "label": f"{head} is significantly associated with {tail} in Open Targets (score={score:.3f})",
                            # 只报 Open Targets 自己的 score（原样），
                            # 不再做 min(0.85, 0.40+score) 这种自造线性映射。
                            "confidence": None,
                            "detail": {"score": score,
                                       "edge_type": "target_disease_association",
                                       "asserted_relation": relation or ""},
                        }]
        return []

    @staticmethod
    def _same_drug(drug: Dict[str, Any], target_id: str, target_name: str) -> bool:
        if not drug:
            return False
        drug_id = (drug.get("id") or "").upper()
        drug_name = (drug.get("name") or "").strip().lower()
        return (
            drug_id == target_id.upper()
            or drug_name == target_name.strip().lower()
            or target_name.strip().lower() in drug_name
        )


# ======================================================================
# 3. DGIdb — 药物–基因相互作用
# ======================================================================

class DGIdbSource(BaseSource):
    """DGIdb GraphQL API：药物–基因相互作用（含相互作用类型）。"""

    name = "dgidb"
    kind = "interactions"
    URL = "https://dgidb.org/api/graphql"

    def _gql(self, query: str) -> Optional[Dict[str, Any]]:
        data = self.client.post_json(self.name, self.URL, json_body={"query": query})
        if not data or data.get("errors"):
            return None
        return data.get("data")

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        name = self._norm(name)
        if not name or not self.available():
            return []

        safe = name.replace('"', "").replace("\\", "")
        out: List[ResolvedEntity] = []

        # 药物查询
        data = self._gql('{ drugs(names: ["%s"]) { nodes { name conceptId } } }' % safe)
        if data:
            for node in ((data.get("drugs") or {}).get("nodes") or []):
                label = (node.get("name") or "").strip()
                if not label:
                    continue
                out.append(ResolvedEntity(
                    source=self.name,
                    query_name=name,
                    identifier=node.get("conceptId") or label,
                    label=label,
                    entity_kind=KIND_DRUG,
                    confidence=_score_match(label, KIND_DRUG, kind_hint, name),
                ))

        # 基因查询
        data = self._gql('{ genes(names: ["%s"]) { nodes { name } } }' % safe)
        if data:
            for node in ((data.get("genes") or {}).get("nodes") or []):
                label = (node.get("name") or "").strip()
                if not label:
                    continue
                out.append(ResolvedEntity(
                    source=self.name,
                    query_name=name,
                    identifier=label,
                    label=label,
                    entity_kind=KIND_GENE,
                    confidence=_score_match(label, KIND_GENE, kind_hint, name),
                ))

        out.sort(key=lambda r: r.confidence, reverse=True)
        return out[:8]

    def interactions_for_drug(self, drug_name: str, limit: int = 200) -> List[Dict[str, Any]]:
        """取某药的基因交互记录。

        字段集与 DGIdb 的 schema 对齐（GraphQL introspection 确认
        ``InteractionClaimType`` 有 ``type`` / ``directionality`` / ``definition``）：
        以前只取 ``type``，directionality 明明由对方提供却被丢掉，
        然后我们用自己的关键词表去猜方向 —— 现在直接取对方的字段。
        """
        safe = drug_name.replace('"', "").replace("\\", "")
        query = """
        { drugs(names: ["%s"]) { nodes { name conceptId
            interactions { gene { name }
              interactionTypes { type directionality definition } } } } }
        """ % safe
        data = self._gql(query)
        if not data:
            return []
        out: List[Dict[str, Any]] = []
        for node in ((data.get("drugs") or {}).get("nodes") or []):
            for inter in (node.get("interactions") or []):
                gene = (inter.get("gene") or {}).get("name")
                if not gene:
                    continue
                claims = [t for t in (inter.get("interactionTypes") or []) if t.get("type")]
                out.append({
                    "drug": node.get("name"),
                    "drug_id": node.get("conceptId"),
                    "gene": gene,
                    "types": [t.get("type") for t in claims],
                    "directionalities": [t.get("directionality") for t in claims
                                          if t.get("directionality")],
                    "definitions": [t.get("definition") for t in claims
                                    if t.get("definition")],
                })
                if len(out) >= limit:
                    return out
        return out

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        if not self.available():
            return []

        pair = None
        for drug_name, gene_name in ((head, tail), (tail, head)):
            inter = self.interactions_for_drug(drug_name)
            if not inter:
                continue
            for item in inter:
                if item["gene"].strip().lower() == gene_name.strip().lower():
                    pair = item
                    break
            if pair:
                break
        if not pair:
            return []

        types = " / ".join(pair.get("types") or []) or "interaction"
        directions = [str(d) for d in (pair.get("directionalities") or []) if d]
        definitions = [str(x) for x in (pair.get("definitions") or []) if x]

        return [{
            "source": self.name,
            "type": "drug_gene_interaction",
            "head_id": pair.get("drug_id"),
            "tail_id": pair.get("gene"),
            "label": (f"{pair.get('drug')} —[{types}"
                      + (f" / {', '.join(directions)}" if directions else "")
                      + f"]→ {pair.get('gene')} (DGIdb)"),
            # 不给置信度：DGIdb 只提供交互类型词与它自己的 directionality 枚举。
            # 断言里的关系词与这些类型是否语义一致，由核验智能体判断 ——
            # 以前我们用一张自造关键词表判"方向对齐"并折算成 0.90/0.60/0.65，
            # 那既不是 DGIdb 的结论，也不是任何校准过的分数。
            "confidence": None,
            "detail": {
                "interaction_types": pair.get("types") or [],
                # DGIdb 自带的字段（introspection 确认 InteractionClaimType 有
                # type / directionality / definition）
                "directionality": directions,
                "type_definitions": definitions,
                "asserted_relation": relation or "",
            },
        }]


# ======================================================================
# 4. STRING — 蛋白功能关联
# ======================================================================

class STRINGSource(BaseSource):
    """STRING DB：蛋白–蛋白功能关联（含 combined score）。"""

    name = "string"
    kind = "interactions"
    URL = "https://string-db.org/api/json"

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        name = self._norm(name)
        if not name or not self.available():
            return []

        data = self.client.get_json(
            self.name,
            f"{self.URL}/get_string_ids",
            params={"identifiers": name, "species": 9606, "limit": 5},
        )
        out: List[ResolvedEntity] = []
        if isinstance(data, list):
            for item in data:
                pref = (item.get("preferredName") or "").strip()
                sid = item.get("stringId") or ""
                if not pref:
                    continue
                out.append(ResolvedEntity(
                    source=self.name,
                    query_name=name,
                    identifier=sid.split(".")[-1] if sid else pref,
                    label=pref,
                    entity_kind=KIND_PROTEIN,
                    confidence=_score_match(pref, KIND_PROTEIN, kind_hint, name),
                    extra={
                        "string_id": sid,
                        "annotation": (item.get("annotation") or "")[:200],
                    },
                ))
        out.sort(key=lambda r: r.confidence, reverse=True)
        return out[:5]

    def _partners(self, identifier: str, limit: int = 50) -> List[Dict[str, Any]]:
        data = self.client.get_json(
            self.name,
            f"{self.URL}/interaction_partners",
            params={"identifiers": identifier, "species": 9606, "limit": limit},
        )
        return data if isinstance(data, list) else []

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        if not self.available():
            return []

        head_hits = self.resolve(head, KIND_PROTEIN)
        tail_hits = self.resolve(tail, KIND_PROTEIN)
        if not head_hits or not tail_hits:
            return []

        head_symbol = head_hits[0].label.upper()
        tail_symbol = tail_hits[0].label.upper()

        for partners in (self._partners(head_hits[0].label),
                         self._partners(tail_hits[0].label)):
            for p in partners or []:
                a = (p.get("preferredName_A") or "").upper()
                b = (p.get("preferredName_B") or "").upper()
                if {a, b} == {head_symbol, tail_symbol}:
                    score = float(p.get("score") or 0.0)
                    return [{
                        "source": self.name,
                        "type": "protein_association",
                        "head_id": head_hits[0].identifier,
                        "tail_id": tail_hits[0].identifier,
                        "label": f"{head_symbol} – {tail_symbol} STRING functional association (score={score:.3f})",
                        # 只报告 STRING 自己的 combined_score（原样），
                        # 不再按 0.7/0.4 分档折算成我们自造的 0.85/0.65/0.4。
                        "confidence": None,
                        "detail": {"combined_score": score,
                                   "edge_type": "functional_association",
                                   "directed": False},
                    }]
        return []


# ======================================================================
# 5. Europe PMC — 独立文献层证据
# ======================================================================

class EuropePMCSource(BaseSource):
    """Europe PMC REST API：两实体在同一文献中的共现。"""

    name = "europepmc"
    kind = "literature"
    URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        if not self.available():
            return []

        head, tail = self._norm(head), self._norm(tail)
        if not head or not tail:
            return []

        query = '"%s" AND "%s"' % (head.replace('"', ""), tail.replace('"', ""))
        data = self.client.get_json(
            self.name,
            self.URL,
            params={"query": query, "format": "json",
                    "pageSize": 1, "resultType": "idlist"},
        )
        if not data:
            return []

        hits = int(data.get("hitCount") or 0)
        if hits <= 0:
            return []

        return [{
            "source": self.name,
            "type": "literature_cooccurrence",
            "head_id": head,
            "tail_id": tail,
            "label": f"\"{head}\" and \"{tail}\" co-occur in {hits} Europe PMC documents",
            # 只报原始篇数。原先按 100/30/10/3/1 分档折算成 0.80~0.35 的置信度 ——
            # 那是我们自造的映射，共现篇数根本不是"关系成立的置信度"。
            "confidence": None,
            "detail": {"hit_count": hits, "query": query,
                       "note": "co-occurrence only means the two concepts were discussed together; it does not prove the relation holds"},
        }]


# ======================================================================
# 6. Hetionet — 通过 Neo4j REST 端点连接
# ======================================================================

class HetionetSource(BaseSource):
    """Hetionet：通过 Neo4j HTTP 事务端点连接。"""

    name = "hetionet"
    kind = "external_kg"
    DEFAULT_URL = "https://neo4j.het.io/db/data/transaction/commit"

    # 查询时尝试的节点标签（不再按 kind_hint 过滤到某一标签）
    _ALL_LABELS = ("Gene", "Protein", "Compound", "Disease", "Anatomy",
                   "Pathway", "Symptom", "SideEffect", "PharmacologicClass")
    _LABEL_TO_KIND = {
        "Gene": KIND_GENE,
        "Protein": KIND_PROTEIN,
        "Compound": KIND_DRUG,
        "Disease": KIND_DISEASE,
        "Anatomy": KIND_ANATOMY,
        "Pathway": KIND_PATHWAY,
        "Symptom": KIND_OTHER,
        "SideEffect": KIND_OTHER,
        "PharmacologicClass": KIND_DRUG,
    }

    def __init__(self, endpoint: Optional[str] = None,
                 client: Optional[ExternalKGClient] = None,
                 enabled: bool = True):
        super().__init__(client, enabled)
        self.endpoint = (
            endpoint or os.getenv("EXTERNAL_KG_NEO4J_URL", "") or self.DEFAULT_URL
        ).strip()

    def _cypher(self, statement: str,
                parameters: Optional[Dict[str, Any]] = None
                ) -> Optional[List[Dict[str, Any]]]:
        body = {"statements": [{"statement": statement, "parameters": parameters or {}}]}
        data = self.client.post_json(self.name, self.endpoint, json_body=body)
        if not data or data.get("errors"):
            return None
        try:
            return data["results"][0]["data"]
        except Exception:
            return None

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        name = self._norm(name)
        if not name or not self.available():
            return []

        out: List[ResolvedEntity] = []
        seen: set = set()
        for label in self._ALL_LABELS:
            rows = self._cypher(
                f"MATCH (n:{label}) WHERE toLower(n.name) = toLower($name) "
                f"RETURN n.name AS name, n.identifier AS identifier LIMIT 3",
                {"name": name},
            )
            if not rows:
                continue
            kind = self._LABEL_TO_KIND.get(label, KIND_OTHER)
            for item in rows:
                row = item.get("row") or []
                if len(row) < 1 or not row[0]:
                    continue
                label_name = str(row[0])
                ident = str(row[1]) if len(row) > 1 and row[1] else label_name
                key = (label_name.lower(), label)
                if key in seen:
                    continue
                seen.add(key)
                out.append(ResolvedEntity(
                    source=self.name,
                    query_name=name,
                    identifier=ident,
                    label=label_name,
                    entity_kind=kind,
                    confidence=_score_match(label_name, kind, kind_hint, name),
                    extra={"hetionet_label": label},
                ))

        out.sort(key=lambda r: r.confidence, reverse=True)
        return out[:8]

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        """有向查询 + 边类型校验，**不附任何自造置信度**。

        原先写成 ``MATCH (a)-[e]-(b)``：无向匹配意味着断言"甲抑制乙"可以命中
        反方向的边；而且返回时直接在证据上盖一个 0.75 的置信度。
        现在分两次有向查询，把方向写进证据文本（``A --[UPREGULATES_CuG]--> B``
        与 ``A <--[DOWNREGULATES_CdG]-- B`` 是两回事），并校验边类型属于
        Hetionet schema（未知类型丢弃并记日志）。
        """
        if not self.available():
            return []

        head, tail = self._norm(head), self._norm(tail)
        if not head or not tail:
            return []

        schema = self._schema()
        out: List[Dict[str, Any]] = []
        seen: set = set()
        # (Cypher 方向, 证据文本箭头, 方向标签)
        probes = (
            ("(a)-[e]->(b)", "-->", "head→tail"),
            ("(a)<-[e]-(b)", "<--", "tail→head"),
        )
        for pattern, arrow, dir_label in probes:
            rows = self._cypher(
                f"MATCH {pattern} "
                "WHERE toLower(a.name) = toLower($h) AND toLower(b.name) = toLower($t) "
                "RETURN type(e) AS rel, labels(a) AS la, labels(b) AS lb LIMIT 10",
                {"h": head, "t": tail},
            )
            for item in rows or []:
                rel_type = str((item.get("row") or [""])[0] or "")
                if not rel_type or (rel_type, dir_label) in seen:
                    continue
                if schema.exhaustive and not schema.has_edge_type(rel_type):
                    logger.warning("[Hetionet] 边类型 %r 不在 schema 清单内，丢弃该条证据",
                                   rel_type)
                    continue
                seen.add((rel_type, dir_label))
                labels = (item.get("row") or [None, [], []])[1:]
                declared = endpoints_of(rel_type)
                label_text = (f"{head} --[{rel_type}]--> {tail}" if arrow == "-->"
                              else f"{head} <--[{rel_type}]-- {tail}")
                out.append({
                    "source": self.name,
                    "type": "hetionet_edge",
                    "head_id": head,
                    "tail_id": tail,
                    "label": f"{label_text} (Hetionet)",
                    # 不写自造置信度：Hetionet 不提供边的置信分数。
                    # 证据是否支持断言，交由核验智能体依据类型名与方向判断。
                    "confidence": None,
                    "detail": {
                        "rel_type": rel_type,
                        "direction": dir_label,
                        "labels": labels,
                        "schema_endpoints": list(declared) if declared else None,
                    },
                })
        return out[:5]

    def _schema(self):
        """运行时枚举 schema（带缓存），失败回落快照。"""
        if getattr(self, "_schema_cache", None) is None:
            self._schema_cache = load_hetionet_schema(self.client, self._cypher)
        return self._schema_cache

    def shared_neighbors(self, a: str, b: str, limit: int = 20) -> List[str]:
        safe_limit = max(1, min(int(limit), 200))
        rows = self._cypher(
            "MATCH (x)-[]-(n)-[]-(y) "
            "WHERE toLower(x.name) = toLower($a) AND toLower(y.name) = toLower($b) "
            f"RETURN DISTINCT n.name AS name LIMIT {safe_limit}",
            {"a": a, "b": b},
        )
        if not rows:
            return []
        return [str(r["row"][0]) for r in rows if r["row"]]


# ======================================================================
# 7. SPOKE — UCSF 精准医学知识图谱
# ======================================================================

class SPOKESource(BaseSource):
    """
    SPOKE (Scalable Precision Medicine Open Knowledge Engine)。

    官方 REST API：https://spoke.rbvi.ucsf.edu/api/v1/

    已验证端点：
    - ``/search/{type}/{query}``               —— 全文搜索（跨类型）
    - ``/neighborhood/{type}/name/{value}``    —— 节点邻居图
    - ``/node/{type}/{attr}/{value}``          —— 节点详情
    - ``/types``                               —— 类型清单

    返回格式为 Cytoscape.js 风格：
      节点: {"data": {"id": int, "neo4j_type": str, "properties": {...}}}
      边:   {"data": {"id": int, "source": int, "target": int, "neo4j_type": str}}
    """

    name = "spoke"
    kind = "external_kg"
    BASE = "https://spoke.rbvi.ucsf.edu/api/v1"

    _KIND_TO_NODE_TYPE = {
        KIND_GENE: "Gene",
        KIND_PROTEIN: "Protein",
        KIND_DRUG: "Compound",
        KIND_DISEASE: "Disease",
        KIND_PATHWAY: "Pathway",
        KIND_ANATOMY: "Anatomy",
    }
    _NODE_TYPE_TO_KIND = {
        "Gene": KIND_GENE,
        "Protein": KIND_PROTEIN,
        "Compound": KIND_DRUG,
        "Disease": KIND_DISEASE,
        "Pathway": KIND_PATHWAY,
        "Anatomy": KIND_ANATOMY,
        "BiologicalProcess": KIND_PATHWAY,
        "MolecularFunction": KIND_PATHWAY,
        "CellularComponent": KIND_OTHER,
        "Symptom": KIND_OTHER,
        "SideEffect": KIND_OTHER,
        "PharmacologicClass": KIND_DRUG,
        "Food": KIND_OTHER,
        "DietarySupplement": KIND_DRUG,
    }

    # 默认搜索时尝试的节点类型
    _DEFAULT_SEARCH_TYPES = ("Gene", "Protein", "Compound", "Disease",
                             "Pathway", "Anatomy", "Symptom", "SideEffect",
                             "BiologicalProcess", "CellularComponent")

    def _search(self, node_type: str, query: str) -> List[Dict[str, Any]]:
        """GET /search/{type}/{query}"""
        url = f"{self.BASE}/search/{quote(node_type)}/{quote(query)}"
        data = self.client.get_json(self.name, url)
        return data if isinstance(data, list) else []

    def _get_neighborhood(
        self, node_type: str, attribute: str, value: str, depth: int = 1
    ) -> Optional[List[Dict[str, Any]]]:
        """GET /neighborhood/{type}/{attr}/{value}"""
        url = (f"{self.BASE}/neighborhood/"
               f"{quote(node_type)}/{quote(attribute)}/{quote(value)}")
        data = self.client.get_json(self.name, url, params={"depth": depth})
        return data if isinstance(data, list) else None

    @staticmethod
    def _split_graph(items: List[Dict[str, Any]]
                     ) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
        """把 SPOKE 返回的混合列表拆成 (节点字典 by id, 边列表)。"""
        nodes: Dict[int, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []
        for item in items or []:
            d = item.get("data", item) if isinstance(item, dict) else {}
            if "source" in d and "target" in d:
                edges.append(d)
            else:
                nid = d.get("id")
                if isinstance(nid, int):
                    nodes[nid] = d
        return nodes, edges

    @staticmethod
    def _node_name(node: Optional[Dict[str, Any]]) -> str:
        if not node:
            return ""
        props = node.get("properties") or {}
        return str(props.get("name") or props.get("prefLabel") or "").strip()

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        name = self._norm(name)
        if not name or not self.available():
            return []

        # kind_hint 只影响搜索顺序，不限制结果
        if kind_hint and kind_hint in self._KIND_TO_NODE_TYPE:
            primary = self._KIND_TO_NODE_TYPE[kind_hint]
            search_types = (primary,) + tuple(
                t for t in self._DEFAULT_SEARCH_TYPES if t != primary
            )
        else:
            search_types = self._DEFAULT_SEARCH_TYPES

        out: List[ResolvedEntity] = []
        seen: set = set()

        for ntype in search_types:
            try:
                hits = self._search(ntype, name)
            except Exception as exc:
                logger.debug("[SPOKE] search %s/%s 失败: %s", ntype, name, exc)
                continue

            for item in hits[:8]:
                label = (item.get("name") or "").strip()
                if not label:
                    continue
                returned_type = item.get("node_type") or ntype
                key = (label.lower(), returned_type)
                if key in seen:
                    continue
                seen.add(key)

                kind = self._NODE_TYPE_TO_KIND.get(returned_type, KIND_OTHER)
                confidence = _score_match(label, kind, kind_hint, name)

                out.append(ResolvedEntity(
                    source=self.name,
                    query_name=name,
                    identifier=str(item.get("identifier") or ""),
                    label=label,
                    entity_kind=kind,
                    confidence=confidence,
                    extra={
                        "spoke_node_type": returned_type,
                        "search_score": item.get("score"),
                        "description": (item.get("description") or "")[:200],
                    },
                ))

        out.sort(key=lambda r: r.confidence, reverse=True)
        return out[:10]

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        """有向判定 + 边类型校验，**不附自造置信度**（原先写死 0.8）。

        SPOKE 的边记录带 ``source``/``target`` 节点 id，可以确定"谁指向谁"：
        以前只判"尾实体是不是两端之一"，等于把方向丢掉。现在按 id 判定方向，
        证据文本写成显式箭头，并校验边类型在 SPOKE 自身的 ``/types`` 清单里。
        """
        if not self.available():
            return []

        head, tail = self._norm(head), self._norm(tail)
        if not head or not tail:
            return []

        head_hits = self.resolve(head, head_kind)
        if not head_hits:
            return []
        head_hit = head_hits[0]
        ntype = head_hit.extra.get("spoke_node_type", "Gene")

        try:
            neighborhood = self._get_neighborhood(ntype, "name", head_hit.label, depth=1)
        except Exception as exc:
            logger.debug("[SPOKE] neighborhood %s/%s 失败: %s", ntype, head_hit.label, exc)
            return []
        if not neighborhood:
            return []

        nodes, edges = self._split_graph(neighborhood)
        tail_lower = tail.lower()
        head_id = head_hit.identifier
        schema = self._schema()

        out: List[Dict[str, Any]] = []
        seen_rel: set = set()
        for e in edges:
            src = nodes.get(e.get("source"))
            tgt = nodes.get(e.get("target"))
            src_name = self._node_name(src).lower()
            tgt_name = self._node_name(tgt).lower()
            # 只有当 head 是 source、tail 是 target（或反之）时这条边才与断言相关；
            # 两种情形方向不同，证据文本必须分开写。
            if src_name == head.lower() and tgt_name == tail_lower:
                direction = "head→tail"
                arrow_text = f"{head} --[{{rel}}]--> {tail}"
            elif src_name == tail_lower and tgt_name == head.lower():
                direction = "tail→head"
                arrow_text = f"{head} <--[{{rel}}]-- {tail}"
            else:
                continue
            rel_type = str(e.get("neo4j_type") or e.get("name") or "unknown")
            if (rel_type, direction) in seen_rel:
                continue
            if schema.exhaustive and not schema.has_edge_type(rel_type):
                logger.warning("[SPOKE] 边类型 %r 不在 schema 清单内，丢弃该条证据", rel_type)
                continue
            seen_rel.add((rel_type, direction))
            out.append({
                "source": self.name,
                "type": "spoke_edge",
                "head_id": head_id,
                "tail_id": tail,
                "label": arrow_text.format(rel=rel_type) + " (SPOKE)",
                "confidence": None,   # SPOKE 不提供边置信分数，不代它编一个
                "detail": {
                    "rel_type": rel_type,
                    "direction": direction,
                    "spoke_node_type": ntype,
                    "schema_endpoints": list(endpoints_of(rel_type) or []) or None,
                },
            })
        return out[:5]

    def _schema(self):
        """运行时枚举 schema（带缓存），失败回落快照。"""
        if getattr(self, "_schema_cache", None) is None:
            self._schema_cache = load_spoke_schema(self.client)
        return self._schema_cache

    def shared_neighbors(self, a: str, b: str, limit: int = 10) -> List[str]:
        """超边核验时用的结构证据：两个实体在 SPOKE 中的共同邻居。"""
        a_hits = self.resolve(a)
        if not a_hits:
            return []
        a_hit = a_hits[0]
        a_ntype = a_hit.extra.get("spoke_node_type", "Gene")

        try:
            a_nb = self._get_neighborhood(a_ntype, "name", a_hit.label, depth=1)
        except Exception:
            return []
        if not a_nb:
            return []
        a_nodes, a_edges = self._split_graph(a_nb)

        a_lower = a.lower()
        a_neighbors: Dict[str, str] = {}
        for e in a_edges:
            for nid in (e.get("source"), e.get("target")):
                nm = self._node_name(a_nodes.get(nid))
                if nm and nm.lower() != a_lower:
                    a_neighbors.setdefault(nm.lower(), nm)

        if not a_neighbors:
            return []

        b_hits = self.resolve(b)
        if not b_hits:
            return list(a_neighbors.values())[:limit]
        b_hit = b_hits[0]
        b_ntype = b_hit.extra.get("spoke_node_type", "Gene")

        try:
            b_nb = self._get_neighborhood(b_ntype, "name", b_hit.label, depth=1)
        except Exception:
            return list(a_neighbors.values())[:limit]
        if not b_nb:
            return list(a_neighbors.values())[:limit]
        b_nodes, b_edges = self._split_graph(b_nb)

        b_lower = b.lower()
        b_set: set = set()
        for e in b_edges:
            for nid in (e.get("source"), e.get("target")):
                nm = self._node_name(b_nodes.get(nid))
                if nm and nm.lower() != b_lower:
                    b_set.add(nm.lower())

        shared = [orig for key, orig in a_neighbors.items() if key in b_set]
        return shared[:limit]


# ======================================================================
# 8. Monarch Initiative — 基因–疾病–表型
# ======================================================================

class MonarchSource(BaseSource):
    """
    Monarch Initiative v3 API。

    - ``/search``       —— 按名称搜索实体
    - ``/entity/{id}``  —— 实体详情
    - ``/association``  —— 关联查询（需指定 category）
    """

    name = "monarch"
    kind = "external_kg"
    BASE = "https://api-v3.monarchinitiative.org/v3/api"

    _CATEGORY_TO_KIND = {
        "biolink:Gene": KIND_GENE,
        "biolink:Protein": KIND_PROTEIN,
        "biolink:Disease": KIND_DISEASE,
        "biolink:PhenotypicFeature": KIND_OTHER,
        "biolink:ChemicalEntity": KIND_DRUG,
        "biolink:Pathway": KIND_PATHWAY,
        "biolink:AnatomicalEntity": KIND_ANATOMY,
    }

    def resolve(self, name: str, kind_hint: str = "") -> List[ResolvedEntity]:
        name = self._norm(name)
        if not name or not self.available():
            return []

        data = self.client.get_json(
            self.name,
            f"{self.BASE}/search",
            params={"q": name, "limit": 10},
        )
        if not data or not isinstance(data, dict):
            return []

        out: List[ResolvedEntity] = []
        for item in (data.get("items") or [])[:10]:
            label = (item.get("name") or "").strip()
            ident = item.get("id") or ""
            if not label or not ident:
                continue
            category = item.get("category") or ""
            kind = self._CATEGORY_TO_KIND.get(category, KIND_OTHER)
            confidence = _score_match(label, kind, kind_hint, name)

            out.append(ResolvedEntity(
                source=self.name,
                query_name=name,
                identifier=ident,
                label=label,
                entity_kind=kind,
                confidence=confidence,
                extra={
                    "category": category,
                    "xref": (item.get("xref") or [])[:3],
                    "synonyms": (item.get("synonym") or [])[:3],
                },
            ))

        out.sort(key=lambda r: r.confidence, reverse=True)
        return out[:8]

    def relation_evidence(
        self, head: str, relation: str, tail: str,
        head_kind: str = "", tail_kind: str = "",
    ) -> List[Dict[str, Any]]:
        if not self.available():
            return []

        head, tail = self._norm(head), self._norm(tail)
        if not head or not tail:
            return []

        head_hits = self.resolve(head, KIND_GENE)
        tail_hits = self.resolve(tail, KIND_DISEASE)
        if not head_hits or not tail_hits:
            return []

        gene_id = head_hits[0].identifier
        disease_id = tail_hits[0].identifier

        try:
            data = self.client.get_json(
                self.name,
                f"{self.BASE}/association",
                params={
                    "subject": gene_id,
                    "object": disease_id,
                    "category": "biolink:CausalGeneToDiseaseAssociation",
                    "limit": 5,
                },
            )
        except Exception as exc:
            logger.debug("[Monarch] association 查询失败: %s", exc)
            return []

        if not data:
            return []
        items = data.get("items") or []
        if not items:
            return []

        first = items[0]
        return [{
            "source": self.name,
            "type": "gene_disease_association",
            "head_id": gene_id,
            "tail_id": disease_id,
            "label": (f"{head} is associated with {tail} in Monarch "
                      f"(predicate={first.get('predicate', '')})"),
            # 不写自造置信度（原为 0.8）：Monarch 给的是 Biolink 标准谓词，
            # 谓词本身就说明了关系类型，语义是否与断言一致交由核验智能体判断。
            "confidence": None,
            "detail": {
                "predicate": first.get("predicate"),
                "primary_knowledge_source": first.get("primary_knowledge_source"),
                "publications": (first.get("publications") or [])[:3],
                "edge_type": first.get("predicate"),
                "asserted_relation": relation or "",
            },
        }]

    def shared_neighbors(self, a: str, b: str, limit: int = 10) -> List[str]:
        return []


# ======================================================================
# 注册表
# ======================================================================

DEFAULT_SOURCE_CLASSES = (
    BioPortalSource,
    OpenTargetsSource,
    DGIdbSource,
    STRINGSource,
    EuropePMCSource,
    HetionetSource,     # Hetionet
    SPOKESource,        # UCSF SPOKE
    MonarchSource,      # Monarch Initiative
)


def build_default_sources(client: Optional[ExternalKGClient] = None) -> List[BaseSource]:
    """构建默认数据源集合；构造失败的数据源被跳过而不中断流程。"""
    sources: List[BaseSource] = []
    for cls in DEFAULT_SOURCE_CLASSES:
        try:
            src = cls(client=client)
            sources.append(src)
        except Exception as exc:
            logger.warning("数据源 %s 初始化失败: %s", cls.__name__, exc)
    return sources


__all__ = [
    "ResolvedEntity", "BaseSource",
    "BioPortalSource", "OpenTargetsSource", "DGIdbSource",
    "STRINGSource", "EuropePMCSource", "HetionetSource",
    "SPOKESource", "MonarchSource", "build_default_sources",
    "KIND_DISEASE", "KIND_DRUG", "KIND_GENE", "KIND_PROTEIN",
    "KIND_PATHWAY", "KIND_ANATOMY", "KIND_OTHER",
]