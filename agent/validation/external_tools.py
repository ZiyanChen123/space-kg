"""
external_tools.py — 外部核验智能体的工具集

为「外部断言核验智能体」提供可调用工具。每个工具都调用真实的外部生物医学
知识库 / 本体 / 文献库，并把原始记录整理成**可读的证据文本**交给 ReAct 智能体；
**工具本身不做「支持 / 不支持」的判定**，判定由智能体根据证据作出。

设计要点
--------
- 所有工具**永不抛异常**：失败时返回可读的错误说明，ReAct 循环可继续推理。
- 超边工具**不拆对**：它查询的是「该超边整体能否在外部知识体系中被理解与支持」。
- 泛化图谱查询不依赖任何具体后端：统一走 ``relation_evidence`` /
  ``shared_neighbors`` 接口，因此 SPOKE（REST）和 Hetionet（Neo4j）都能参与。
"""

from __future__ import annotations

import json
import logging
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.tools import StructuredTool

from .client import get_shared_client
from .kg_schemas import schema_hint
from .protocol import DEFAULT_ENABLE_WEB_SEARCH
from .tool_protocol import clip_text
from .sources import (
    KIND_ANATOMY,
    KIND_DISEASE,
    KIND_DRUG,
    KIND_GENE,
    KIND_OTHER,
    KIND_PATHWAY,
    KIND_PROTEIN,
    BaseSource,
    build_default_sources,
)

logger = logging.getLogger(__name__)

MAX_EVIDENCE_CHARS = 3500

#: 检索式简化时保留的停用词（这些词在 Europe PMC 里几乎不贡献区分度，
#: 却是"检索不到"的常见原因：词一多就被当成全 AND 匹配）。
_QUERY_STOPWORDS = frozenset({
    "the", "of", "in", "and", "on", "for", "with", "during", "after",
    "effect", "effects", "role", "study", "analysis",
})


def _simplify_query(query: str) -> str:
    """把检索式降级成 Europe PMC 更容易命中的形态。

    去掉引号/括号/连字符等标点（``5-methylcytosine`` → ``5 methylcytosine``）、
    丢掉常见停用词、最多保留前 4 个实词。返回空串表示无法简化。
    """
    cleaned = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in query or "")
    words = [w for w in cleaned.split() if w]
    kept = [w for w in words if w.lower() not in _QUERY_STOPWORDS]
    kept = kept or words
    return " ".join(kept[:4])


def infer_kind(entity_type: str) -> str:
    t = (entity_type or "").upper()
    mapping = {
        "DISEASE": KIND_DISEASE,
        "PHENOTYPE": KIND_DISEASE,
        "CHEMICAL_OR_DRUG": KIND_DRUG,
        "GENE": KIND_GENE,
        "PROTEIN": KIND_PROTEIN,
        "BIOLOGICAL_PROCESS": KIND_PATHWAY,
        "ANATOMY": KIND_ANATOMY,
    }
    return mapping.get(t, KIND_OTHER)


#: 证据文本截断。唯一实现在 ``tool_protocol.clip_text``，这里只绑定外部侧
#: 的默认长度（内部侧是 1800），因此两侧行为仍与重构前逐字一致。
_clip = partial(clip_text, limit=MAX_EVIDENCE_CHARS)


class ExternalEvidenceTools:
    """把外部数据源适配器包装为 ReAct 工具。"""

    def __init__(
        self,
        sources: Optional[Sequence[BaseSource]] = None,
        entity_types: Optional[Dict[str, str]] = None,
    ):
        self.client = get_shared_client()
        self.sources: List[BaseSource] = list(sources) if sources else build_default_sources(client=self.client)
        self.entity_types: Dict[str, str] = dict(entity_types or {})

    def _available(self) -> List[BaseSource]:
        return [s for s in self.sources if s.available()]

    def _kg_sources(self) -> List[BaseSource]:
        return [s for s in self._available() if getattr(s, "kind", "") == "external_kg"]

    def _kind_of(self, name: str, fallback: str = "") -> str:
        et = self.entity_types.get(name)
        if et:
            return infer_kind(et)
        return fallback

    # ---------------------------------------------------------------
    # 工具 1：实体解析
    # ---------------------------------------------------------------
    def resolve_entity(self, name: str, kind: str = "") -> str:
        """Resolve an entity name to a standard external biomedical ontology identifier."""
        name = (name or "").strip()
        if not name:
            return "Error: entity name is empty."
        kind = self._kind_of(name, (kind or "").strip())

        lines: List[str] = []
        for src in self._available():
            try:
                hits = src.resolve(name, kind)
            except Exception as exc:
                lines.append(f"[{src.name}] lookup failed: {exc}")
                continue
            if not hits:
                continue
            lines.append(f"[{src.name}]")
            for h in hits[:3]:
                ident = getattr(h, "identifier", "")
                label = getattr(h, "label", "")
                conf = getattr(h, "confidence", 0.0)
                lines.append(f"  - {ident} | {label} | match confidence {conf:.2f}")
        if not lines:
            return (
                f"No standard identifier found for \"{name}\" in external knowledge bases. "
                "Note: this does not mean the concept does not exist; it only means the "
                "general biomedical ontologies do not cover it yet."
            )
        return _clip("\n".join(lines))

    # ---------------------------------------------------------------
    # 工具 2：二元关系证据
    # ---------------------------------------------------------------
    def check_relation(self, head: str, relation: str, tail: str) -> str:
        head = (head or "").strip()
        tail = (tail or "").strip()
        if not head or not tail:
            return "Error: both a head entity and a tail entity are required."

        hk = self._kind_of(head)
        tk = self._kind_of(tail)
        blocks: List[str] = []
        for src in self._available():
            try:
                hits = src.relation_evidence(head, relation or "", tail, hk, tk)
            except Exception as exc:
                blocks.append(f"[{src.name}] query failed: {exc}")
                continue
            if not hits:
                continue
            lines = [f"[{src.name}] {len(hits)} records found:"]
            for h in hits[:6]:
                label = h.get("label") or h.get("type") or ""
                conf = h.get("confidence")
                detail = h.get("detail")
                extra = ""
                if isinstance(detail, dict) and detail:
                    extra = " | " + json.dumps(detail, ensure_ascii=False)[:300]
                if isinstance(conf, (int, float)):
                    lines.append(f"  - {label} (confidence {float(conf):.2f}){extra}")
                else:
                    lines.append(f"  - {label}{extra}")
            blocks.append("\n".join(lines))
        if not blocks:
            return (
                f"No structured record between \"{head}\" and \"{tail}\" for "
                f"\"{relation}\" in external knowledge bases. "
                "Note: absence from external databases does not mean the relation "
                "is false (especially for mechanisms specific to spatial biology)."
            )
        return _clip("\n".join(blocks))

    # ---------------------------------------------------------------
    # 工具 3：超边整体证据
    # ---------------------------------------------------------------
    def check_hyperedge(self, entities: str, description: str = "") -> str:
        names = [
            p.strip()
            for p in (entities or "").replace("；", ",").replace(";", ",").replace("、", ",").split(",")
            if p.strip()
        ]
        if len(names) < 3:
            return "Error: a hyperedge requires at least 3 member entities."

        lines: List[str] = [f"Hyperedge members ({len(names)}): {', '.join(names)}"]
        if description:
            lines.append(f"Hyperedge description: {description}")

        lines.append("\n[Ontology mappability]")
        for n in names:
            one = self.resolve_entity(n, self._kind_of(n))
            first = one.splitlines()[0] if one else ""
            lines.append(f"  - {n}: {first}")

        shared_blocks: List[str] = []
        for src in self._kg_sources():
            try:
                shared = src.shared_neighbors(names[0], names[1], limit=10)
            except Exception:
                shared = []
            if shared:
                shared_blocks.append(
                    f"[{src.name}] \"{names[0]}\" and \"{names[1]}\" have "
                    f"{len(shared)} shared neighbors in the external graph: {', '.join(shared[:10])}"
                )
        if shared_blocks:
            lines.append("\n[External graph structure evidence]")
            lines.extend(shared_blocks)

        lines.append(
            "\nJudge whether the higher-order process described by this hyperedge "
            "is supported as a whole by the external evidence above (ontology "
            "membership + external graph structure + literature records). "
            "Do not split it into entity pairs and judge them separately."
        )
        return _clip("\n".join(lines))

    # ---------------------------------------------------------------
    # 工具 4：文献检索
    # ---------------------------------------------------------------
    def literature_search(self, query: str, max_results: int = 5) -> str:
        query = (query or "").strip()
        if not query:
            return "Error: the search query is empty."
        max_results = max(1, min(int(max_results or 5), 10))

        data = self._europepmc(query, max_results)
        used = query
        if not data:
            # 检索式带连字符/括号/多词堆叠时 Europe PMC 常返回空或报错。
            # 用"去掉标点、砍到前若干个词"的降级检索式再试一次 ——
            # 聊胜于无，但比直接告诉智能体"查不到"有用得多。
            simple = _simplify_query(query)
            if simple and simple != query:
                data = self._europepmc(simple, max_results)
                used = simple
        if not data:
            return (f"Literature search failed (Europe PMC returned nothing; "
                    f"already retried with the most simplified query). "
                    f"Consider retrying with web_search. Query: {query}")
        results = ((data.get("resultList") or {}).get("result")) or []
        if not results:
            return (f"Literature search returned no results (0 hits). "
                    f"Try different keywords or use web_search. Query: {used}")
        lines = [f"{data.get('hitCount', 0)} hits, returning the first {len(results)}"
                 + (f" (query simplified to: {used})" if used != query else "") + ":"]
        for i, item in enumerate(results, 1):
            title = item.get("title") or ""
            journal = ((item.get("journalInfo") or {}).get("journal") or {}).get("title") or ""
            year = item.get("pubYear") or ""
            pmid = item.get("pmid") or ""
            abstract = (item.get("abstractText") or "")[:500]
            lines.append(f"[{i}] {title}\n    Journal: {journal} ({year}) PMID: {pmid}\n    Abstract: {abstract}")
        return _clip("\n".join(lines))

    def _europepmc(self, query: str, max_results: int) -> Optional[Dict[str, Any]]:
        """一次 Europe PMC 检索；失败返回 None（重试在 client.get_json 里）。"""
        return self.client.get_json(
            "europepmc",
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": query, "format": "json",
                "pageSize": max_results, "resultType": "core",
                "sort": "CITED desc",
            },
        )

    # ---------------------------------------------------------------
    # 工具 5/6 共用：单个外部图谱的查询
    # ---------------------------------------------------------------
    def _query_kg_source(
        self,
        src: BaseSource,
        entity_a: str,
        entity_b: str = "",
        limit: int = 5,
        max_limit: int = 20,
    ) -> Tuple[str, bool]:
        """查询单个外部图谱，返回 ``(证据块, 是否命中)``。

        ``external_graph_query``（遍历全部图谱）与 ``_make_kg_tool``（单图谱
        专用工具）此前各有一份近乎逐行相同的查询实现，现在共用本方法。
        未命中或查询失败统一返回 ``("", False)``，提示文案由调用方决定。
        """
        name = getattr(src, "name", "kg")
        try:
            limit = max(1, min(int(limit or 5), max_limit))
        except (TypeError, ValueError):
            limit = min(5, max_limit)
        try:
            if entity_b:
                hk = self._kind_of(entity_a)
                tk = self._kind_of(entity_b)
                hits = src.relation_evidence(entity_a, "", entity_b, hk, tk)
                shared: List[str] = []
                if hasattr(src, "shared_neighbors"):
                    shared = src.shared_neighbors(entity_a, entity_b, limit=limit)
                if not hits and not shared:
                    return "", False
                lines: List[str] = []
                if hits:
                    lines.append(f"Direct relations: {len(hits)}")
                    for h in hits[:limit]:
                        lines.append(f"  - {h.get('label', '')}")
                if shared:
                    lines.append(f"Shared neighbors {len(shared)}: {', '.join(shared[:limit])}")
                return "\n".join(lines), True

            resolved = src.resolve(entity_a)
            if not resolved:
                return "", False
            lines = [f"\"{entity_a}\" resolved as:"]
            for r in resolved[:limit]:
                lines.append(f"  - {r.label} ({r.identifier})")
            return "\n".join(lines), True
        except Exception as exc:
            logger.debug("[ExternalTools] %s 查询失败: %s", name, exc)
            return "", False

    # ---------------------------------------------------------------
    # 工具 5：外部图谱查询（遍历所有 kg 源）
    # ---------------------------------------------------------------
    def external_graph_query(self, entity_a: str, entity_b: str = "", limit: int = 5) -> str:
        entity_a = (entity_a or "").strip()
        entity_b = (entity_b or "").strip()
        if not entity_a:
            return "Error: at least one entity name is required."

        kg_sources = self._kg_sources()
        if not kg_sources:
            return "External knowledge graph sources are unavailable (not configured or not enabled)."

        blocks: List[str] = []
        for src in kg_sources:
            block, found = self._query_kg_source(src, entity_a, entity_b, limit, max_limit=20)
            if found and block:
                blocks.append(f"[{getattr(src, 'name', 'kg')}] {block}")

        if not blocks:
            return (
                f"No connection or shared neighbor found for \"{entity_a}\""
                + (f" and \"{entity_b}\"" if entity_b else "")
                + " in external knowledge graphs. Note: absence from external "
                  "databases does not mean the assertion is false."
            )
        return _clip("\n\n".join(blocks))

    # ---------------------------------------------------------------
    # 工具 6：每个外部图谱的专用查询
    # ---------------------------------------------------------------
    def _make_kg_tool(self, src: BaseSource) -> Any:
        name = getattr(src, "name", "kg")
        # 工具描述里必须带 **schema 摘要**（节点类型 + 边类型清单）。
        # 以前只写"适合核验药物–靶点–疾病类断言"，智能体不知道这个图有哪些边类型，
        # 于是去问不存在的路径 —— 实测它查过 SPOKE
        # `/search/CellularComponent/DNA methylation`（该节点类型下没有这个实体），
        # 稳定 500，白耗一轮。现在按"这个图能回答什么"提问。
        desc_map = {
            "spoke": (
                "SPOKE is a large-scale precision medicine knowledge graph maintained by UCSF. "
                "Edge types use metaedge naming (verb_sourceTypeCode_targetTypeCode); direction "
                "is determined by the name, for example UPREGULATES_CuG = Compound→Gene, "
                "ENCODES_GeP = Gene→Protein, TARGETS_MtG = miRNA→Gene (endpoint semantics "
                "are empirically confirmed)."
            ),
            "hetionet": (
                "Hetionet is a biomedical heterogeneous network integrating 29 databases. "
                "Edge types are metaedges (for example TREATS_CtD = Compound→Disease, "
                "DOWNREGULATES_CdG = Compound→Gene); direction is determined by the name."
            ),
            "monarch": (
                "Monarch Initiative covers gene-disease-phenotype associations; predicates "
                "use Biolink Model standard terms (for example biolink:causes)."
            ),
        }
        description = desc_map.get(name, f"Structured query tool for the external knowledge graph {name}.")
        # schema 摘要优先用**运行时枚举**的结果（SPOKE /types 给了 88 种边类型，
        # 快照里只有常用的那部分）；枚举不到才回落到快照。
        live = None
        try:
            live = src._schema() if hasattr(src, "_schema") else None
        except Exception as exc:  # noqa: BLE001 - 描述生成失败不该影响工具可用
            logger.debug("[ExternalTools] %s schema 枚举失败: %s", name, exc)
        hint = (live.hint(max_edges=10, max_nodes=8) if live is not None
                else schema_hint(name, max_edges=10, max_nodes=8))
        if hint:
            description += f" Known schema: {hint}."

        def _query(entity_a: str, entity_b: str = "", limit: int = 5) -> str:
            entity_a = (entity_a or "").strip()
            entity_b = (entity_b or "").strip()
            if not entity_a:
                return "Error: at least one entity name is required."
            # 单图谱工具沿用更保守的 10 条上限
            block, found = self._query_kg_source(src, entity_a, entity_b, limit, max_limit=10)
            if not found:
                if entity_b:
                    return f"[{name}] No association found between \"{entity_a}\" and \"{entity_b}\"."
                return f"[{name}] Entity \"{entity_a}\" not found."
            return _clip(f"[{name}] {block}")

        return StructuredTool.from_function(
            func=_query,
            name=f"{name}_query",
            description=description + " Input one or two entity names; returns directed connections or shared neighbors.",
        )

    # ---------------------------------------------------------------
    # 构建
    # ---------------------------------------------------------------
    def build(self, enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH) -> List[Any]:
        """构建外部工具表（满足 ``tool_protocol.ToolProvider`` 的 ``build(**kwargs)``）。"""
        tools: List[Any] = [
            StructuredTool.from_function(
                func=self.resolve_entity, name="resolve_entity",
                description=(
                    "Resolve a biomedical entity name to standard identifiers in external "
                    "ontologies (UMLS/MeSH/DOID/MONDO/CHEBI and others). "
                    "Input an entity name and an optional domain hint. Use it to check "
                    "whether a concept belongs to the external knowledge system."
                ),
            ),
            StructuredTool.from_function(
                func=self.check_relation, name="check_relation",
                description=(
                    "Retrieve external structured relation evidence between two entities "
                    "(Open Targets / DGIdb / STRING / Europe PMC / external knowledge graphs). "
                    "Input head entity, relation description, tail entity. "
                    "The returned evidence carries the relation type and direction "
                    "(for example `A --[UPREGULATES_CuG]--> B`); use it to judge whether the "
                    "direction matches the assertion. Scores from different sources mean "
                    "different things (STRING combined_score and Open Targets score are the "
                    "sources' own scores; the other sources provide no score)."
                ),
            ),
            StructuredTool.from_function(
                func=self.check_hyperedge, name="check_hyperedge",
                description=(
                    "Verify a complete n-ary hyperedge (>=3 member entities). "
                    "Input member entities (comma separated) and the hyperedge description. "
                    "The tool verifies the hyperedge as a whole and does not split it into entity pairs."
                ),
            ),
            StructuredTool.from_function(
                func=self.literature_search, name="literature_search",
                description=(
                    "Search Europe PMC biomedical literature. Input a query; returns title, "
                    "journal, year and abstract. Use it to find mechanistic evidence that "
                    "supports or refutes an assertion."
                ),
            ),
            StructuredTool.from_function(
                func=self.external_graph_query, name="external_graph_query",
                description=(
                    "Query entity connections and shared neighbors in large external "
                    "biomedical knowledge graphs. It queries all connected graphs at once "
                    "(Hetionet, SPOKE, Monarch). Input one or two entity names. "
                    "Returned edges carry type and direction (for example "
                    "`TP53 --[ENCODES_GeP]--> p53 protein`)."
                ),
            ),
        ]
        for src in self._kg_sources():
            tools.append(self._make_kg_tool(src))
        if enable_web_search:
            tools.append(
                StructuredTool.from_function(
                    func=self._web_search, name="web_search",
                    description=(
                        "General web search for the latest developments or non-academic sources. "
                        "Input a query; returns title, URL and abstract."
                    ),
                )
            )
        return tools

    def _web_search(self, query: str, max_results: int = 5) -> str:
        from ..baselines.web_tools import tavily_search
        return tavily_search(query, max_results)


def build_external_tools(
    sources: Optional[Sequence[BaseSource]] = None,
    entity_types: Optional[Dict[str, str]] = None,
    enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH,
) -> List[Any]:
    return ExternalEvidenceTools(sources=sources, entity_types=entity_types).build(
        enable_web_search=enable_web_search
    )


__all__ = ["ExternalEvidenceTools", "build_external_tools", "infer_kind"]