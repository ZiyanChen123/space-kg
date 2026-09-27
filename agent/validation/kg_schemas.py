"""kg_schemas.py — 外部图谱的 schema：节点类型、边类型、方向语义、来源。

适配器必须按图谱自己的 schema 查询：此前 Hetionet 用无向匹配、SPOKE 只判尾实体是两端之一，
方向被丢掉，边类型也不校验。每个图谱都记了来源与"怎么枚举出来的"，可照着重跑核对。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SCHEMA_CACHE_DIR = ROOT_DIR / "cache" / "external_schema"

#: 缓存有效期（天）。图谱 schema 变化很慢，但也不该永久信任旧枚举。
CACHE_TTL_DAYS = 30


@dataclass(frozen=True)
class GraphSchema:
    """一个外部图谱的 schema 记录。"""

    name: str
    node_types: Tuple[str, ...]
    edge_types: Tuple[str, ...]
    directed: bool
    #: ``edge_types`` 是否**穷尽**全部类型。
    #: 穷尽（来自图谱自身的类型清单）→ 不在清单里的边类型视为异常，丢弃并记日志；
    #: 非穷尽（靠采样枚举）→ 不在清单里的只标注"未在已枚举清单"，不丢（免得丢真证据）。
    exhaustive: bool
    source: str
    enumerated_by: str
    notes: str = ""

    def has_edge_type(self, edge_type: str) -> bool:
        return str(edge_type or "") in self.edge_types

    def hint(self, max_edges: int = 10, max_nodes: int = 8) -> str:
        """给工具描述用的 schema 摘要（让智能体按"这个图能回答什么"提问）。"""
        nodes = ", ".join(self.node_types[:max_nodes])
        edges = ", ".join(self.edge_types[:max_edges])
        more_e = "..." if len(self.edge_types) > max_edges else ""
        more_n = "..." if len(self.node_types) > max_nodes else ""
        direction = "directed" if self.directed else "undirected"
        return (f"{self.name}: {direction} graph; node types {nodes}{more_n}; "
                f"edge types {edges}{more_e} ({len(self.edge_types)} in total)")


# ======================================================================
# 一、metaedge 命名里的方向语义（实测推导，不是猜缩写）
# ======================================================================
# Hetionet / SPOKE 的边类型命名形如 ``UPREGULATES_CuG`` = 动词 + 源类型码 + 目标类型码。
# 下面这张表是**实测**出来的：对每一种边类型各取多条真实边，读出两端的节点类型，
# 保留"所有样本的 (源类型, 目标类型) 完全一致"的条目（Hetionet 与 SPOKE 均无冲突）。
# 复跑方式见 HETIONET.enumerated_by / SPOKE.enumerated_by。
#
# 注意：**动词里也可能带下划线**（SPOKE 的 ``RESISTANT_TO_mGrC``、``MARKER_POS_GmpD``、
# ``IN_CLINICAL_TRIALS_FOR_CictD``），所以编码取**最后一段**，不是第一段。
METAEDGE_ENDPOINTS: Dict[str, Tuple[str, str]] = {
    # —— Hetionet（Cypher 实测 24 种）——
    "AdG": ("Anatomy", "Gene"),
    "AeG": ("Anatomy", "Gene"),
    "AuG": ("Anatomy", "Gene"),
    "CbG": ("Compound", "Gene"),
    "CcSE": ("Compound", "SideEffect"),
    "CdG": ("Compound", "Gene"),
    "CpD": ("Compound", "Disease"),
    "CrC": ("Compound", "Compound"),
    "CtD": ("Compound", "Disease"),
    "CuG": ("Compound", "Gene"),
    "DaG": ("Disease", "Gene"),
    "DdG": ("Disease", "Gene"),
    "DlA": ("Disease", "Anatomy"),
    "DpS": ("Disease", "Symptom"),
    "DrD": ("Disease", "Disease"),
    "DuG": ("Disease", "Gene"),
    "GcG": ("Gene", "Gene"),
    "GiG": ("Gene", "Gene"),
    "GpBP": ("Gene", "BiologicalProcess"),
    "GpCC": ("Gene", "CellularComponent"),
    "GpMF": ("Gene", "MolecularFunction"),
    "GpPW": ("Gene", "Pathway"),
    "GrG": ("Gene", "Gene"),
    "PCiC": ("PharmacologicClass", "Compound"),
    # —— SPOKE 独有（/types 清单 + 多节点采样实测，无冲突）——
    "CTpA": ("CellType", "Anatomy"),
    "CictD": ("Compound", "Disease"),
    "CmctD": ("Compound", "Disease"),
    "DiD": ("Disease", "Disease"),
    "DpL": ("Disease", "Location"),
    "GPdG": ("Gene", "Gene"),
    "GaS": ("Gene", "Symptom"),
    "GeP": ("Gene", "Protein"),
    "GmnD": ("Gene", "Disease"),
    "GmpD": ("Gene", "Disease"),
    "GpPG": ("Gene", "PwGroup"),
    "GpR": ("Gene", "Reaction"),
    "KGdG": ("Gene", "Gene"),
    "KGuG": ("Gene", "Gene"),
    "MtG": ("MiRNA", "Gene"),
    "OGdG": ("Gene", "Gene"),
    "OGuG": ("Gene", "Gene"),
    "PiD": ("Protein", "Disease"),
    "PrG": ("Protein", "Gene"),
    "mGrC": ("Gene", "Compound"),
}
#: 尚未实测到端点语义的编码（SPOKE 还有若干 ProteinDomain / PwGroup 类边类型）。
#: 它们**不在此表里**，``parse_metaedge`` 会返回 None —— 宁可承认"不知道"，
#: 也不要按字母猜一个含义出来。方向本身仍由查询结果（source/target）确定，
#: 不依赖这张表；这张表只用于额外的端点一致性核对。


def parse_metaedge(edge_type: str) -> Optional[Tuple[str, str, Tuple[str, str]]]:
    """把 ``UPREGULATES_CuG`` 拆成 ``("UPREGULATES", "CuG", ("Compound", "Gene"))``。

    编码取**最后一段**：SPOKE 的动词本身可能含下划线
    （``RESISTANT_TO_mGrC`` → 动词 ``RESISTANT_TO``、编码 ``mGrC``）。
    名字里没有下划线、或编码不在实测表里时返回 ``None``（**不猜**）。
    """
    text = str(edge_type or "")
    if "_" not in text:
        return None
    verb, _, codes = text.rpartition("_")
    endpoints = METAEDGE_ENDPOINTS.get(codes)
    if endpoints is None:
        return None
    return verb.upper(), codes, endpoints


def endpoints_of(edge_type: str) -> Optional[Tuple[str, str]]:
    """边类型声明的 ``(源节点类型, 目标节点类型)``；未知则 ``None``。"""
    parsed = parse_metaedge(edge_type)
    return parsed[2] if parsed else None


# ======================================================================
# 二、各图谱 schema 快照（含来源与枚举方式）
# ======================================================================

HETIONET = GraphSchema(
    name="hetionet",
    # 实测枚举的结果（手抄容易出错：早前多写了一个并不存在的 Protein 标签）。
    node_types=("Anatomy", "BiologicalProcess", "CellularComponent", "Compound",
                "Disease", "Gene", "MolecularFunction", "Pathway",
                "PharmacologicClass", "SideEffect", "Symptom"),
    edge_types=(
        "ASSOCIATES_DaG", "BINDS_CbG", "CAUSES_CcSE", "COVARIES_GcG",
        "DOWNREGULATES_AdG", "DOWNREGULATES_CdG", "DOWNREGULATES_DdG",
        "EXPRESSES_AeG", "INCLUDES_PCiC", "INTERACTS_GiG", "LOCALIZES_DlA",
        "PALLIATES_CpD", "PARTICIPATES_GpBP", "PARTICIPATES_GpCC",
        "PARTICIPATES_GpMF", "PARTICIPATES_GpPW", "PRESENTS_DpS",
        "REGULATES_GrG", "RESEMBLES_CrC", "RESEMBLES_DrD", "TREATS_CtD",
        "UPREGULATES_AuG", "UPREGULATES_CuG", "UPREGULATES_DuG",
    ),
    directed=True,
    exhaustive=True,
    source="https://neo4j.het.io/db/data/transaction/commit（Hetionet v1.0 官方实例）",
    enumerated_by=(
        "MATCH ()-[e]->() RETURN DISTINCT type(e)  → 24 种；"
        "MATCH (n) RETURN DISTINCT labels(n) → 11 个标签；"
        "每种类型取 3 条边读两端 labels 验证方向（2026-09-24 实测，无例外）"
    ),
    notes="官方 metaedge 列表见 het.io 的 metagraph；本表由实例直接枚举得到。",
)

SPOKE = GraphSchema(
    name="spoke",
    node_types=("Anatomy", "AnatomyCellType", "BiologicalProcess", "Blend",
                "CellLine", "CellType", "CellularComponent", "ClinicalLab",
                "Complex", "Compound", "DatabaseTimestamp", "DietarySupplement",
                "Disease", "EC", "ExtracellularParticle", "Food",
                "Gene", "Location", "MiRNA", "MolecularFunction",
                "Nutrient", "Organism", "Pathway", "PharmacologicClass",
                "Protein", "ProteinDomain", "ProteinFamily", "PwGroup",
                "Reaction", "SARSCov2", "SDoH", "SideEffect",
                "Symptom", "Version"),
    edge_types=(
        # 与 GET /types 的 edges 键逐字一致（88 种）。
        # 早期快照只抄了常用的 37 种 —— 同样被审计脚本抓出来了。
        "ADVRESPONSE_TO_mGarC", "AFFECTS_CamG", "ASSOCIATES_DaG", "ASSOCIATES_GaS",
        "BINDS_CbP", "BINDS_CbPD", "CATALYZES_ECcR", "CAUSES_CcSE",
        "CAUSES_OcD", "CLEAVESTO_PctP", "CONSUMES_RcC", "CONTAINS_BcC",
        "CONTAINS_BcF", "CONTAINS_DScB", "CONTAINS_DScC", "CONTAINS_FcC",
        "CONTRAINDICATES_CcD", "DECREASEDIN_PdD", "DOWNREGULATES_AdG",
        "DOWNREGULATES_CdG", "DOWNREGULATES_GPdG", "DOWNREGULATES_KGdG",
        "DOWNREGULATES_OGdG", "ENCODES_GeP", "ENCODES_OeP", "EXPRESSEDIN_GeiCT",
        "EXPRESSEDIN_GeiD", "EXPRESSEDIN_PeCT", "EXPRESSES_AeG", "FOUNDIN_CfL",
        "HASROLE_ChC", "HAS_PhEC", "INCLUDES_PCiC", "INCREASEDIN_PiD",
        "INTERACTS_CiF", "INTERACTS_PDiPD", "INTERACTS_PiC", "INTERACTS_PiP",
        "IN_CLINICAL_TRIALS_FOR_CictD", "ISA_AiA", "ISA_CTiCT", "ISA_CiC",
        "ISA_DiD", "ISA_ECiEC", "ISA_FiF", "ISA_OiO", "ISA_PWiPW", "ISA_SiS",
        "LOCALIZES_DlA", "MARKER_NEG_GmnD", "MARKER_POS_GmpD", "MEMBEROF_PDmPF",
        "MENTIONED_CLINICAL_TRIALS_FOR_CmctD", "PARTICIPATES_CpR",
        "PARTICIPATES_GpBP", "PARTICIPATES_GpCC", "PARTICIPATES_GpMF",
        "PARTICIPATES_GpPW", "PARTICIPATES_GpR", "PARTICIPATES_PGpR",
        "PARTICIPATES_PpR", "PARTOF_ApA", "PARTOF_CTpA", "PARTOF_CpC",
        "PARTOF_CpPG", "PARTOF_GpPG", "PARTOF_LpL", "PARTOF_PDpP",
        "PARTOF_PGpPG", "PARTOF_PpCP", "PARTOF_PpPG", "PARTOF_RpPW",
        "PRESENTS_DpS", "PREVALENCE_DpL", "PRODUCES_RpC", "REDUCES_SEN_mGrsC",
        "REGULATES_PrG", "RESEMBLES_DrD", "RESISTANT_TO_mGrC", "RESPONSE_TO_mGrC",
        "TARGETS_MtG", "TRANSPORTS_PtC", "TREATS_CtD", "UPREGULATES_AuG",
        "UPREGULATES_CuG", "UPREGULATES_GPuG", "UPREGULATES_KGuG",
        "UPREGULATES_OGuG",
    ),
    directed=True,
    exhaustive=True,   # 与 SPOKE 自己的 /types 清单一致时才算穷尽；审计脚本会复核
    source="https://spoke.rbvi.ucsf.edu/api/v1/types（官方 /types 端点）",
    enumerated_by=(
        "GET /types → edges 键列全部边类型（实测 88 种）、nodes 键列全部节点类型（34 种）；"
        "运行时由 load_spoke_schema() 实时获取并落盘缓存，本快照只是取不到时的回落"
    ),
    notes="SPOKE 数据集由 /types 的 edge_cutoffs 控制（如疾病-基因关联可只取 knowledge+experiments）；"
          "边类型名沿用 Hetionet 的 metaedge 命名，方向语义同样可用 parse_metaedge 解析。",
)

DGIDB = GraphSchema(
    name="dgidb",
    node_types=("Drug", "Gene"),
    edge_types=("ACTIVATING", "INHIBITORY", "DIRECTIONALITY_UNCLEAR"),
    directed=True,
    exhaustive=True,
    source="https://dgidb.org/api/graphql（GraphQL introspection）",
    enumerated_by=(
        "introspection: __type(name: \"InteractionClaimType\") → "
        "字段 type/directionality/definition；"
        "enum Directionality = {ACTIVATING, INHIBITORY, DIRECTIONALITY_UNCLEAR}"
    ),
    notes="交互类型（interactionTypes.type）是 DGIdb 自带的字符串，逐条附 definition 与 "
          "directionality —— 语义是否与断言一致**由核验智能体判断**，不再用我们的关键词表打分。",
)

MONARCH = GraphSchema(
    name="monarch",
    node_types=("Gene", "Disease", "Phenotype", "Anatomy", "CellType"),
    edge_types=(),
    directed=True,
    exhaustive=False,
    source="https://api-v3.monarchinitiative.org/v3/api（Monarch KG，谓词遵循 Biolink Model）",
    enumerated_by=(
        "谓词不做本地枚举：接口返回的 association.predicate 原样透传；"
        "参考词表为 Biolink Model（https://biolink.github.io/biolink-model/）"
    ),
    notes="谓词是 Biolink 标准谓词（如 biolink:causes、biolink:affects_expression_of），"
          "原样展示给核验智能体，不在本地做同义词归一。",
)

BIOPORTAL = GraphSchema(
    name="bioportal",
    node_types=("Class",),
    edge_types=("is_a",),
    directed=True,
    exhaustive=True,
    source="https://data.bioontology.org/ontologies/{acronym}/classes/{id}/ancestors",
    enumerated_by="接口语义唯一：只返回 ancestor（is_a 层级），无其他关系类型",
    notes="本体层级关系：只能支持/反驳 is_a 类断言，不能支持因果断言。",
)

STRING = GraphSchema(
    name="string",
    node_types=("Protein",),
    edge_types=("functional_association",),
    directed=False,
    exhaustive=True,
    source="https://string-db.org/api/json（network/interaction_partners）",
    enumerated_by="接口只提供通路/功能关联与其 combined_score，无方向语义",
    notes="combined_score 是 STRING 自己的置信分数，**原样报告**，不做分档映射。",
)

OPEN_TARGETS = GraphSchema(
    name="opentargets",
    node_types=("target", "disease", "drug"),
    edge_types=("target_disease_association", "drug_treats_disease",
                "drug_clinical_candidate"),
    directed=True,
    exhaustive=False,
    source="https://api.platform.opentargets.org/api/v4/graphql",
    enumerated_by="我们只调用 associatedDiseases / drugAndClinicalCandidates / knownDrugs，"
                  "其余字段未使用",
    notes="associatedDiseases 返回的 score 是 Open Targets 自己的关联分数，**原样报告**。",
)

EUROPEPMC = GraphSchema(
    name="europepmc",
    node_types=(),
    edge_types=(),
    directed=False,
    exhaustive=False,
    source="https://www.ebi.ac.uk/europepmc/webservices/rest/search",
    enumerated_by="只统计两实体共现的文献篇数（hitCount），不提供关系类型",
    notes="共现 ≠ 关系成立。**只报告原始篇数**，不再按篇数折算成置信度分档。",
)

SCHEMAS: Dict[str, GraphSchema] = {
    s.name: s for s in (HETIONET, SPOKE, DGIDB, MONARCH, BIOPORTAL, STRING,
                        OPEN_TARGETS, EUROPEPMC)
}


# ======================================================================
# 三、运行时枚举（有权威端点就问端点，问不到才用快照）
# ======================================================================

def _cache_path(name: str) -> Path:
    return SCHEMA_CACHE_DIR / f"{name}.json"


def _read_cache(name: str) -> Optional[Dict[str, Any]]:
    import time
    path = _cache_path(name)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    ts = float(data.get("_saved_at") or 0)
    if CACHE_TTL_DAYS and (time.time() - ts) > CACHE_TTL_DAYS * 86400:
        return None
    return data


def _write_cache(name: str, payload: Dict[str, Any]) -> None:
    import time
    try:
        SCHEMA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = dict(payload, _saved_at=time.time())
        _cache_path(name).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - 缓存失败不影响查询
        logger.debug("[KGSchema] 写缓存失败 %s: %s", name, exc)


def load_spoke_schema(client: Any) -> GraphSchema:
    """从 SPOKE ``/types`` 实时取 schema（失败则回落到快照）。"""
    cached = _read_cache("spoke")
    if not cached:
        data = None
        try:
            data = client.get_json("spoke", "https://spoke.rbvi.ucsf.edu/api/v1/types")
        except Exception as exc:  # noqa: BLE001
            logger.warning("[KGSchema] SPOKE /types 取用失败: %s", exc)
        if isinstance(data, dict):
            nodes = tuple(sorted((data.get("nodes") or {}).keys()))
            edges = tuple(sorted((data.get("edges") or {}).keys()))
            if nodes and edges:
                cached = {"nodes": list(nodes), "edges": list(edges)}
                _write_cache("spoke", cached)
    if cached and cached.get("nodes") and cached.get("edges"):
        return GraphSchema(
            name="spoke",
            node_types=tuple(cached["nodes"]),
            edge_types=tuple(cached["edges"]),
            directed=True,
            exhaustive=True,     # 这是图谱自己给的清单，视为穷尽
            source=SPOKE.source,
            enumerated_by="GET /types 实时枚举（结果落盘 cache/external_schema/spoke.json）",
            notes=SPOKE.notes,
        )
    return SPOKE


def load_hetionet_schema(client: Any, cypher: Any) -> GraphSchema:
    """从 Hetionet 实例实时枚举 schema（失败则回落到快照）。"""
    cached = _read_cache("hetionet")
    if not cached:
        try:
            rows = cypher("MATCH ()-[e]->() RETURN DISTINCT type(e) AS rel", {})
            edges = sorted({(r.get("row") or [None])[0] for r in (rows or [])
                            if r.get("row") and r["row"][0]})
            rows_n = cypher("MATCH (n) RETURN DISTINCT labels(n) AS l", {})
            nodes = sorted({(r.get("row") or [[]])[0][0] for r in (rows_n or [])
                            if r.get("row") and r["row"][0]})
            if edges and nodes:
                cached = {"nodes": nodes, "edges": edges}
                _write_cache("hetionet", cached)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[KGSchema] Hetionet schema 枚举失败: %s", exc)
    if cached and cached.get("edges"):
        return GraphSchema(
            name="hetionet",
            node_types=tuple(cached.get("nodes") or HETIONET.node_types),
            edge_types=tuple(cached["edges"]),
            directed=True,
            exhaustive=True,
            source=HETIONET.source,
            enumerated_by="实例实时枚举 metaedge 与节点标签"
                          "（结果落盘 cache/external_schema/hetionet.json）",
            notes=HETIONET.notes,
        )
    return HETIONET


def get_schema(name: str) -> GraphSchema:
    """按名字取快照 schema（运行时枚举请用 load_* 函数）。"""
    return SCHEMAS.get(str(name or "").lower(), GraphSchema(
        name=str(name), node_types=(), edge_types=(), directed=False,
        exhaustive=False, source="未记录", enumerated_by="未记录"))


def schema_hint(name: str, max_edges: int = 10, max_nodes: int = 8) -> str:
    """工具描述里附带的 schema 摘要。"""
    return get_schema(name).hint(max_edges=max_edges, max_nodes=max_nodes)


__all__ = [
    "GraphSchema", "SCHEMAS", "METAEDGE_ENDPOINTS",
    "parse_metaedge", "endpoints_of",
    "load_spoke_schema", "load_hetionet_schema", "get_schema", "schema_hint",
]
