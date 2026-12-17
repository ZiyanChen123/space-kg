"""多源 PPR 全局传播：实体–unit 二部图上的度数归一化检索。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx

from .loader import Candidate, KnowledgeGraph

UnitNode = Tuple[str, str]

# 明确对称的关系：只有这些允许反方向传播；其余一律按 head → tail 单向。
SYMMETRIC_RELATIONS = frozenset({
    "associated_with", "associated", "correlates_with", "correlates",
    "interacts_with", "interacts", "co_occurs_with", "related_to",
})

_EDGE_WEIGHT_FLOOR = 0.5
_EDGE_WEIGHT_SCALE = 0.5

def _unit_score(value: Any, default: float = 1.0) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return min(1.0, max(0.0, number))

def _edge_weight(confidence: Any, clarity: Any) -> float:
    """知识单元质量边权：confidence/clarity 等权平均后阻尼到 [0.5, 1]。"""
    quality = 0.5 * _unit_score(confidence) + 0.5 * _unit_score(clarity)
    return _EDGE_WEIGHT_FLOOR + _EDGE_WEIGHT_SCALE * quality

@dataclass
class PPRConfig:
    alpha: float = 0.85
    max_iter: int = 200
    tol: float = 1e-8

@dataclass
class PPRResult:
    unit_scores: Dict[str, float]
    seeds: List[str]
    alpha: float
    total_unit_mass: float = 0.0
    units: Dict[str, Candidate] = field(default_factory=dict, repr=False)

    def candidates(self) -> List[Tuple[Candidate, float]]:
        """所有正分 unit，按 PPR 分数降序；不在这里截断候选集。"""
        rows = [
            (self.units[key], score)
            for key, score in self.unit_scores.items()
            if key in self.units and score > 0
        ]
        rows.sort(key=lambda x: (-x[1], x[0].id))
        return rows

    def top(self, top: int) -> List[Tuple[Candidate, float]]:
        return self.candidates()[: max(0, int(top))]

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": "ppr",
            "alpha": self.alpha,
            "seed_count": len(self.seeds),
            "unit_count": len(self.unit_scores),
            "positive_units": sum(1 for score in self.unit_scores.values() if score > 0),
            "total_unit_mass": round(self.total_unit_mass, 8),
        }

class PPRRetriever:
    """实体–unit 二部**有向**图；所有种子联合做一次 PPR，转移按度数归一化。

    方向规则：
      - 二元关系：``head → unit → tail``，保留检索到的主客方向；
        只有 :data:`SYMMETRIC_RELATIONS` 里的对称关系才补 ``unit → head`` 与 ``tail → unit``。
      - 超边：``entity ↔ unit`` 双向。超边是一条机制描述、没有主客之分，
        双向只表示"成员关联"，不代表因果方向。

    unit 的 PPR 质量就是候选的重要性分数；结果保留全部正分 unit，
    是否截断由下游按最终融合分数决定。
    """

    def __init__(self, graph: KnowledgeGraph, config: Optional[PPRConfig] = None):
        self.graph = graph
        self.config = config or PPRConfig()
        self.graph_nx = nx.DiGraph()
        self.unit_nodes: Dict[str, UnitNode] = {}
        self._build()

    def _unit_key(self, kind: str, cid: str) -> str:
        return f"{kind}:{cid}"

    def _build(self) -> None:
        for eid in self.graph.entities:
            self.graph_nx.add_node(("e", eid))
        for rel in self.graph.binary.values():
            if (
                not rel.head_id or not rel.tail_id
                or rel.head_id == rel.tail_id
                or rel.head_id not in self.graph.entities
                or rel.tail_id not in self.graph.entities
            ):
                continue
            key = self._unit_key("b", rel.id)
            node = ("u", key)
            self.unit_nodes[key] = node
            self.graph_nx.add_node(node)
            weight = _edge_weight(rel.confidence, rel.clarity)
            symmetric = str(rel.relation).strip().lower() in SYMMETRIC_RELATIONS
            meta = {"weight": weight, "relation": rel.relation,
                    "kind": "binary", "symmetric": symmetric,
                    "direction": "both" if symmetric else "head_to_tail"}
            head, tail = ("e", rel.head_id), ("e", rel.tail_id)
            self.graph_nx.add_edge(head, node, **meta)
            self.graph_nx.add_edge(node, tail, **meta)
            if symmetric:
                self.graph_nx.add_edge(tail, node, **meta)
                self.graph_nx.add_edge(node, head, **meta)
        for hyp in self.graph.hyper.values():
            members = [
                eid for eid in hyp.entity_ids if eid in self.graph.entities
            ]
            if not members:
                continue
            key = self._unit_key("h", hyp.id)
            node = ("u", key)
            self.unit_nodes[key] = node
            self.graph_nx.add_node(node)
            weight = _edge_weight(hyp.confidence, hyp.clarity)
            meta = {"weight": weight, "relation": "", "kind": "hyperedge",
                    "symmetric": True, "direction": "both"}
            for eid in members:
                self.graph_nx.add_edge(("e", eid), node, **meta)
                self.graph_nx.add_edge(node, ("e", eid), **meta)

    def run(
        self, seeds: Sequence[str], seed_weights: Optional[Dict[str, float]] = None
    ) -> PPRResult:
        weights: Dict[Tuple[str, str], float] = {}
        for eid in seeds:
            node = ("e", eid)
            if node not in self.graph_nx:
                continue
            raw = 1.0 if seed_weights is None else float(seed_weights.get(eid, 1.0))
            if raw > 0 and math.isfinite(raw):
                weights[node] = raw
        if not weights:
            return PPRResult({}, [], self.config.alpha)
        total = sum(weights.values())
        personalization = {node: w / total for node, w in weights.items()}
        scores = nx.pagerank(
            self.graph_nx,
            alpha=self.config.alpha,
            personalization=personalization,
            weight="weight",
            tol=self.config.tol,
            max_iter=self.config.max_iter,
        )
        unit_scores = {
            key: float(scores.get(node, 0.0))
            for key, node in self.unit_nodes.items()
        }
        units = {}
        for key in unit_scores:
            kind, cid = key.split(":", 1)
            cand = self.graph.binary.get(cid) if kind == "b" else self.graph.hyper.get(cid)
            if cand is not None:
                units[key] = cand
        return PPRResult(
            unit_scores=unit_scores,
            seeds=list(seeds),
            alpha=self.config.alpha,
            total_unit_mass=sum(unit_scores.values()),
            units=units,
        )
