"""Retrieve a PPR-ranked subgraph and render it as hypothesis-generation material."""
from __future__ import annotations

from pathlib import Path

from spacekg.paths import ROOT

from .loader import KnowledgeGraph
from .ppr import PPRConfig, PPRRetriever

DB = ROOT / "data" / "graph" / "frozen" / "t0_2024.db"

def render_units(units: list[dict], start: int = 1) -> str:
    """把单元列表渲染成材料文本。

    不带证据原文：二元关系只给三元组，超边只给 description（成员表由 description 自己点名）。
    """
    lines = []
    for i, unit in enumerate(units, start):
        if unit["kind"] == "hyperedge":
            lines.append(f"#{i} [hyperedge, ppr={unit['ppr']:.6f}]\n  {unit['description']}")
        else:
            lines.append(f"#{i} [binary, ppr={unit['ppr']:.6f}]\n  {unit['statement']}")
    return "\n".join(lines)

def run_subgraph(entity_ids: list[str], *, top_units: int = 60, alpha: float = 0.85,
                 db: Path | None = None, include_hyperedges: bool = True) -> dict:
    """返回截断后的单元列表与可直接拼进提示词的材料文本。

    ``include_hyperedges=False`` 时只保留二元关系（Binary-only KG PPR 对照臂）。
    """
    kg = KnowledgeGraph.from_frozen_db(db or DB, include_hyperedges=include_hyperedges)
    retriever = PPRRetriever(kg, PPRConfig(alpha=alpha))
    result = retriever.run(entity_ids)
    if not result.unit_scores:
        raise RuntimeError("PPR 没有输出：种子实体不在图里？")

    ranked = result.candidates()[:max(0, int(top_units))]
    units = []
    for i, (cand, score) in enumerate(ranked, 1):
        units.append({
            "rank": i, "unit_id": cand.id, "kind": cand.kind,
            "ppr": round(float(score), 8),
            "entities": list(cand.entities) if cand.kind == "hyperedge" else None,
            "statement": cand.statement,
            "description": (cand.description or "") if cand.kind == "hyperedge" else "",
        })

    return {
        "seeds": list(entity_ids),
        "alpha": alpha,
        "n_units_total": len(result.unit_scores),
        "total_unit_mass": round(result.total_unit_mass, 8),
        "n_units_kept": len(units),
        "units": units,
        "material": render_units(units),
    }