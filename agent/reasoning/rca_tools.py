"""rca_tools.py — RCA 专用 KG 查询工具集。"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from .kg_interface import KGInterface
from .executor import HypothesisExecutor
from .hypothesis import Hypothesis

logger = logging.getLogger(__name__)


class RCATools:
    DEFAULT_NEIGHBOR_TOP_K = 10
    DEFAULT_TWO_HOP_LIMIT = 12
    DEFAULT_INTERSECTION_TOP_K = 5
    MAX_EDGES_PER_NEIGHBOR = 200

    def __init__(self, kg: KGInterface, executor: Optional[HypothesisExecutor] = None):
        self.kg = kg
        self.executor = executor or HypothesisExecutor(kg)

    def validate_fragment(
        self,
        fragment: Dict[str, Any],
        observations: Sequence[str],
    ) -> Dict[str, Any]:
        obs_set = {o.lower().strip() for o in observations if o}
        kind = fragment.get("kind", "")
        all_matched: set = set()

        if kind == "binary":
            relations = self.executor._find_relation(
                fragment.get("head", ""),
                fragment.get("relation", ""),
                fragment.get("tail", ""),
            )
            for r in relations or []:
                for name in (r.get("head", ""), r.get("tail", "")):
                    if name:
                        all_matched.add(name)

        elif kind == "hyperedge":
            hyperedges = self.executor._find_hyperedge(
                fragment.get("entities", []) or [],
                fragment.get("description", ""),
            )
            for h in hyperedges or []:
                for name in h.get("entities", []) or []:
                    if name:
                        all_matched.add(name)
        else:
            return {
                "kind": kind or "unknown",
                "fragment": dict(fragment),
                "matched_entities": [],
                "all_matched_entities": [],
                "overlap_count": 0,
                "overlap_ratio": 0.0,
                "kg_supported": False,
            }

        matched_obs = [name for name in all_matched if name.lower().strip() in obs_set]
        n_obs = max(1, len(obs_set))
        return {
            "kind": kind,
            "fragment": dict(fragment),
            "matched_entities": matched_obs,
            "all_matched_entities": sorted(all_matched),
            "overlap_count": len(matched_obs),
            "overlap_ratio": len(matched_obs) / n_obs,
            "kg_supported": len(all_matched) > 0,
        }

    def probe_neighborhood(
        self,
        entity: str,
        top_k: int = DEFAULT_NEIGHBOR_TOP_K,
        two_hop_limit: int = DEFAULT_TWO_HOP_LIMIT,
    ) -> Dict[str, Any]:
        name = self.executor._resolve_entity_name(entity)
        if not name or not self.kg.get_entity(name):
            return {
                "entity": entity,
                "flat_candidates": [],
                "two_hop_candidates": [],
                "hyperedges": [],
            }

        flat: List[Dict[str, Any]] = []
        seen_pairs: set = set()

        for r in self.kg.get_relations_from(name):
            rel = r.get("relation", "")
            nb = r.get("tail", "")
            if not nb:
                continue
            key = (rel.lower(), nb.lower(), "out")
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            flat.append(
                {
                    "relation": rel,
                    "neighbor": nb,
                    "direction": "out",
                    "confidence": float(r.get("confidence", 0.5) or 0.5),
                }
            )
        for r in self.kg.get_relations_to(name):
            rel = r.get("relation", "")
            nb = r.get("head", "")
            if not nb:
                continue
            key = (rel.lower(), nb.lower(), "in")
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            flat.append(
                {
                    "relation": rel,
                    "neighbor": nb,
                    "direction": "in",
                    "confidence": float(r.get("confidence", 0.5) or 0.5),
                }
            )

        flat.sort(key=lambda x: x["confidence"], reverse=True)
        flat = flat[:top_k]

        two_hop: List[Dict[str, Any]] = []
        seen_paths: set = set()
        for cand in flat:
            mid = cand["neighbor"]
            for r2 in self.kg.get_relations_from(mid) + self.kg.get_relations_to(mid):
                nb2 = (
                    r2.get("tail") if r2.get("head", "").lower() == mid.lower() else r2.get("head")
                )
                if not nb2 or nb2.lower() in (name.lower(), mid.lower()):
                    continue
                key = (mid.lower(), nb2.lower())
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                two_hop.append(
                    {
                        "mid": mid,
                        "relation_1": cand["relation"],
                        "relation_2": r2.get("relation", ""),
                        "neighbor": nb2,
                        "confidence": min(
                            cand["confidence"],
                            float(r2.get("confidence", 0.5) or 0.5),
                        ),
                    }
                )
                if len(two_hop) >= two_hop_limit:
                    break
            if len(two_hop) >= two_hop_limit:
                break
        two_hop.sort(key=lambda x: x["confidence"], reverse=True)

        hyperedges = []
        for h in self.kg.get_hyperedges_with_entity(name):
            hyperedges.append(
                {
                    "entities": list(h.get("entities", [])),
                    "description": (h.get("description") or "")[:150],
                    "confidence": float(h.get("confidence", 0.5) or 0.5),
                }
            )

        return {
            "entity": name,
            "flat_candidates": flat,
            "two_hop_candidates": two_hop[:two_hop_limit],
            "hyperedges": hyperedges[:5],
        }

    def intersection_candidates(
        self,
        candidates: Sequence[Dict[str, Any]],
        observations: Sequence[str],
        top_k: int = DEFAULT_INTERSECTION_TOP_K,
    ) -> List[Dict[str, Any]]:
        obs_set = {o.lower().strip() for o in observations if o}
        if not obs_set or not candidates:
            return []

        out: List[Dict[str, Any]] = []
        seen: set = set()

        for cand in candidates:
            rel = (cand.get("relation") or "").strip()
            nb = (cand.get("neighbor") or "").strip()
            if not nb:
                continue
            key = (rel.lower(), nb.lower())
            if key in seen:
                continue
            seen.add(key)

            hits: set = set()
            edges_from = self.kg.get_relations_from(nb)
            edges_to = self.kg.get_relations_to(nb)
            for r in edges_from[: self.MAX_EDGES_PER_NEIGHBOR]:
                if rel and rel.lower() != (r.get("relation", "").lower()):
                    continue
                t = r.get("tail", "")
                if t and t.lower().strip() in obs_set:
                    hits.add(t)
            for r in edges_to[: self.MAX_EDGES_PER_NEIGHBOR]:
                if rel and rel.lower() != (r.get("relation", "").lower()):
                    continue
                h = r.get("head", "")
                if h and h.lower().strip() in obs_set:
                    hits.add(h)

            for h in self.kg.get_hyperedges_with_entity(nb):
                ents = {e.lower().strip() for e in h.get("entities", []) if e}
                hits.update(ents & obs_set)

            if hits:
                out.append(
                    {
                        **cand,
                        "hits": sorted(hits),
                        "hit_count": len(hits),
                        "observation_hit_ratio": len(hits) / max(1, len(obs_set)),
                    }
                )

        out.sort(key=lambda x: (x["hit_count"], x.get("confidence", 0.0)), reverse=True)
        return out[:top_k]

    def diagnose_hypothesis(
        self,
        hypothesis: Hypothesis,
        observations: Sequence[str],
        max_unreliable_to_probe: int = 3,
        reliable_threshold: float = 0.3,
        max_fragments: int = 20,
    ) -> Dict[str, Any]:
        fragments: List[Dict[str, Any]] = []
        for b in hypothesis.binary_relations:
            fragments.append(
                {
                    "kind": "binary",
                    "head": b.head,
                    "relation": b.relation,
                    "tail": b.tail,
                    "confidence": b.confidence,
                }
            )
        for h in hypothesis.hyperedges:
            fragments.append(
                {
                    "kind": "hyperedge",
                    "entities": list(h.entities),
                    "description": h.description,
                    "confidence": h.confidence,
                }
            )
        fragments = fragments[:max_fragments]

        diagnosed: List[Dict[str, Any]] = []
        for frag in fragments:
            d = self.validate_fragment(frag, observations)
            d["confidence"] = frag.get("confidence", 0.5)
            diagnosed.append(d)

        reliable = [d for d in diagnosed if d["overlap_ratio"] >= reliable_threshold]
        unreliable = [d for d in diagnosed if d["overlap_ratio"] < reliable_threshold]

        neighborhoods: Dict[str, Any] = {}
        probed_entities: set = set()
        for d in unreliable[:max_unreliable_to_probe]:
            frag = d["fragment"]
            ents = (
                [frag.get("head"), frag.get("tail")]
                if frag.get("kind") == "binary"
                else list(frag.get("entities") or [])
            )
            for e in ents:
                if not e:
                    continue
                key = e.lower().strip()
                if key in probed_entities:
                    continue
                probed_entities.add(key)
                neighborhoods[e] = self.probe_neighborhood(e)
                if len(neighborhoods) >= 3:
                    break
            if len(neighborhoods) >= 3:
                break

        all_flat: List[Dict[str, Any]] = []
        for nb in neighborhoods.values():
            all_flat.extend(nb.get("flat_candidates", []))
        intersection = self.intersection_candidates(all_flat, observations)

        return {
            "fragments": diagnosed,
            "reliable_fragments": reliable,
            "unreliable_fragments": unreliable,
            "neighborhoods": neighborhoods,
            "intersection_candidates": intersection,
        }


__all__ = ["RCATools"]
