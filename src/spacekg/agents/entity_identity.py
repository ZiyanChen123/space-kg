"""实体身份与 sense 判定工具。提供同名实体共存所需的签名、缩写及描述/证据归一化。"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Iterable, List, Tuple

from .config import entity_compare_key, normalize_entity_type
from .data_types import source_chunk_ids as _source_chunk_ids

_TOKEN_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "were", "which", "while",
    "there", "their", "after", "before", "between", "during", "because", "however",
    "also", "than", "then", "when", "what", "were", "are", "was", "has", "have",
}

def _canonical_type(value: Any) -> str:
    return normalize_entity_type(str(value or "Other")) or "Other"

def normalize_identity_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())

def identity_tokens(text: Any) -> set[str]:
    out = set()
    for token in _TOKEN_RE.findall(normalize_identity_text(text)):
        if len(token) >= 3 and token not in _STOP:
            out.add(token)
    return out

def entity_identity_text(entity: Any) -> str:
    if isinstance(entity, dict):
        parts = [entity.get("description"), entity.get("evidence_sentence"), entity.get("evidence")]
    else:
        parts = [getattr(entity, "description", ""), getattr(entity, "evidence_sentence", "")]
    return normalize_identity_text(" ".join(str(p or "") for p in parts))

def identity_similarity(a: Any, b: Any) -> float:
    ta = identity_tokens(entity_identity_text(a))
    tb = identity_tokens(entity_identity_text(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    if union == 0:
        return 0.0
    jaccard = inter / union
    containment = inter / max(1, min(len(ta), len(tb)))
    return max(jaccard, 0.75 * containment)

def sense_hash(name: Any, entity_type: Any, text: Any) -> str:
    payload = "|".join(
        (
            entity_compare_key(str(name or "")),
            _canonical_type(entity_type),
            normalize_identity_text(text)[:500],
        )
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

def make_entity_id(name: Any, entity_type: Any, text: Any) -> str:
    return f"ent_{sense_hash(name, entity_type, text)}"

def is_acronym_like(name: Any, expansions: Dict[str, str] | None = None) -> bool:
    """Whether a surface is an abbreviation/short form that can be polysemous.

    Full names are treated as monosemous inside one paper (one-sense-per-discourse,
    Gale et al. 1992); the ambiguity worth guarding is concentrated in acronyms
    (HR = heart rate / hazard ratio, GH = growth hormone / genetic heterogeneity).
    The paper's own first-use expansion table, when present, is the strongest
    signal (Schwartz & Hearst 2003; Ab3P, Sohn et al. 2008).
    """
    surface = str(name or "").strip()
    if not surface:
        return False
    if expansions and surface.lower() in {str(k).lower() for k in expansions}:
        return True
    core = re.sub(r"[^A-Za-z0-9]", "", surface)
    if not core or len(core) > 10 or not any(ch.isupper() for ch in core):
        return False
    letters = [ch for ch in core if ch.isalpha()]
    if not letters:
        return False
    vowels = sum(1 for ch in letters if ch.lower() in "aeiou")
    return surface.isupper() or (vowels / len(letters)) < 0.3

def group_by_surface(entities: Iterable[Any]) -> Dict[Tuple[str, str], List[Any]]:
    groups: Dict[Tuple[str, str], List[Any]] = {}
    for entity in entities:
        if isinstance(entity, dict):
            name = entity.get("name")
            etype = entity.get("type") or entity.get("entity_type")
        else:
            name = getattr(entity, "name", "")
            etype = getattr(entity, "entity_type", "")
        key = (entity_compare_key(str(name or "")), _canonical_type(etype))
        if not key[0]:
            key = (f"__id__:{getattr(entity, 'entity_id', '') or (entity.get('id') if isinstance(entity, dict) else '')}", key[1])
        groups.setdefault(key, []).append(entity)
    return groups

def _richness(entity: Any) -> Tuple[int, int, int, str]:
    if isinstance(entity, dict):
        desc = entity.get("description") or ""
        name = entity.get("name") or ""
    else:
        desc = getattr(entity, "description", "") or ""
        name = getattr(entity, "name", "") or ""
    return (len(_source_chunk_ids(entity)), len(desc), len(name), str(name))

def _surface_name(entity: Any) -> str:
    if isinstance(entity, dict):
        return str(entity.get("name") or "")
    return str(getattr(entity, "name", "") or "")

def cluster_by_sense(
    entities: Iterable[Any],
    threshold: float = 0.9,
    expansions: Dict[str, str] | None = None,
) -> List[List[Any]]:
    """Cluster entities that share surface identity into sense clusters.

    Policy (literature-backed):
    - full names: one sense per paper, merge the whole surface block
      (GraphRAG merges on identical title+type; Gale et al. 1992);
    - abbreviations the paper defines: merge, because ingestion already replaced
      every occurrence with that expansion;
    - undefined abbreviations: only near-duplicate descriptions merge
      (conservative; no token-Jaccard 0.65 gate, which has no published basis).

    The returned clusters preserve the original object references; callers decide
    how to merge or split them.
    """
    clusters: List[List[Any]] = []
    for _key, group in group_by_surface(entities).items():
        ordered = sorted(group, key=_richness, reverse=True)
        name = _surface_name(ordered[0])
        if not is_acronym_like(name, expansions):
            clusters.append(ordered)
            continue
        if expansions and name.lower() in {str(k).lower() for k in expansions}:
            clusters.append(ordered)
            continue
        local: List[List[Any]] = []
        for item in ordered:
            placed = False
            for bucket in local:
                if identity_similarity(item, bucket[0]) >= threshold:
                    bucket.append(item)
                    placed = True
                    break
            if not placed:
                local.append([item])
        clusters.extend(local)
    return clusters

__all__ = [
    "entity_identity_text",
    "identity_similarity",
    "identity_tokens",
    "is_acronym_like",
    "make_entity_id",
    "normalize_identity_text",
    "sense_hash",
    "cluster_by_sense",
]
