"""Entity deduplication: blocking, ranking, LLM adjudication and group summarization."""

from __future__ import annotations

from .pipeline import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CACHE_DIR,
    apply_decisions,
    build_candidates,
    dedupe_entity_buckets,
    merge_ontology_groups,
    resolve_cache_dir,
)

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CACHE_DIR",
    "dedupe_entity_buckets",
    "merge_ontology_groups",
    "build_candidates",
    "apply_decisions",
    "resolve_cache_dir",
]