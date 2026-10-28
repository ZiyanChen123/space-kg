"""
core/neo4j.py — Neo4j graph database import.
"""

import time
import logging
import hashlib
from typing import Dict, List, Any

from ..base_agent import BaseAgent
from ..data_types import (
    IntermediateOutput,
    KGEntity,
    BinaryRelation,
    Hyperedge,
    get_source_entries,
)
from ..llm_factory import LLMFactory
from ..config import PipelineConfig

logger = logging.getLogger(__name__)

try:
    from src.graph.neo4j_importer import Neo4jImporter

    HAS_IMPORTER = True
except ImportError:
    HAS_IMPORTER = False


class Neo4jImportAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="Neo4jImportAgent")
        nc = PipelineConfig().neo4j
        import os

        self.uri = nc.get("uri", os.getenv("NEO4J_URI", ""))
        self.user = nc.get("user", os.getenv("NEO4J_USER", "neo4j"))
        self.password = nc.get("password", os.getenv("NEO4J_PASSWORD", ""))
        self.enabled = config.get("enabled", True)

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        if not self.enabled or not self.uri or not HAS_IMPORTER:
            return io

        t_start = time.time()
        entities = io.normalized_entities or io.entities
        binary = io.final_binary or io.aligned_binary or io.binary_relations
        hyperedges = io.final_hyperedges or io.aligned_hyperedges or io.hyperedges
        if not entities and not binary and not hyperedges:
            return io

        try:
            self._import(entities, binary, hyperedges, io.source_file)
            status = "imported"
        except Exception as e:
            logger.error(f"[{self.name}] Import failed: {e}")
            status = f"failed: {e}"

        elapsed = time.time() - t_start
        self._log_step(io, f"Neo4j import: {status}", elapsed)
        return io

    def _ensure_id(self, obj: Dict, prefix: str, key_fields: List[str]) -> str:
        """确保对象有 id 字段，如果没有则生成"""
        if obj.get("id"):
            return obj["id"]
        key = "|".join([str(obj.get(f, "")) for f in key_fields])
        obj["id"] = f"{prefix}_{hashlib.md5(key.encode()).hexdigest()[:12]}"
        return obj["id"]

    def _import(
        self,
        entities: List[Any],
        binary: List[BinaryRelation],
        hyperedges: List[Hyperedge],
        source_file: str,
    ):
        def _sources(obj: Any) -> List[Dict[str, Any]]:
            """统一来源字段为规范化嵌套形态，并在缺省时回填本次导入的文档。"""
            entries = get_source_entries(obj)
            if not entries and source_file:
                entries = [{"file": source_file, "chunk_ids": []}]
            return entries

        # 转换实体
        entity_dicts = []
        for e in entities:
            if isinstance(e, KGEntity):
                d = e.to_dict()
                self._ensure_id(d, "ent", ["name", "type"])
                entity_dicts.append(d)
            elif isinstance(e, dict):
                self._ensure_id(e, "ent", ["name", "type"])
                e["source_files"] = _sources(e)
                entity_dicts.append(e)

        # 转换二元关系（importer 的 create_edges_batch 读取 head/tail/relation）
        binary_dicts = []
        for b in binary:
            if hasattr(b, "to_dict"):
                d = b.to_dict()
            elif isinstance(b, dict):
                d = b
            else:
                continue
            self._ensure_id(d, "bin", ["head", "relation", "tail"])
            d["source_files"] = _sources(d)
            binary_dicts.append(d)

        # 转换超边
        hyper_dicts = []
        for h in hyperedges:
            if hasattr(h, "to_dict"):
                d = h.to_dict()
            elif isinstance(h, dict):
                d = h
            else:
                continue
            self._ensure_id(d, "hyper", ["entities", "description"])
            d["source_files"] = _sources(d)
            hyper_dicts.append(d)

        importer = Neo4jImporter(self.uri, self.user, self.password)
        try:
            importer.clear_database()
            importer.create_constraints()
            importer.import_with_labels(
                entity_dicts,
                hyper_dicts,
                binary_dicts,
            )
        finally:
            importer.close()
