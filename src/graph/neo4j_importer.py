"""
neo4j_importer.py - 将 KG JSON 导入 Neo4j 图数据库
适配规范化字段：实体有 evidence_sentence，所有类型都有 source_files。
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from neo4j import GraphDatabase

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / "config" / ".env")

# 实体类型归一化**只有一份实现**（``agent/config.py``）。本模块原先自建了一份
# ``_TYPES_BY_UPPER`` 版本，它与 config 版在兜底类别上的写法不一致（``OTHER`` vs
# 驼峰 ``Other``），会把同一种实体判成两个类型，故改为直接复用 config 版。
from agent.config import normalize_entity_type  # noqa: E402 - 必须等 sys.path 就绪
from src.kgstore import existing_kg_path, load_kg as _load_kg_store  # noqa: E402


def load_pipeline_config():
    config_path = ROOT_DIR / "config" / "pipeline.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def flatten_sources(value, fallback_file: str = "") -> List[str]:
    """把 KG 的嵌套来源压成 Neo4j 能存的字符串列表。

    KG 里的来源是 ``[{"file": ..., "chunk_ids": [...]}, ...]``（保留哪个文档的哪几块）；
    Neo4j 属性只支持原始类型列表，故压成 ``["file#3"]``，既保留配对又可做前缀匹配。
    同时兼容历史扁平形态（字符串列表 / ``source_file`` + ``source_chunk_ids``）。
    """
    if value is None:
        value = []
    if isinstance(value, str):
        value = [value] if value else []

    out: List[str] = []
    seen = set()
    for item in value:
        if isinstance(item, dict):
            f = item.get("file") or item.get("path") or item.get("source_file") or ""
            ids = item.get("chunk_ids") or item.get("chunks") or item.get("source_chunk_ids") or []
        else:
            f, ids = str(item or ""), []
        if not isinstance(ids, (list, tuple, set)):
            ids = [ids]
        ids = [i for i in ids if isinstance(i, int) or (isinstance(i, str) and i.isdigit())]
        if f and ids:
            for i in ids:
                ref = f"{f}#{int(i)}"
                if ref not in seen:
                    seen.add(ref)
                    out.append(ref)
        elif f:
            ref = f"{f}#"
            if ref not in seen:
                seen.add(ref)
                out.append(ref)
    if not out and fallback_file:
        out.append(f"{fallback_file}#")
    return out


pipeline_config = load_pipeline_config()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

neo4j_config = pipeline_config.get("neo4j", {})
BATCH_SIZE = neo4j_config.get("batch_size", 1000)
CLEAR_BEFORE_IMPORT = neo4j_config.get("clear_before_import", True)
CREATE_CONSTRAINTS = neo4j_config.get("create_constraints", True)

paths_config = pipeline_config.get("paths", {})
DEFAULT_KG_PATH = (
    existing_kg_path(ROOT_DIR / paths_config.get("final_kg_dedup", "data/final/kg_global_dedup.db"))
    or existing_kg_path(ROOT_DIR / paths_config.get("final_kg", "data/final/kg_global.db"))
    or (ROOT_DIR / paths_config.get("final_kg", "data/final/kg_global.db"))
)

TYPE_TO_LABEL = {
    "DISEASE": "DISEASE",
    "PHENOTYPE": "PHENOTYPE",
    "ANATOMY": "ANATOMY",
    "CELL": "CELL",
    "ORGANISM": "ORGANISM",
    "GENE": "GENE",
    "PROTEIN": "PROTEIN",
    "CHEMICAL_OR_DRUG": "CHEMICAL_OR_DRUG",
    "BIOLOGICAL_PROCESS": "BIOLOGICAL_PROCESS",
    "METHOD": "METHOD",
    "ENVIRONMENTAL_FACTOR": "ENVIRONMENTAL_FACTOR",
    "ORGANIZATION": "ORGANIZATION",
    "PUBLICATION": "PUBLICATION",
    "OTHER": "OTHER",
}


class Neo4jImporter:
    def __init__(self, uri: str, user: str, password: str):
        if not password:
            raise ValueError("Neo4j password not set")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.uri = uri

    def close(self):
        self.driver.close()

    def clear_database(self):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("  [OK] Database cleared")

    def create_constraints(self):
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE")
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (h:Hyperedge) REQUIRE h.id IS UNIQUE")
            session.run("CREATE INDEX IF NOT EXISTS FOR (e:Entity) ON (e.name)")
            session.run("CREATE INDEX IF NOT EXISTS FOR (e:Entity) ON (e.search_names)")
            session.run("CREATE INDEX IF NOT EXISTS FOR (h:Hyperedge) ON (h.description)")
        print("  [OK] Constraints and indexes created")

    def _sanitize_label(self, type_str: str) -> str:
        # 大小写不敏感：归一化后兜底类别是驼峰 ``Other``，而 TYPE_TO_LABEL 的键是大写。
        return TYPE_TO_LABEL.get(str(type_str).upper(), "CONCEPT")

    def import_entity_nodes_batch(self, entities: List[Dict]):
        entities_to_import = []
        for e in entities:
            etype = e.get("type")
            if etype == "PUBLICATION":
                continue
            if normalize_entity_type(etype) is None:
                continue
            entities_to_import.append(e)

        if not entities_to_import:
            return

        print(f"  [IMPORT] Entities: {len(entities_to_import)}")
        with self.driver.session() as session:
            for i in range(0, len(entities_to_import), BATCH_SIZE):
                batch = entities_to_import[i : i + BATCH_SIZE]
                for entity in batch:
                    entity_type = normalize_entity_type(entity.get("type"))
                    if entity_type is None:
                        continue
                    label = self._sanitize_label(entity_type)

                    normalized_id = entity.get("normalized_id", "")
                    normalized_name = entity.get("normalized_name", "")
                    if normalized_id and normalized_id != "N/A" and normalized_id != "none":
                        normalized_status = "mapped"
                    else:
                        normalized_status = "unmapped"

                    props = entity.get("properties", {})
                    aliases = props.get("aliases", [])
                    if isinstance(aliases, str):
                        aliases = [aliases]

                    search_names = [entity.get("name", "")]
                    original_names = entity.get("original_names", [])
                    search_names.extend(original_names)
                    search_names.extend(aliases)
                    search_names = list(set([n for n in search_names if n]))

                    source_files = flatten_sources(
                        entity.get("source_files"), entity.get("source_file") or ""
                    )
                    if not source_files and entity.get("source_file"):
                        source_files = [entity.get("source_file")]

                    evidence_sentence = entity.get("evidence_sentence", "")

                    session.run(
                        f"""
                        MERGE (e:{label} {{id: $id}})
                        SET e:Entity,
                            e.name = $name,
                            e.type = $type,
                            e.description = $description,
                            e.evidence_sentence = $evidence_sentence,
                            e.normalized_name = $normalized_name,
                            e.normalized_id = $normalized_id,
                            e.normalized_status = $normalized_status,
                            e.original_names = $original_names,
                            e.properties = $properties,
                            e.source_files = $source_files,
                            e.occurrences = $occurrences,
                            e.search_names = $search_names
                    """,
                        {
                            "id": entity.get("id", ""),
                            "name": entity.get("name", ""),
                            "type": entity_type,
                            "description": entity.get("description", ""),
                            "evidence_sentence": evidence_sentence,
                            "normalized_name": normalized_name,
                            "normalized_id": normalized_id,
                            "normalized_status": normalized_status,
                            "original_names": original_names,
                            "properties": json.dumps(props, ensure_ascii=False),
                            "source_files": source_files,
                            "occurrences": entity.get("occurrences", 1),
                            "search_names": search_names,
                        },
                    )
                print(
                    f"    Processed {min(i + BATCH_SIZE, len(entities_to_import))}/{len(entities_to_import)} entities"
                )
        print(f"  [DONE] Entities: {len(entities_to_import)}")

    def import_hyperedges_batch(self, hyperedges: List[Dict]):
        if not hyperedges:
            return
        print(f"  [IMPORT] Hyperedges: {len(hyperedges)}")
        with self.driver.session() as session:
            for i in range(0, len(hyperedges), BATCH_SIZE):
                batch = hyperedges[i : i + BATCH_SIZE]
                session.run(
                    """
                    UNWIND $batch AS h
                    MERGE (hyper:Hyperedge {id: h.id})
                    SET hyper.description = h.description,
                        hyper.evidence_sentence = h.evidence_sentence,
                        hyper.confidence = h.confidence,
                        hyper.clarity = h.clarity,
                        hyper.relevance = h.relevance,
                        hyper.properties = h.properties,
                        hyper.source_files = h.source_files,
                        hyper.occurrences = h.occurrences,
                        hyper.entities = h.entities
                """,
                    {
                        "batch": [
                            {
                                "id": h.get("id"),
                                "description": h.get("description", ""),
                                "evidence_sentence": h.get("evidence_sentence", ""),
                                "confidence": h.get("confidence", 0.0),
                                "clarity": h.get("clarity", 0.0),
                                "relevance": h.get("relevance", 0.0),
                                "properties": json.dumps(
                                    h.get("properties", {}), ensure_ascii=False
                                ),
                                "source_files": flatten_sources(
                                    h.get("source_files"), h.get("source_file") or ""
                                ),
                                "occurrences": h.get("occurrences", 1),
                                "entities": h.get("entities", []),
                            }
                            for h in batch
                        ]
                    },
                )
                print(
                    f"    Processed {min(i + BATCH_SIZE, len(hyperedges))}/{len(hyperedges)} hyperedges"
                )
        print(f"  [DONE] Hyperedges: {len(hyperedges)}")

    def create_edges_batch(
        self, entities: List[Dict], hyperedges: List[Dict], binary_relations: List[Dict]
    ):
        entity_name_to_id = {}
        for e in entities:
            name = e.get("name", "").strip()
            eid = e.get("id", "")
            if name and eid:
                entity_name_to_id[name] = eid

        with self.driver.session() as session:
            print("  [CREATE] Entity-Hyperedge relationships (BELONGS_TO)...")
            belongs_to_data = []
            for h in hyperedges:
                hyperedge_id = h.get("id")
                if not hyperedge_id:
                    continue
                for entity_name in h.get("entities", []):
                    entity_name = entity_name.strip()
                    if not entity_name:
                        continue
                    if entity_name in entity_name_to_id:
                        entity_id = entity_name_to_id[entity_name]
                        belongs_to_data.append(
                            {"entity_id": entity_id, "hyperedge_id": hyperedge_id}
                        )

            if belongs_to_data:
                for i in range(0, len(belongs_to_data), BATCH_SIZE):
                    batch = belongs_to_data[i : i + BATCH_SIZE]
                    session.run(
                        """
                        UNWIND $batch AS item
                        MATCH (e:Entity) WHERE e.id = item.entity_id
                        MATCH (h:Hyperedge) WHERE h.id = item.hyperedge_id
                        MERGE (e)-[:BELONGS_TO]->(h)
                    """,
                        {"batch": batch},
                    )
                    print(
                        f"    Created {min(i + BATCH_SIZE, len(belongs_to_data))}/{len(belongs_to_data)} BELONGS_TO links"
                    )
            print(f"  [DONE] BELONGS_TO: {len(belongs_to_data)}")

            print("  [CREATE] Binary relationships...")
            binary_data = []
            for rel in binary_relations:
                head_name = rel.get("head", "").strip()
                tail_name = rel.get("tail", "").strip()
                rel_type = rel.get("relation", "").strip().upper()
                if not head_name or not tail_name or not rel_type:
                    continue
                head_id = entity_name_to_id.get(head_name)
                tail_id = entity_name_to_id.get(tail_name)
                if not head_id or not tail_id:
                    continue
                if head_id == tail_id:
                    continue

                source_files = flatten_sources(
                    rel.get("source_files"), rel.get("source_file") or ""
                )
                if not source_files and rel.get("source_file"):
                    source_files = [rel.get("source_file")]

                binary_data.append(
                    {
                        "source_id": head_id,
                        "target_id": tail_id,
                        "relation_type": rel_type,
                        "confidence": rel.get("confidence", 0.0),
                        "clarity": rel.get("clarity", 0.0),
                        "relevance": rel.get("relevance", 0.0),
                        "evidence": rel.get("evidence_sentence", ""),
                        "properties": json.dumps(rel.get("properties", {}), ensure_ascii=False),
                        "source_files": source_files,
                        "occurrences": rel.get("occurrences", 1),
                        "id": rel.get("id", f"{head_id}_{tail_id}"),
                    }
                )

            if binary_data:
                for i in range(0, len(binary_data), BATCH_SIZE):
                    batch = binary_data[i : i + BATCH_SIZE]
                    session.run(
                        """
                        UNWIND $batch AS item
                        MATCH (s:Entity) WHERE s.id = item.source_id
                        MATCH (t:Entity) WHERE t.id = item.target_id
                        MERGE (s)-[r:RELATED_TO {relation_type: item.relation_type}]->(t)
                        SET r.confidence = item.confidence,
                            r.clarity = item.clarity,
                            r.relevance = item.relevance,
                            r.evidence_sentence = item.evidence,
                            r.properties = item.properties,
                            r.source_files = item.source_files,
                            r.occurrences = item.occurrences,
                            r.id = item.id
                    """,
                        {"batch": batch},
                    )
                    print(
                        f"    Created {min(i + BATCH_SIZE, len(binary_data))}/{len(binary_data)} binary relationships"
                    )
            print(f"  [DONE] Binary relationships: {len(binary_data)}")

    def import_with_labels(
        self, entities: List[Dict], hyperedges: List[Dict], binary_relations: List[Dict]
    ):
        print("\n[PHASE 1] Importing nodes...")
        self.import_entity_nodes_batch(entities)
        self.import_hyperedges_batch(hyperedges)

        print("\n[PHASE 2] Creating relationships...")
        self.create_edges_batch(entities, hyperedges, binary_relations)


def load_kg(path: Path) -> Dict:
    """读取 KG；``.db`` 与 ``.json`` 都支持。"""
    return _load_kg_store(path)


def print_stats(session):
    print("\n[STATS] Node labels:")
    result = session.run("""
        MATCH (n)
        RETURN labels(n) AS labels, count(*) AS count
        ORDER BY count DESC
    """)
    for record in result:
        labels = record["labels"]
        count = record["count"]
        print(f"    {labels}: {count}")

    result = session.run("MATCH (e:Entity) RETURN count(e) AS count")
    entity_count = result.single()["count"]
    print(f"\n    :Entity label nodes: {entity_count}")

    result = session.run(
        "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY count DESC"
    )
    print("\n[STATS] Relationships:")
    for record in result:
        print(f"    {record['type']}: {record['count']}")


def main():
    parser = argparse.ArgumentParser(description="Import KG to Neo4j")
    parser.add_argument(
        "--kg", type=str, default=str(DEFAULT_KG_PATH), help="Path to KG file (.db or .json)"
    )
    parser.add_argument("--clear", action="store_true", default=CLEAR_BEFORE_IMPORT)
    parser.add_argument("--no-clear", action="store_true")
    args = parser.parse_args()

    clear_db = args.clear and not args.no_clear

    print("=" * 60)
    print("Neo4j KG Importer (Batch Mode)")
    print("=" * 60)
    print(f"  Neo4j: {NEO4J_URI}")
    print(f"  KG: {args.kg}")
    print(f"  Clear database: {clear_db}")
    print(f"  Batch size: {BATCH_SIZE}")
    print("=" * 60)

    kg_path = Path(args.kg)
    if not kg_path.exists():
        print(f"[ERROR] KG file not found: {kg_path}")
        return

    if not NEO4J_PASSWORD:
        print("[ERROR] Neo4j password not set in config/.env")
        return

    kg = load_kg(kg_path)
    entities = kg.get("knowledge_nodes", [])
    hyperedges = kg.get("hyperedges", [])
    binary_relations = kg.get("binary_relations", [])

    print(f"  Entities: {len(entities)}")
    print(f"  Hyperedges: {len(hyperedges)}")
    print(f"  Binary relations: {len(binary_relations)}")

    importer = Neo4jImporter(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    try:
        if clear_db:
            importer.clear_database()
        if CREATE_CONSTRAINTS:
            importer.create_constraints()
        importer.import_with_labels(entities, hyperedges, binary_relations)
        with importer.driver.session() as session:
            print_stats(session)
        print("\n[OK] Import complete!")
    except Exception as e:
        print(f"[ERROR] Import failed: {e}")
        raise
    finally:
        importer.close()


if __name__ == "__main__":
    main()
