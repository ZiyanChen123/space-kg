#!/usr/bin/env python
"""KARMA 基线适配脚本。

KARMA 包位于项目根下的 karma/ 目录。
输出格式与本项目兼容，超边字段为空（KARMA 不支持超边）。
"""

import os
import sys
import json
import time
import hashlib
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_ROOT = Path(__file__).parent.resolve()
KARMA_PKG_DIR = PROJECT_ROOT / "karma"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.data_types import (  # noqa: E402
    get_source_entries, merge_into, set_source_entries, source_file_names,
)


def _karma_source(source_file_name: Optional[str]) -> list:
    """KARMA 不做分块级溯源，只标注来源文档（chunk_ids 留空）。"""
    return [{"file": source_file_name, "chunk_ids": []}] if source_file_name else []


try:
    from dotenv import load_dotenv
    ENV_PATH = PROJECT_ROOT / "config" / ".env"
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)
        print(f"[setup] Loaded env from {ENV_PATH}")
    else:
        load_dotenv()
        print("[setup] Using default .env search path")
except ImportError:
    print("[setup] python-dotenv not installed, skipping .env loading")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("KARMA-Baseline")

for noisy in ["openai", "httpx", "httpcore", "urllib3"]:
    logging.getLogger(noisy).setLevel(logging.WARNING)


def _import_karma():
    if not KARMA_PKG_DIR.exists() or not (KARMA_PKG_DIR / "__init__.py").exists():
        raise ImportError(
            f"找不到 KARMA 包目录: {KARMA_PKG_DIR}\n"
            f"  期望结构: {KARMA_PKG_DIR / '__init__.py'}\n"
            f"  请确认 KARMA 源代码已放在项目根的 karma/ 目录下。"
        )
    from karma import KARMAPipeline
    return KARMAPipeline


PROJECT_ALLOWED_TYPES = {
    "DISEASE", "PHENOTYPE", "ANATOMY", "CELL", "ORGANISM",
    "GENE", "PROTEIN", "CHEMICAL_OR_DRUG", "BIOLOGICAL_PROCESS",
    "METHOD", "ENVIRONMENTAL_FACTOR", "ORGANIZATION", "Other",
}

KARMA_FALLBACK_MAP = {
    "DRUG": "CHEMICAL_OR_DRUG",
    "CHEMICAL": "CHEMICAL_OR_DRUG",
    "PATHWAY": "BIOLOGICAL_PROCESS",
    "UNKNOWN": "Other",
}


def map_entity_type(karma_type: Optional[str]) -> str:
    if not karma_type:
        return "Other"
    key = karma_type.strip().upper()
    if key in PROJECT_ALLOWED_TYPES:
        return key
    mapped = KARMA_FALLBACK_MAP.get(key, "Other")
    return mapped if mapped in PROJECT_ALLOWED_TYPES else "Other"


def get_llm_config() -> Dict[str, str]:
    return {
        "api_key": os.getenv("LOCAL_API_KEY", "lm-studio"),
        "base_url": os.getenv("LOCAL_BASE_URL", "http://localhost:1234/v1"),
        "model_name": os.getenv("LOCAL_MODEL", "qwen/qwen3.5-9b"),
    }


def karma_to_kg(result, source_file: str) -> Dict[str, Any]:
    source_file_name = Path(source_file).name
    entities = result.aligned_entities or result.entities or []

    entity_type_map = {}
    for e in entities:
        if e.name:
            entity_type_map[e.name.lower()] = map_entity_type(e.entity_type)

    knowledge_nodes = []
    seen_ids = set()
    for e in entities:
        if not e.name:
            continue
        node_id = e.entity_id or hashlib.md5(e.name.lower().encode()).hexdigest()[:12]
        if node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        knowledge_nodes.append({
            "id": node_id,
            "name": e.name,
            "type": map_entity_type(e.entity_type),
            "description": "",
            "normalized_id": e.normalized_id or "N/A",
            "normalized_name": "",
            "quality": {
                "confidence": 0.5, "clarity": 0.5, "relevance": 0.5,
                "source": "KARMA",
                "has_confidence": False, "has_clarity": False, "has_relevance": False,
                "is_complete": False,
            },
            "evidence_sentence": "",
            "source_files": _karma_source(source_file_name),
            "original_names": list(e.aliases or []),
            "properties": {
                "baseline": "KARMA",
                "karma_original_type": e.entity_type or "Unknown",
            },
            "corrected": False,
            "correction_attempts": 0,
        })

    binary_relations = []
    seen_rel_keys = set()
    for t in (result.integrated_triples or []):
        if not (t.head and t.relation and t.tail):
            continue
        key = (t.head.lower(), t.relation.lower(), t.tail.lower())
        if key in seen_rel_keys:
            continue
        seen_rel_keys.add(key)

        rel_id = hashlib.md5(
            f"{t.head.lower()}|{t.relation.lower()}|{t.tail.lower()}".encode()
        ).hexdigest()[:16]
        binary_relations.append({
            "id": rel_id,
            "head": t.head,
            "relation": t.relation,
            "tail": t.tail,
            "confidence": float(t.confidence or 0.5),
            "clarity": float(t.clarity or 0.5),
            "relevance": float(t.relevance or 0.5),
            "source": "KARMA",
            "evidence_sentence": getattr(t, "evidence", "") or "",
            "head_type": entity_type_map.get(t.head.lower(), "Other"),
            "tail_type": entity_type_map.get(t.tail.lower(), "Other"),
            "properties": {"baseline": "KARMA"},
            "type": "binary",
            "has_confidence": True, "has_clarity": True, "has_relevance": True,
            "is_complete": True,
            "source_files": _karma_source(source_file_name),
            "corrected": False, "correction_attempts": 0, "deleted": False,
        })

    processing_time = 0.0
    agent_times = {}
    error_count = 0
    if result.metrics:
        processing_time = result.metrics.processing_time or 0.0
        agent_times = dict(result.metrics.agent_times or {})
        error_count = result.metrics.error_count or 0

    type_change_stats = {}
    for e in entities:
        if e.entity_type:
            orig = e.entity_type.upper()
            mapped = map_entity_type(e.entity_type)
            if orig != mapped.upper():
                k = f"{orig} -> {mapped}"
                type_change_stats[k] = type_change_stats.get(k, 0) + 1

    return {
        "source_file": source_file_name,
        "metadata": {
            "baseline": "KARMA-Aligned",
            "mode": "karma",
            "original_input": str(source_file),
            "processing_time_seconds": processing_time,
            "agent_times": agent_times,
            "error_count": error_count,
            "type_mapping_stats": type_change_stats,
        },
        "knowledge_nodes": knowledge_nodes,
        "binary_relations": binary_relations,
        "hyperedges": [],
        "statistics": {
            "total_entities": len(knowledge_nodes),
            "total_binary_relations": len(binary_relations),
            "total_hyperedges": 0,
            "processing_time_seconds": processing_time,
            "mode": "karma_baseline",
            "iteration_count": 1,
        },
        "agent_log": [],
    }


def merge_to_global(global_kg: Dict, paper_result: Dict) -> Dict:
    existing_ids = {e.get("id"): i for i, e in enumerate(global_kg.get("knowledge_nodes", []))}
    for e in paper_result.get("knowledge_nodes", []):
        eid = e.get("id")
        if eid and eid in existing_ids:
            idx = existing_ids[eid]
            merge_into(global_kg["knowledge_nodes"][idx], e)
        else:
            set_source_entries(e, get_source_entries(e))
            global_kg["knowledge_nodes"].append(e)
            if eid:
                existing_ids[eid] = len(global_kg["knowledge_nodes"]) - 1

    binary_keys = set()
    for b in global_kg.get("binary_relations", []):
        binary_keys.add((b.get("head", "").lower(),
                         b.get("relation", "").lower(),
                         b.get("tail", "").lower()))
    for b in paper_result.get("binary_relations", []):
        key = (b.get("head", "").lower(),
               b.get("relation", "").lower(),
               b.get("tail", "").lower())
        if key not in binary_keys:
            global_kg["binary_relations"].append(b)
            binary_keys.add(key)
    return global_kg


def run_baseline(input_path, output_dir, kg_global_path, limit=0, pattern="*.md",
                 force=False, file_list=None):
    try:
        KARMAPipeline = _import_karma()
    except ImportError as exc:
        logger.error(str(exc))
        return 1

    llm_cfg = get_llm_config()
    logger.info("=" * 60)
    logger.info("KARMA Baseline Runner (KARMA-Aligned)")
    logger.info("=" * 60)
    logger.info(f"  KARMA pkg   : {KARMA_PKG_DIR}")
    logger.info(f"  LLM base_url: {llm_cfg['base_url']}")
    logger.info(f"  LLM model   : {llm_cfg['model_name']}")
    logger.info(f"  Input       : {input_path}")
    logger.info(f"  Output      : {output_dir}")
    logger.info(f"  Global KG   : {kg_global_path}")
    logger.info("=" * 60)

    logger.info("初始化 KARMA pipeline...")
    try:
        pipeline = KARMAPipeline(
            api_key=llm_cfg["api_key"],
            base_url=llm_cfg["base_url"],
            model_name=llm_cfg["model_name"],
            integration_threshold=0.6,
        )
    except Exception as e:
        logger.error(f"KARMA 初始化失败: {e}")
        return 1

    if input_path.is_file():
        files = [input_path]
    else:
        available = {p.name: p for p in input_path.glob(pattern)}
        if file_list:
            # 显式清单优先：基线必须跑在与其他方法同一个子集上才可比。
            requested = [
                line.strip()
                for line in Path(file_list).read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
            files = [available[name] for name in requested if name in available]
            missing = [name for name in requested if name not in available]
            if missing:
                logger.warning(
                    f"清单里有 {len(missing)} 篇在 {input_path} 找不到（例：{missing[:3]}）"
                )
            logger.info(f"按清单 {file_list} 取 {len(files)} 篇")
        else:
            files = sorted(available.values())
    if limit > 0:
        files = files[:limit]
    if not files:
        logger.error(f"没有找到匹配的文件: {input_path} / {pattern}")
        return 1

    logger.info(f"找到 {len(files)} 篇文献")
    output_dir.mkdir(parents=True, exist_ok=True)
    kg_global_path.parent.mkdir(parents=True, exist_ok=True)

    if kg_global_path.exists() and not force:
        try:
            with open(kg_global_path, "r", encoding="utf-8") as f:
                global_kg = json.load(f)
            logger.info(f"加载已有全局 KG: {len(global_kg.get('knowledge_nodes', []))} 个实体")
        except Exception as e:
            logger.warning(f"加载全局 KG 失败: {e}, 重新开始")
            global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}
    else:
        global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}

    processed_files = set()
    for node in global_kg.get("knowledge_nodes", []):
        for sf in source_file_names(node):
            if sf:
                processed_files.add(sf)
    logger.info(f"已处理 {len(processed_files)} 篇文献")

    success = 0
    failed = 0
    t_batch_start = time.time()

    for i, fp in enumerate(files, 1):
        if not force and fp.name in processed_files:
            logger.info(f"[{i}/{len(files)}] {fp.name} 已处理，跳过")
            continue

        logger.info(f"[{i}/{len(files)}] 处理: {fp.name}")
        t_start = time.time()

        try:
            result = pipeline.process_document(
                str(fp), domain="biomedical", relevance_threshold=0.3,
            )
            paper_result = karma_to_kg(result, str(fp))

            out_file = output_dir / f"{fp.stem}_result.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(paper_result, f, ensure_ascii=False, indent=2)

            global_kg = merge_to_global(global_kg, paper_result)

            temp_path = kg_global_path.with_suffix(".tmp")
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(global_kg, f, ensure_ascii=False, indent=2)
            os.replace(temp_path, kg_global_path)

            elapsed = time.time() - t_start
            stats = paper_result["statistics"]
            type_stats = paper_result["metadata"].get("type_mapping_stats", {})
            type_stats_str = (
                ", ".join(f"{k}({v})" for k, v in list(type_stats.items())[:3])
                if type_stats else "全部类型直接对应（无需映射）"
            )
            logger.info(
                f"  OK entities={stats['total_entities']}, "
                f"binary={stats['total_binary_relations']}, "
                f"hyper=0 (KARMA N/A), time={elapsed:.1f}s"
            )
            logger.info(f"      类型映射: {type_stats_str}")
            success += 1

        except Exception as e:
            logger.error(f"  失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
            continue

    total_elapsed = time.time() - t_batch_start
    logger.info("=" * 60)
    logger.info(f"完成: 成功={success}, 失败={failed}, 耗时={total_elapsed:.1f}s")
    logger.info(f"全局 KG: {kg_global_path}")
    logger.info(f"  - 实体: {len(global_kg['knowledge_nodes'])}")
    logger.info(f"  - 二元关系: {len(global_kg['binary_relations'])}")
    logger.info("  - 超边: 0 (KARMA 不支持)")

    from collections import Counter
    type_counter = Counter(e.get("type", "Unknown") for e in global_kg["knowledge_nodes"])
    logger.info("  - 全局实体类型分布:")
    for t, c in type_counter.most_common():
        logger.info(f"      {t}: {c}")
    logger.info("=" * 60)
    return 0


def main():
    parser = argparse.ArgumentParser(description="KARMA baseline runner")
    parser.add_argument("--input", "-i", default="data/raw/md/")
    parser.add_argument("--output", "-o", default="output/karma_baseline/")
    parser.add_argument("--kg-global-path", dest="kg_global_path",
                        default="data/final/kg_global_KARMA.json")
    parser.add_argument("--limit", "-l", type=int, default=0)
    parser.add_argument("--pattern", "-p", default="*.md")
    parser.add_argument(
        "--file-list", default=None,
        help="显式文件清单（每行一个文件名），例如 config/subset100.txt。"
             "KARMA 本身只支持按目录批跑，用清单才能与其他方法跑在同一子集上。",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    input_path = (PROJECT_ROOT / args.input).resolve()
    output_dir = (PROJECT_ROOT / args.output).resolve()
    kg_global_path = (PROJECT_ROOT / args.kg_global_path).resolve()

    if not input_path.exists():
        logger.error(f"输入路径不存在: {input_path}")
        return 1

    return run_baseline(
        input_path=input_path,
        output_dir=output_dir,
        kg_global_path=kg_global_path,
        limit=args.limit,
        pattern=args.pattern,
        force=args.force,
        file_list=args.file_list,
    )


if __name__ == "__main__":
    sys.exit(main())