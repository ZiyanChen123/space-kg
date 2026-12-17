"""建图阶段：逐篇生成 raw KG。流程为 ingest → chunk → 抽取 → 修正 → 边归一化；不做实体归一化、去重和冲突消解。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import asyncio
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from spacekg.agents.core.cache_identity import endpoint_identity
from spacekg.agents.llm_factory import usage_scope

from .records import PaperRecord, record_partial_reasons, sha256_file
from .storage import RawStore, get_config, resolve_path, write_json

logger = logging.getLogger("kgnext.build")

BUILD_FINGERPRINT_VERSION = "v3-20261105-stable-endpoint"

EXTRACTION_CACHE_VERSION = "extract-20261105-1"

LEGACY_BUILD_FINGERPRINTS = {"v3-20261105-stable-endpoint:3af536e86fc3"}
_EXTRACTION_SOURCES = (
    "src/spacekg/agents/core/extraction.py",
    "src/spacekg/agents/core/relations.py",
    "src/spacekg/agents/core/summarizer.py",
    "src/spacekg/agents/core/annotator.py",
    "src/spacekg/agents/core/chunking.py",
    "src/spacekg/agents/core/ingestion.py",
    "src/spacekg/agents/entity_identity.py",
    "src/spacekg/agents/text_clean.py",
    "src/spacekg/agents/data_types.py",
)

def _processing_seconds(record: PaperRecord) -> float:
    """逐篇处理时间存在 statistics 里；PaperRecord 本身没有该属性。"""
    return float((record.statistics or {}).get("processing_time_seconds", 0.0) or 0.0)

def _split_list(path: Path) -> List[str]:
    return [
        Path(x.strip()).name
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip() and not x.lstrip().startswith("#")
    ]

class BuildPipeline:
    def __init__(
        self,
        *,
        annotator: bool = False,
        summarizer: bool = True,
        iterative: bool = True,
        max_iterations: int = 2,
        paper_timeout: float = 7200.0,
        reuse_extraction: bool = True,
        save_extraction: bool = True,
    ):
        from spacekg.agents.factory import AgentFactory

        self.cfg = get_config()
        self.annotator = annotator
        self.summarizer = summarizer
        self.iterative = iterative
        self.max_iterations = max_iterations
        self.paper_timeout = paper_timeout
        self.reuse_extraction = reuse_extraction
        self.save_extraction = save_extraction
        self.extraction_cache_dir: Path | None = None
        self.extraction_fingerprint = self._extraction_fingerprint()
        self.build_fingerprint = self._build_fingerprint()
        self.pubtator_cache_dir = ROOT / "cache" / "pubtator"
        self._pubtator_manifest = self._load_pubtator_manifest()

        factory = AgentFactory(config=self.cfg)
        self.factory = factory
        self.ingestion = factory.create("ingestion")
        self.chunker = factory.create("chunker")
        self.entity_agent = factory.create("entity_extraction")
        self.relation_agent = factory.create("relation_extraction")
        self.schema_agent = factory.create("schema_alignment")
        self.evaluator = factory.create("evaluator")
        self.summarizer_agent = factory.create("summarizer") if summarizer else None
        self.annotator_agent = (
            factory.create("annotator", position="pre_extraction") if annotator else None
        )
        self.annotator_post_agent = (
            factory.create("annotator", position="post_extraction") if annotator else None
        )
        required = {
            "ingestion": self.ingestion,
            "chunker": self.chunker,
            "entity_extraction": self.entity_agent,
            "relation_extraction": self.relation_agent,
            "schema_alignment": self.schema_agent,
            "evaluator": self.evaluator,
        }
        if summarizer:
            required["summarizer"] = self.summarizer_agent
        if annotator:
            required["annotator_pre"] = self.annotator_agent
            required["annotator_post"] = self.annotator_post_agent
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise RuntimeError(f"failed to construct required agents: {missing}")

    def _build_fingerprint(self) -> str:
        """Identify the pipeline that produced a raw record.

        Resume logic used to compare only the markdown hash, so a raw directory
        written by an older code/config version was silently kept when the same
        100 papers were rebuilt.  The fingerprint makes such records miss and
        get rebuilt even with ``FORCE=0``.
        """
        from spacekg.agents.data_types import PIPELINE_VERSION
        from spacekg.agents.core.evaluation import EVALUATION_VERSION

        cfg = self.cfg
        ev = cfg.get_nested("agent.chain.evaluator") or {}
        parts = [
            BUILD_FINGERPRINT_VERSION,
            str(PIPELINE_VERSION),
            f"annotator={int(self.annotator)}",
            f"summarizer={int(self.summarizer)}",
            f"iterative={int(self.iterative)}",
            f"max_iter={self.max_iterations}",
            f"chunk_size={cfg.get_nested('chunking.chunk_size')}",
            f"relevance={cfg.get_nested('agent.chain.chunker.relevance_threshold')}",
            f"expand_abbrev={cfg.get_nested('ingestion.expand_abbreviations')}",
            f"llm_metadata={cfg.get_nested('ingestion.llm_metadata')}",
            f"sense_merge={cfg.get_nested('deduplication.entity_sense_merge_threshold')}",
            f"entity_max_chunks={cfg.get_nested('entity_extraction.max_chunks')}",
            f"relation_max_chunks={cfg.get_nested('relation_extraction.max_chunks')}",
            f"model={os.getenv('LLM_MODEL', '')}",
            f"model_path={os.getenv('GEN_MODEL_PATH', '')}",
            f"endpoint={endpoint_identity(os.getenv('LLM_BASE_URL', ''))}",
            f"local_model={os.getenv('LOCAL_MODEL', '')}",
            f"entity_temp={cfg.get_nested('entity_extraction.temperature')}",
            f"relation_temp={cfg.get_nested('relation_extraction.temperature')}",
            f"summary_temp={cfg.get_nested('agent.chain.summarizer.temperature')}",
            f"evaluation={EVALUATION_VERSION}",
            f"eval_samples={ev.get('samples', 2)}",
            f"eval_graded={ev.get('graded_verdict', True)}",
            f"extraction={self.extraction_fingerprint}",
        ]
        digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]
        return f"{BUILD_FINGERPRINT_VERSION}:{digest}"

    def _load_pubtator_manifest(self) -> Dict[str, Any]:
        path = self.pubtator_cache_dir / "prefetch_manifest.json"
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    @staticmethod
    def _doi_for_input(input_path: Path) -> str:
        return Path(input_path).stem.replace("_", "/")

    def _pubtator_fingerprint(self, input_path: Path) -> str:
        """按篇哈希 PubTator 标注；manifest 变长不会影响已缓存的论文。"""
        doi = self._doi_for_input(input_path)
        entry = self._pubtator_manifest.get(doi) or {}
        hashed = hashlib.md5(f"doi_{doi}".encode()).hexdigest()[:16]
        ann_path = self.pubtator_cache_dir / f"annotations_{hashed}.json"
        if ann_path.is_file():
            digest = hashlib.sha1(ann_path.read_bytes()).hexdigest()[:12]
            source = "file"
        else:
            digest = hashlib.sha1(
                json.dumps(entry, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:12]
            source = "manifest"
        return f"pub-20261109:{source}:{digest}"

    def _paper_fingerprint(self, input_path: Path, source_sha: str) -> str:
        parts = [
            self.build_fingerprint,
            source_sha,
            self._pubtator_fingerprint(input_path),
        ]
        return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _json_safe(meta: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, value in (meta or {}).items():
            try:
                json.dumps(value, ensure_ascii=False)
            except (TypeError, ValueError):
                continue
            out[key] = value
        return out

    def _extraction_fingerprint(self) -> str:
        """只覆盖抽取相关因素；评估器/阈值/修正轮数变化不影响它。"""
        from spacekg.agents.data_types import PIPELINE_VERSION

        cfg = self.cfg
        parts = [
            EXTRACTION_CACHE_VERSION,
            str(PIPELINE_VERSION),
            f"annotator={int(self.annotator)}",
            f"summarizer={int(self.summarizer)}",
            f"model={os.getenv('LLM_MODEL', '')}",
            f"chunk_size={cfg.get_nested('chunking.chunk_size')}",
            f"min_chunk={cfg.get_nested('chunking.min_chunk_size')}",
            f"relevance={cfg.get_nested('agent.chain.chunker.relevance_threshold')}",
            f"expand_abbrev={cfg.get_nested('ingestion.expand_abbreviations')}",
            f"llm_metadata={cfg.get_nested('ingestion.llm_metadata')}",
            f"entity_max_chunks={cfg.get_nested('entity_extraction.max_chunks')}",
            f"relation_max_chunks={cfg.get_nested('relation_extraction.max_chunks')}",
            f"entity_sense_merge={cfg.get_nested('deduplication.entity_sense_merge_threshold')}",
            f"model_path={os.getenv('GEN_MODEL_PATH', '')}",
            f"endpoint={endpoint_identity(os.getenv('LLM_BASE_URL', ''))}",
            f"local_model={os.getenv('LOCAL_MODEL', '')}",
            f"entity_temp={cfg.get_nested('entity_extraction.temperature')}",
            f"relation_temp={cfg.get_nested('relation_extraction.temperature')}",
            f"summary_temp={cfg.get_nested('agent.chain.summarizer.temperature')}",
            f"summary_max_segments={cfg.get_nested('agent.chain.summarizer.max_segments')}",
            f"summary_min_chars={cfg.get_nested('agent.chain.summarizer.min_process_chars')}",
        ]
        entity_types = cfg.get_nested("entity_types") or {}
        parts.append(
            "entity_types="
            + hashlib.sha1(json.dumps(entity_types, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        )
        parts.append("pubtator=per-paper")
        root = ROOT  # noqa: E402
        for rel in _EXTRACTION_SOURCES:
            path = root / rel
            digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12] if path.is_file() else "missing"
            parts.append(f"{rel}={digest}")
        return f"{EXTRACTION_CACHE_VERSION}:{hashlib.sha1('|'.join(parts).encode('utf-8')).hexdigest()[:12]}"

    def _snapshot_path(self, input_path: Path) -> Path | None:
        if self.extraction_cache_dir is None:
            return None
        return Path(self.extraction_cache_dir) / f"{Path(input_path).stem}.json"

    def _load_extraction_snapshot(self, input_path: Path, source_sha: str) -> Dict[str, Any] | None:
        if not self.reuse_extraction:
            return None
        path = self._snapshot_path(input_path)
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"[extraction-cache] unreadable {path}: {exc}")
            return None
        paper_fp = self._paper_fingerprint(input_path, source_sha)
        if (
            data.get("cache_version") != EXTRACTION_CACHE_VERSION
            or data.get("paper_fingerprint") != paper_fp
            or data.get("source_sha256") != source_sha
            or data.get("partial")
        ):
            return None
        return data

    @staticmethod
    def _partial_reasons(io: Any) -> List[str]:
        """抽取有失败块/漏摘要时，快照不可复用，否则失败会被永久固化。"""
        meta = io.metadata or {}
        reasons: List[str] = []
        if meta.get("entity_extraction_failed_chunks"):
            reasons.append("entity_chunks")
        if (meta.get("relation_extraction_stats") or {}).get("failed_chunk_ids"):
            reasons.append("relation_chunks")
        if int(meta.get("summarizer_missing") or 0):
            reasons.append("summaries")
        if int(meta.get("chunker_failed_batches") or 0):
            reasons.append("chunker")
        if int(meta.get("chunker_truncated_segments") or 0):
            reasons.append("chunker_truncated")
        if int(meta.get("chunker_padded_scores") or 0):
            reasons.append("chunker_padded")
        if meta.get("chunk_truncated"):
            reasons.append("chunk_truncated")
        if meta.get("ingestion_clean_fallback"):
            reasons.append("clean_fallback")
        if meta.get("ingestion_abbrev_fallback"):
            reasons.append("abbrev_fallback")
        return reasons

    def _save_extraction_snapshot(
        self, input_path: Path, source_sha: str, io: Any
    ) -> None:
        if not self.save_extraction:
            return
        partial = self._partial_reasons(io)
        if partial:
            logger.warning(
                "[extraction-cache] %s 抽取不完整（%s），不写快照",
                Path(input_path).name,
                ",".join(partial),
            )
            return
        path = self._snapshot_path(input_path)
        if path is None:
            return
        try:
            payload = {
                "cache_version": EXTRACTION_CACHE_VERSION,
                "extraction_fingerprint": self.extraction_fingerprint,
                "paper_fingerprint": self._paper_fingerprint(input_path, source_sha),
                "pubtator_fingerprint": self._pubtator_fingerprint(input_path),
                "source_sha256": source_sha,
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "metadata": self._json_safe(io.metadata),
                "entities": [e.to_dict() for e in io.entities],
                "binary_relations": [b.to_dict() for b in io.binary_relations],
                "hyperedges": [h.to_dict() for h in io.hyperedges],
                "summaries": list(io.summaries or []),
                "annotated_segments": list(io.annotated_segments or []),
                "relevant_segments": list(io.relevant_segments or []),
                "segments": list(io.segments or []),
            }
            write_json(path, payload)
        except Exception as exc:
            logger.warning(f"[extraction-cache] cannot write {path}: {exc}")

    def _io_from_snapshot(self, input_path: Path, data: Dict[str, Any]) -> Any:
        from spacekg.agents.data_types import BinaryRelation, Hyperedge, IntermediateOutput, KGEntity

        try:
            return self._io_from_snapshot_unchecked(input_path, data)
        except Exception as exc:
            logger.warning(
                "[extraction-cache] %s 快照无法恢复（%s），改为重新抽取",
                Path(input_path).name,
                exc,
            )
            return None

    def _io_from_snapshot_unchecked(self, input_path: Path, data: Dict[str, Any]) -> Any:
        from spacekg.agents.data_types import BinaryRelation, Hyperedge, IntermediateOutput, KGEntity

        io = IntermediateOutput(
            source_file=str(input_path),
            metadata=dict(data.get("metadata") or {}),
        )
        io.entities = [KGEntity.from_dict(x) for x in (data.get("entities") or [])]
        io.normalized_entities = list(io.entities)
        io.binary_relations = [BinaryRelation.from_dict(x) for x in (data.get("binary_relations") or [])]
        io.hyperedges = [Hyperedge.from_dict(x) for x in (data.get("hyperedges") or [])]
        io.aligned_binary = list(io.binary_relations)
        io.final_binary = list(io.binary_relations)
        io.aligned_hyperedges = list(io.hyperedges)
        io.final_hyperedges = list(io.hyperedges)
        io.summaries = list(data.get("summaries") or [])
        io.annotated_segments = list(data.get("annotated_segments") or [])
        io.relevant_segments = list(data.get("relevant_segments") or [])
        io.segments = list(data.get("segments") or [])
        io.metadata["extraction_cache"] = "hit"
        return io

    async def _run(self, agent, io, **kwargs):
        return await agent.process(io, **kwargs) if kwargs else await agent.process(io)

    async def _process(self, input_path: Path) -> PaperRecord:
        """按篇开 token 记账作用域；调用结束后写回该篇的统计。

        LLM 客户端是工厂缓存的共享实例，token 只能靠上下文归集，
        计数本身在 ``llm_factory.make_usage_callback`` 里累加。
        """
        with usage_scope() as usage:
            record = await self._process_paper(input_path)
        stats = record.statistics
        stats["prompt_tokens"] = int(usage["prompt"])
        stats["completion_tokens"] = int(usage["completion"])
        stats["total_tokens"] = int(usage["total"])
        stats["llm_calls"] = int(usage["calls"])
        return record

    async def _extract(self, input_path: Path):
        """抽取上游：导入 → 切块 → 标注 → 摘要 → 实体 → 关系/超边。"""
        from spacekg.agents.data_types import IntermediateOutput

        io = IntermediateOutput(
            source_file=str(input_path),
            metadata={
                "domain": "space_biology",
                "mode": "agent" if self.iterative else "direct",
                "is_agent": self.iterative,
                "enable_correction": self.iterative,
                "enable_conflict": False,
                "enable_dedup": False,
                "no_summarizer": not self.summarizer,
                "no_annotator": not self.annotator,
                "skipped": False,
                "skip_reason": "",
                "doi": input_path.stem.replace("_", "/"),
                "flow": "decoupled",
                "normalization": "pending",
            },
        )

        stages: List[Dict[str, Any]] = []

        def mark(name: str, t0: float, **extra):
            stages.append({"stage": name, "seconds": round(time.time() - t0, 3), **extra})

        t0 = time.time()
        io = await self._run(self.ingestion, io)
        mark("ingestion", t0)

        t0 = time.time()
        io = await self._run(self.chunker, io)
        mark("chunker", t0, segments=len(io.segments), relevant=len(io.relevant_segments))
        if not io.relevant_segments and io.segments:
            raise RuntimeError("no relevant segments after chunking")

        if self.annotator_agent is not None:
            t0 = time.time()
            io = await self._run(self.annotator_agent, io)
            mark("pubtator", t0, annotated=len(io.annotated_segments))

        if self.summarizer_agent is not None:
            t0 = time.time()
            io = await self._run(self.summarizer_agent, io)
            mark("summarizer", t0, summaries=len(io.summaries))

        t0 = time.time()
        io = await self._run(self.entity_agent, io)
        mark("entity_extraction", t0, entities=len(io.entities))
        if not io.entities:
            raise RuntimeError("no entities extracted")
        if self.annotator_post_agent is not None:
            t0 = time.time()
            io = await self._run(self.annotator_post_agent, io)
            mark("post_annotator", t0)

        t0 = time.time()
        io = await self._run(self.relation_agent, io)
        io.aligned_binary = list(io.binary_relations)
        io.aligned_hyperedges = list(io.hyperedges)
        io.final_binary = list(io.binary_relations)
        io.final_hyperedges = list(io.hyperedges)
        mark(
            "relation_extraction",
            t0,
            binary=len(io.binary_relations),
            hyperedges=len(io.hyperedges),
        )
        return io, stages

    async def _process_paper(self, input_path: Path) -> PaperRecord:
        from spacekg.agents.core.kg_integrity import consolidate_io

        source_sha = sha256_file(input_path)
        snapshot = self._load_extraction_snapshot(input_path, source_sha)
        io = self._io_from_snapshot(input_path, snapshot) if snapshot is not None else None
        if io is not None:
            stages: List[Dict[str, Any]] = [
                {
                    "stage": "extraction_cache",
                    "seconds": 0.0,
                    "entities": len(io.entities),
                    "binary": len(io.binary_relations),
                    "hyperedges": len(io.hyperedges),
                }
            ]
        else:
            io, stages = await self._extract(input_path)
            self._save_extraction_snapshot(input_path, source_sha, io)

        def mark(name: str, t0: float, **extra):
            stages.append({"stage": name, "seconds": round(time.time() - t0, 3), **extra})

        if self.iterative:
            io = await self._repair(io, stages)

        if self.schema_agent is not None:
            t0 = time.time()
            io = await self._run(self.schema_agent, io)
            mark("binary_edge_normalization", t0)

        t0 = time.time()
        integrity = consolidate_io(io)
        io.metadata["integrity_stats"] = integrity.as_dict()
        mark("integrity", t0, merged_groups=integrity.merged_entity_groups)

        io.metadata["enable_correction"] = False
        t0 = time.time()
        io = await self._run(self.evaluator, io)
        mark("evaluator_final", t0)

        io.processing_time = sum(s["seconds"] for s in stages) if stages else 0.0
        io.agent_log = stages
        record = PaperRecord.from_io(io, str(input_path), source_sha)
        record.statistics["build_fingerprint"] = self.build_fingerprint
        record.statistics["paper_fingerprint"] = self._paper_fingerprint(input_path, source_sha)
        record.statistics["pubtator_fingerprint"] = self._pubtator_fingerprint(input_path)
        record.statistics["extraction_cache"] = (io.metadata or {}).get("extraction_cache", "miss")
        return record

    async def _repair(self, io, stages: List[Dict[str, Any]]):
        """两级修正：块级重抽取（合并）→ 对象级修正（最多 ``max_iterations`` 轮）。

        块级只对平均质量低于 0.5 的块重抽；重抽结果按**来源**与原结果合并，
        不整块替换——跨块实体在别的块里的证据必须保留。
        对象级每轮由评估智能体给出动作，没有动作即停止。最终标签由调用方在
        schema/integrity 之后以关闭修正的方式重新判分。
        """
        t0 = time.time()

        io.metadata["enable_correction"] = False
        io = await self._run(self.evaluator, io)

        low = []
        total_items = 0
        for chunk_id, q in (io.chunk_quality or {}).items():
            n_items = sum(
                int(q.get(k, 0)) for k in ("entity_count", "relation_count", "hyperedge_count")
            )
            total_items += n_items
            if n_items > 0 and q.get("overall", 1.0) < 0.5:
                low.append(chunk_id)
        eval_stats = (io.metadata or {}).get("evaluation_stats") or {}
        eval_failed = int(eval_stats.get("evaluation_failed") or 0)
        if low and eval_failed and total_items and eval_failed >= total_items:
            logger.warning(
                "evaluation failed for %s/%s items; skip block-level re-extraction",
                eval_failed,
                total_items,
            )
            low = []

        block_rounds = 0
        if low:
            diagnosis = "Low-quality chunks: " + ", ".join(str(c) for c in low)
            for agent in (self.entity_agent, self.relation_agent):
                if hasattr(agent, "set_diagnosis"):
                    agent.set_diagnosis(diagnosis)
            io = await self._run(self.entity_agent, io, target_chunk_ids=low, diagnosis=diagnosis)
            io = await self._run(self.relation_agent, io, target_chunk_ids=low, diagnosis=diagnosis)
            io.aligned_binary = list(io.binary_relations)
            io.aligned_hyperedges = list(io.hyperedges)
            for agent in (self.entity_agent, self.relation_agent):
                if hasattr(agent, "clear_diagnosis"):
                    agent.clear_diagnosis()
            io = await self._run(self.evaluator, io)
            block_rounds = 1

        io.metadata["enable_correction"] = True
        rounds = max(0, int(self.max_iterations))
        done = 0
        for _ in range(rounds):
            io = await self._run(self.evaluator, io)
            done += 1
            actions = (io.metadata.get("evaluation_stats") or {}).get("actions") or {}
            if not (actions.get("corrected") or actions.get("deleted")):
                break
        io.iteration_count = done
        stages.append(
            {
                "stage": "repair",
                "seconds": round(time.time() - t0, 3),
                "block_rounds": block_rounds,
                "low_quality_chunks": len(low),
                "rounds": done,
                "max_rounds": rounds,
            }
        )
        return io

    def _new_pipeline(self) -> "BuildPipeline":
        """同配置的新一套 agent；并发跑论文时每个并发位独立，避免逐篇状态互串。"""
        return BuildPipeline(
            annotator=self.annotator,
            summarizer=self.summarizer,
            iterative=self.iterative,
            max_iterations=self.max_iterations,
            paper_timeout=self.paper_timeout,
            reuse_extraction=self.reuse_extraction,
            save_extraction=self.save_extraction,
        )

    async def run_paper(self, input_path: str | Path) -> PaperRecord:
        path = Path(input_path)
        return await asyncio.wait_for(self._process(path), timeout=self.paper_timeout)

    async def run_batch(
        self,
        input_dir: str | Path,
        out_dir: str | Path,
        *,
        file_list: str | Path | None = None,
        limit: int = 0,
        pattern: str = "*.md",
        force: bool = False,
        dry_run: bool = False,
        papers_concurrency: int = 1,
    ) -> Dict[str, Any]:
        input_dir = Path(input_dir)
        out_dir = Path(out_dir)
        self.extraction_cache_dir = out_dir.parent.parent / "extraction" / out_dir.name
        self.reuse_extraction = bool(self.reuse_extraction) and not force
        store = RawStore(out_dir)
        if file_list:
            names = _split_list(Path(file_list))
            files = [input_dir / n for n in names]
            missing = [p.name for p in files if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"missing inputs ({len(missing)}): {missing[:5]}")
            if limit:
                files = files[:limit]
        else:
            files = sorted(input_dir.glob(pattern))
            if limit:
                files = files[:limit]
        if not files:
            raise RuntimeError(f"no input files in {input_dir}")

        n_conc = max(1, min(int(papers_concurrency), len(files)))
        summary = {
            "flow": "build",
            "input": str(input_dir),
            "out": str(out_dir),
            "total_files": len(files),
            "completed": 0,
            "skipped": 0,
            "failed": 0,
            "failed_papers": [],
            "partial": 0,
            "partial_papers": [],
            "annotator": self.annotator,
            "summarizer": self.summarizer,
            "iterative": self.iterative,
            "build_fingerprint": self.build_fingerprint,
            "extraction_fingerprint": self.extraction_fingerprint,
            "extraction_cache_dir": str(self.extraction_cache_dir or ""),
            "extraction_cache": {"hit": 0, "miss": 0},
            "papers_concurrency": n_conc,
            "total_tokens": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_processing_seconds": 0.0,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if dry_run:
            summary["dry_run"] = True
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return summary

        t_all = time.time()
        todo: List[tuple] = []
        for i, path in enumerate(files, 1):
            out = store.path_for(path.stem)
            if out.is_file() and not force:
                try:
                    old = store.load(path.stem)
                    source_sha = sha256_file(path)
                    same_input = old.source_sha256 == source_sha
                    same_pipeline = (
                        (old.statistics or {}).get("build_fingerprint") == self.build_fingerprint
                    )
                    paper_fp = self._paper_fingerprint(path, source_sha)
                    same_paper = (
                        (old.statistics or {}).get("paper_fingerprint") == paper_fp
                    )
                    stale = record_partial_reasons(old)
                    if stale:
                        print(
                            f"[{i}/{len(files)}] rebuild {path.name}: previous record incomplete "
                            f"({','.join(stale)})"
                        )
                        todo.append((i, path))
                        continue
                    if same_input and same_pipeline and same_paper:
                        summary["skipped"] += 1
                        print(f"[{i}/{len(files)}] skip {path.name}")
                        continue
                    if same_input and same_pipeline and not same_paper:
                        print(
                            f"[{i}/{len(files)}] rebuild {path.name}: "
                            "per-paper PubTator fingerprint changed"
                        )
                    if same_input and not same_pipeline:
                        legacy_fp = str((old.statistics or {}).get("build_fingerprint") or "")
                        can_legacy = (
                            os.getenv("REUSE_LEGACY_FINGERPRINT", "0").strip().lower()
                            in {"1", "true", "yes"}
                            and legacy_fp in LEGACY_BUILD_FINGERPRINTS
                            and not (old.statistics or {}).get("paper_fingerprint")
                        )
                        if can_legacy:
                            old.statistics = dict(old.statistics or {})
                            old.statistics["build_fingerprint"] = self.build_fingerprint
                            old.statistics["paper_fingerprint"] = paper_fp
                            old.statistics["pubtator_fingerprint"] = self._pubtator_fingerprint(path)
                            store.save(path.stem, old)
                            summary["skipped"] += 1
                            print(
                                f"[{i}/{len(files)}] skip {path.name} "
                                "(legacy fingerprint migrated; per-paper PubTator unchanged)"
                            )
                            continue
                        print(f"[{i}/{len(files)}] rebuild {path.name}: build fingerprint changed")
                except Exception:
                    pass
            todo.append((i, path))

        async def process_one(pipe: "BuildPipeline", i: int, path: Path) -> None:
            print(f"[{i}/{len(files)}] build {path.name}")
            try:
                rec = await pipe.run_paper(path)
                reasons = record_partial_reasons(rec)
                if reasons:
                    rec.statistics["partial"] = True
                    rec.statistics["partial_reasons"] = reasons
                await asyncio.to_thread(store.save, path.stem, rec)
                summary["completed"] += 1
                summary["total_tokens"] += int(rec.statistics.get("total_tokens", 0) or 0)
                summary["total_prompt_tokens"] += int(rec.statistics.get("prompt_tokens", 0) or 0)
                summary["total_completion_tokens"] += int(
                    rec.statistics.get("completion_tokens", 0) or 0
                )
                cache_state = str(rec.statistics.get("extraction_cache") or "miss")
                summary["extraction_cache"][cache_state] = summary["extraction_cache"].get(cache_state, 0) + 1
                summary["total_processing_seconds"] += _processing_seconds(rec)
                if reasons:
                    summary["partial"] += 1
                    summary["partial_papers"].append({"file": path.name, "reasons": reasons})
                print(
                    f"  ok {path.name}: entities={len(rec.entities)} "
                    f"binary={len(rec.binary_relations)} hyper={len(rec.hyperedges)} "
                    f"tokens={rec.statistics.get('total_tokens', 0)} "
                    f"extraction={rec.statistics.get('extraction_cache', 'miss')}"
                )
            except Exception as exc:
                summary["failed"] += 1
                summary["failed_papers"].append({"file": path.name, "error": str(exc)})
                stale = out_dir / f"{path.stem}.json"
                if stale.exists():
                    try:
                        stale.replace(out_dir / f"{path.stem}.failed.json")
                    except OSError:
                        pass
                write_json(
                    out_dir / f"{path.stem}.error.json",
                    {"file": path.name, "error": str(exc), "time": time.time()},
                )
                print(f"  FAILED {path.name}: {exc}")

        if n_conc == 1:
            for i, path in todo:
                await process_one(self, i, path)
        else:
            print(f"[build] papers_concurrency={n_conc}")
            queue: "asyncio.Queue[tuple]" = asyncio.Queue()
            for item in todo:
                queue.put_nowait(item)
            pipes = [self] + [self._new_pipeline() for _ in range(n_conc - 1)]
            for pipe in pipes:
                pipe.extraction_cache_dir = self.extraction_cache_dir

            async def worker(pipe: "BuildPipeline") -> None:
                while True:
                    try:
                        i, path = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    await process_one(pipe, i, path)

            await asyncio.gather(*(worker(p) for p in pipes))
        summary["elapsed_seconds"] = round(time.time() - t_all, 1)
        summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        corpus = list(store.iter_records())
        summary["run_total_tokens"] = int(summary.get("total_tokens", 0) or 0)
        summary["corpus_papers"] = len(corpus)
        summary["corpus_prompt_tokens"] = sum(
            int((r.statistics or {}).get("prompt_tokens", 0) or 0) for r in corpus
        )
        summary["corpus_completion_tokens"] = sum(
            int((r.statistics or {}).get("completion_tokens", 0) or 0) for r in corpus
        )
        summary["corpus_total_tokens"] = sum(
            int((r.statistics or {}).get("total_tokens", 0) or 0) for r in corpus
        )
        summary["corpus_processing_seconds"] = round(
            sum(_processing_seconds(r) for r in corpus), 1
        )
        store.write_summary(summary)
        return summary
