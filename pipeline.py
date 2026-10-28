#!/usr/bin/env python
"""
pipeline.py — Unified Knowledge Graph Construction Entry Point

Direct 模式: 提取 → 直接输出（无任何修正）
Agent 模式: 提取 → 块级质量检查 → 低质量块重新提取 → 精粒度修正 → 输出

Usage:
  python pipeline.py --direct -i paper.md -o result.json
  python pipeline.py --batch --direct -i data/raw/md/ -o output/ --limit 10
"""

import os
import sys
import json
import time
import asyncio
import argparse
import logging
import gc
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from agent.config import PipelineConfig
from agent import KGOrchestrator
from agent.data_types import (
    PROVENANCE_SCHEMA_VERSION,
    PIPELINE_VERSION,
    code_revision,
    get_source_entries,
    merge_into,
    set_source_entries,
    source_file_names,
)

from agent.logging_utils import (
    setup_logging,
    print_header,
    print_success,
    print_error,
    print_info,
    print_stats,
)
from src.kgstore import SQLiteKGStore, is_db_path, load_kg  # noqa: E402


def _hms(seconds: float) -> str:
    """秒数 → ``3d15h57m`` / ``2h03m`` / ``45s``，给人看的时长。"""
    s = int(max(0.0, seconds))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d:
        return f"{d}d{h:02d}h{m:02d}m"
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _write_summary(path: Path, summary: Dict) -> None:
    """写 ``batch_summary.json``。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def _progress_label(
    cache_suffix: str,
    mode: str,
    max_iterations: int,
    no_summarizer: bool,
    no_annotator: bool,
    no_conflict: bool,
    no_dedup: bool,
) -> str:
    """进度条上的**配置**标签。

    组名优先取缓存后缀（它就是这个配置的唯一标识，如 ``abl_P3_direct_nosum_...``）；
    其余开关依次拼在后面，一眼可辨当前是哪一组。
    """
    group = ""
    if cache_suffix:
        parts = cache_suffix.split("_")
        group = parts[1] if len(parts) > 1 and parts[0] == "abl" else cache_suffix
    bits = [group or ("agent" if mode == "agent" else "direct")]
    if mode == "agent" and max_iterations:
        bits.append(f"iter{max_iterations}")
    bits.append("nosum" if no_summarizer else "sum")
    bits.append("noann" if no_annotator else "ann")
    bits.append("noconf" if no_conflict else "conf")
    bits.append("nodedup" if no_dedup else "dedup")
    return " ".join(bits)


def _resolve_input_files(input_dir: str, pattern: str, limit: int, file_list: str, logger) -> list:
    """解析本次要处理的输入文件清单。

    ``run_batch`` 与 ``run_assemble_only`` 必须解析出**同一份**清单（前者按清单抽，
    后者按清单核缓存），所以抽成一个函数，不各写一遍。
    """
    in_path = Path(input_dir)
    if not in_path.exists():
        logger.error(f"Directory not found: {input_dir}")
        return []

    available = {p.name: p for p in in_path.glob(pattern)}
    if file_list:
        requested = [
            line.strip()
            for line in Path(file_list).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        files = [available[name] for name in requested if name in available]
        missing = [name for name in requested if name not in available]
        if missing:
            logger.warning(
                f"{len(missing)} file(s) from {file_list} are not present in {input_dir} "
                f"(e.g. {missing[:3]})"
            )
        logger.info(f"Using explicit file list {file_list}: {len(files)} files")
    else:
        files = sorted(available.values())
    if limit > 0:
        files = files[:limit]
    return files


def _stamp_properties(md: Dict, cache_suffix: str, rebuild_source: str = None) -> None:
    """写 ``metadata.properties``：打开全局图即可判断它出自哪版代码、什么产出方式。

    全部 setdefault —— 拼装过程中这个文件会被反复重写，"第一次写下的产出方式"才是真相。
    """
    properties = md.setdefault("properties", {})
    properties.setdefault("pipeline_version", PIPELINE_VERSION)
    properties.setdefault("code_revision", code_revision())
    properties.setdefault("built_at", datetime.now().isoformat(timespec="seconds"))
    properties.setdefault("rebuild_source", rebuild_source or "per_paper_extraction")
    if cache_suffix:
        properties.setdefault("cache_suffix", cache_suffix)


def merge_paper_to_global(global_kg: Dict, paper_result: Dict) -> Dict:
    source_file = paper_result.get("source_file", "")

    # 统一来源形态为嵌套 source_files：新写与并入分支落盘的都是同一种结构。
    for bucket in ("knowledge_nodes", "binary_relations", "hyperedges"):
        for item in paper_result.get(bucket, []) or []:
            if isinstance(item, dict):
                set_source_entries(item, get_source_entries(item))

    if source_file:
        for node in global_kg.get("knowledge_nodes", []):
            if source_file in source_file_names(node):
                return global_kg

    existing_ids = {e.get("id"): i for i, e in enumerate(global_kg.get("knowledge_nodes", []))}
    for e in paper_result.get("knowledge_nodes", []):
        eid = e.get("id")
        if eid and eid in existing_ids:
            idx = existing_ids[eid]
            existing = global_kg["knowledge_nodes"][idx]
            # 来源必须成对合并：只并 source_files 会让 chunk 编号集合与文件集合来自
            # 不同文档，(file, chunk_id) 配对失效，无法回溯原文。
            merge_into(existing, e)
            existing["occurrences"] = existing.get("occurrences", 1) + e.get("occurrences", 1)
        else:
            global_kg["knowledge_nodes"].append(e)
            if eid:
                existing_ids[eid] = len(global_kg["knowledge_nodes"]) - 1

    binary_index = {}
    for i, b in enumerate(global_kg.get("binary_relations", [])):
        key = (b.get("head", "").lower(), b.get("relation", "").lower(), b.get("tail", "").lower())
        binary_index.setdefault(key, i)
    for b in paper_result.get("binary_relations", []):
        key = (b.get("head", "").lower(), b.get("relation", "").lower(), b.get("tail", "").lower())
        if key in binary_index:
            # 同一 (head, relation, tail) 来自另一篇文档：并入来源而不是丢弃
            merge_into(global_kg["binary_relations"][binary_index[key]], b)
        else:
            global_kg["binary_relations"].append(b)
            binary_index[key] = len(global_kg["binary_relations"]) - 1

    hyper_seen: Dict[str, Dict[str, int]] = {}
    for i, h in enumerate(global_kg.get("hyperedges", [])):
        nodes = sorted([str(n).lower() for n in h.get("entities", [])])
        key = "|".join(nodes)
        hyper_seen.setdefault(key, {}).setdefault(h.get("description", ""), i)
    for h in paper_result.get("hyperedges", []):
        nodes = sorted([str(n).lower() for n in h.get("entities", [])])
        key = "|".join(nodes)
        desc = h.get("description", "")
        idx = hyper_seen.get(key, {}).get(desc)
        if idx is not None:
            merge_into(global_kg["hyperedges"][idx], h)
        else:
            global_kg["hyperedges"].append(h)
            hyper_seen.setdefault(key, {})[desc] = len(global_kg["hyperedges"]) - 1

    paper_meta = paper_result.get("metadata", {}) or {}
    paper_conflict = paper_meta.get("conflict_stats") or {}
    if paper_conflict:
        metadata = global_kg.setdefault("metadata", {})
        aggregate = metadata.setdefault("conflict_stats", {})
        for key, value in paper_conflict.items():
            if isinstance(value, (int, float)):
                aggregate[key] = aggregate.get(key, 0) + value
    metadata = global_kg.setdefault("metadata", {})
    metadata["papers_merged"] = metadata.get("papers_merged", 0) + 1

    return global_kg


class Pipeline:
    def __init__(self, verbose: bool = False, kg_global_path: str = None):
        setup_logging(verbose=verbose, log_file="logs/pipeline.log")
        self.logger = logging.getLogger("Pipeline")
        self.config = PipelineConfig()
        self.verbose = verbose
        # 默认值来自 config/pipeline.yaml 的 paths.final_kg（现已切到 SQLite）。
        # 显式传入 .json 时仍走原 JSON 读写分支，旧命令行为不变。
        self.kg_global_path = kg_global_path or str(self.config.path("final_kg"))

    async def run_paper(
        self,
        input_path: str,
        output_path: str = None,
        domain: str = "space_biology",
        mode: str = "direct",
        max_iterations: int = None,
        force: bool = False,
        no_correction: bool = False,
        no_conflict: bool = False,
        no_dedup: bool = False,
        no_summarizer: bool = False,
        no_annotator: bool = False,
        timeout_seconds: int = 3600,
        cache_suffix: str = None,
    ) -> Dict:
        if cache_suffix:
            os.environ["CACHE_SUFFIX"] = cache_suffix
        else:
            os.environ.pop("CACHE_SUFFIX", None)

        orch = KGOrchestrator(kg_global_path=self.kg_global_path)
        try:
            return await asyncio.wait_for(
                orch.run_pipeline(
                    input_path,
                    domain,
                    output_path,
                    force,
                    max_iterations,
                    mode,
                    no_correction=no_correction,
                    no_conflict=no_conflict,
                    no_dedup=no_dedup,
                    no_summarizer=no_summarizer,
                    no_annotator=no_annotator,
                ),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError:
            self.logger.error(f"TIMEOUT after {timeout_seconds}s: {Path(input_path).name}")
            raise RuntimeError(
                f"Pipeline timeout after {timeout_seconds}s for {Path(input_path).name}"
            )
        finally:
            if hasattr(orch, "agents") and "normalization" in orch.agents:
                norm_agent = orch.agents["normalization"]
                if hasattr(norm_agent, "shutdown"):
                    try:
                        await norm_agent.shutdown()
                        self.logger.debug("NormalizationAgent shutdown completed")
                    except Exception as e:
                        self.logger.warning(f"NormalizationAgent shutdown error: {e}")
            os.environ.pop("CACHE_SUFFIX", None)

    async def run_batch(
        self,
        input_dir: str,
        output_dir: str,
        domain: str = "space_biology",
        pattern: str = "*.md",
        limit: int = 0,
        mode: str = "direct",
        max_iterations: int = None,
        force: bool = False,
        run_dedup: bool = True,
        no_correction: bool = False,
        no_conflict: bool = False,
        no_dedup: bool = False,
        no_summarizer: bool = False,
        no_annotator: bool = False,
        paper_timeout: int = 3600,
        cache_suffix: str = None,
        file_list: str = None,
        write_paper_outputs: bool = True,
        conflict_mode: str = None,
        rebuild_source: str = None,
    ) -> Dict:
        files = _resolve_input_files(input_dir, pattern, limit, file_list, self.logger)
        if not files:
            self.logger.warning(f"No files matching {pattern} in {input_dir}")
            return {}

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        kg_global_path = (
            Path(self.kg_global_path) if self.kg_global_path else Path("data/final/kg_global.db")
        )
        kg_global_path.parent.mkdir(parents=True, exist_ok=True)
        db_mode = is_db_path(kg_global_path)
        store: Optional[SQLiteKGStore] = None
        global_kg = {}

        if db_mode:
            store = SQLiteKGStore(kg_global_path)
            if force and not store.is_empty():
                self.logger.info("Force mode: resetting global KG database")
                store.replace_all({})
        elif kg_global_path.exists() and not force:
            try:
                global_kg = load_kg(kg_global_path)
                self.logger.info(
                    f"Loaded existing global KG with {len(global_kg.get('knowledge_nodes', []))} entities"
                )
            except Exception as e:
                self.logger.warning(f"Failed to load global KG: {e}, starting fresh")
                global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}
        else:
            global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}

        processed_files = set()

        def _remember_source(sf: str) -> None:
            if sf:
                processed_files.add(sf)
                processed_files.add(Path(sf).name)

        if db_mode:
            for sf in store.all_source_files():
                _remember_source(sf)
        else:
            for bucket in ("knowledge_nodes", "binary_relations", "hyperedges"):
                for item in global_kg.get(bucket, []):
                    for sf in source_file_names(item):
                        _remember_source(sf)

        self.logger.info(f"Already processed {len(processed_files)} files in global KG")

        mode_label = "Direct" if mode == "direct" else f"Agent (max_iter={max_iterations})"
        self.logger.info(
            f"Batch: {len(files)} files, mode={mode_label}, force={force}, run_dedup={run_dedup}, timeout={paper_timeout}s"
        )
        if cache_suffix:
            self.logger.info(f"Cache suffix: {cache_suffix}")

        results = []
        failed_papers = []
        paper_files = []
        skipped = 0
        batch_start = time.time()

        # 每行进度都带上**配置标签**：后台跑时进度条是关掉的（见下），
        # 日志里就只剩这行能说明"现在是哪一组、什么配置"。
        label = _progress_label(
            cache_suffix, mode, max_iterations, no_summarizer, no_annotator, no_conflict, no_dedup
        )

        from tqdm import tqdm

        # disable=None 表示"非 TTY 自动关闭"：后台跑时 stderr 指向日志文件，tqdm 的 \r
        # 回退在文件里不会擦除，会和紧随其后的日志行粘成一坨，日志没法读；
        # 交互式终端下仍然正常显示。
        pbar = tqdm(
            total=len(files),
            desc=f"Processing papers [{label}]",
            unit="paper",
            leave=False,
            ncols=80,
            disable=None,
        )

        def log_progress(done: int) -> None:
            """每跑完一篇往日志写一行进度。

            进度条在后台跑时是关掉的，这行就是日志里唯一的"整体进度"来源；
            check.sh 也靠单篇 KG 的 processing_time_seconds 出耗时报表。
            """
            elapsed = time.time() - batch_start
            avg = elapsed / max(1, done)
            self.logger.info(
                f"  progress [{label}] {done}/{len(files)}  elapsed={_hms(elapsed)}  "
                f"avg={avg:.0f}s/paper  eta={_hms(avg * (len(files) - done))}"
            )

        for i, fp in enumerate(files, 1):
            if not force and fp.name in processed_files:
                self.logger.info(f"[{i}/{len(files)}] {fp.name} already processed, skipping")
                skipped += 1
                pbar.update(1)
                continue

            self.logger.info(f"[{i}/{len(files)}] {fp.name}")
            out_file = out_path / f"{fp.stem}_result.json"

            try:
                r = await self.run_paper(
                    str(fp),
                    str(out_file) if write_paper_outputs else None,
                    domain,
                    mode,
                    max_iterations,
                    force,
                    no_correction=no_correction,
                    no_conflict=no_conflict,
                    no_dedup=no_dedup,
                    no_summarizer=no_summarizer,
                    no_annotator=no_annotator,
                    timeout_seconds=paper_timeout,
                    cache_suffix=cache_suffix,
                )
                results.append(r)
                paper_files.append(out_file)

                if db_mode:
                    store.merge_paper(r)
                    # 溯源戳必须在这里补：批处理模式下全局图由 run_batch 自己维护，而
                    # KGOrchestrator._stamp_global_metadata 只在"跑全局去重"那条路径上被调用，
                    # 于是 --no-dedup 的组写出的全局 KG 里不会有 cache_suffix。
                    md = store.get_metadata()
                    md["cache_suffix"] = cache_suffix or ""
                    md["provenance_schema"] = PROVENANCE_SCHEMA_VERSION
                    _stamp_properties(md, cache_suffix, rebuild_source)
                    store.set_metadata(md)
                    counts = store.counts()
                    self.logger.info(
                        f"Global KG updated: {counts['knowledge_nodes']} entities "
                        f"({counts['binary_relations']} binary / {counts['hyperedges']} hyper)"
                    )
                else:
                    global_kg = merge_paper_to_global(global_kg, r)
                    md = global_kg.setdefault("metadata", {})
                    md["cache_suffix"] = cache_suffix or ""
                    md["provenance_schema"] = PROVENANCE_SCHEMA_VERSION
                    _stamp_properties(md, cache_suffix, rebuild_source)
                    temp_path = kg_global_path.with_suffix(".tmp")
                    with open(temp_path, "w", encoding="utf-8") as f:
                        json.dump(global_kg, f, ensure_ascii=False, indent=2)
                    os.replace(temp_path, kg_global_path)
                    self.logger.info(
                        f"Global KG updated: {len(global_kg['knowledge_nodes'])} entities"
                    )

                s = r.get("statistics", {})
                self.logger.info(
                    f"  OK entities={s.get('total_entities', 0)}, "
                    f"binary={s.get('total_binary_relations', 0)}, "
                    f"hyper={s.get('total_hyperedges', 0)}, "
                    f"mode={s.get('mode', 'unknown')}, "
                    f"time={s.get('processing_time_seconds', 0):.1f}s"
                )

            except asyncio.CancelledError:
                self.logger.error(f"CANCELLED: {fp.name}")
                failed_papers.append({"file": fp.name, "error": "Cancelled"})
                pbar.update(1)
                continue
            except Exception as e:
                error_msg = str(e)
                self.logger.error(f"FAILED: {error_msg}")

                error_file = out_path / f"{fp.stem}_error.json"
                try:
                    with open(error_file, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "file": fp.name,
                                "error": error_msg,
                                "timestamp": datetime.now().isoformat(),
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )
                except Exception as write_err:
                    self.logger.warning(f"Failed to write error file: {write_err}")

                failed_papers.append(
                    {
                        "file": fp.name,
                        "error": error_msg,
                    }
                )
                pbar.update(1)
                log_progress(i)
                continue

            pbar.update(1)
            log_progress(i)

            if i % 10 == 0:
                gc.collect()

        pbar.close()

        summary = {
            "timestamp": datetime.now().isoformat(),
            "mode": mode_label,
            "total_files": len(files),
            "completed": len(results),
            "skipped": skipped,
            "failed": len(failed_papers),
            # 墙钟时间：check.sh 的耗时报表直接读它
            "elapsed_seconds": round(time.time() - batch_start, 1),
            "kg_global_path": str(kg_global_path),
            "failed_papers": failed_papers,
            "cache_suffix": cache_suffix,
        }
        # 先落一份：万一后面的全局去重崩了，批次本身的结果也已经在盘上
        summary_path = out_path / "batch_summary.json"
        _write_summary(summary_path, summary)
        self.logger.info(f"Batch summary: {summary_path}")

        effective_conflict = conflict_mode or ("skip" if no_conflict else "llm")
        if run_dedup and not no_dedup and results:
            self.logger.info("All papers processed. Running global deduplication...")
            orch = KGOrchestrator(kg_global_path=str(kg_global_path))
            orch._load_global_kg()
            try:
                dedup_result = await orch._run_global_dedup(conflict_mode=effective_conflict)
                self.logger.info(f"Global dedup completed: {len(dedup_result)} merges")
                summary["dedup_merges"] = len(dedup_result)
                summary["conflict_mode"] = effective_conflict
                # 判定缓存与冲突档位由 _run_global_dedup 写进全局图 metadata，这里回读
                # 一次放进 summary，重建脚本就不必再解析整个大图。
                try:
                    if db_mode and store is not None:
                        props = store.get_metadata().get("properties") or {}
                    else:
                        props = (load_kg(kg_global_path).get("metadata") or {}).get(
                            "properties"
                        ) or {}
                    summary["conflict_stage"] = props.get("conflict_stage")
                    summary["llm_verdicts"] = props.get("llm_verdicts")
                except Exception as read_err:
                    self.logger.warning(f"Failed to read back verdict stats: {read_err}")
            finally:
                if hasattr(orch, "agents") and "normalization" in orch.agents:
                    norm_agent = orch.agents["normalization"]
                    if hasattr(norm_agent, "shutdown"):
                        try:
                            await norm_agent.shutdown()
                        except Exception as e:
                            self.logger.warning(f"Global dedup shutdown error: {e}")
        elif not run_dedup or no_dedup:
            summary["conflict_mode"] = "bypassed(no-dedup)"
            self.logger.info("Global deduplication skipped (disabled by flag)")

        # dedup_merges 是在上面那份 summary 写完之后才算出来的，必须补写一次。
        if "dedup_merges" in summary or "conflict_mode" in summary:
            _write_summary(summary_path, summary)
            self.logger.info(f"Batch summary updated: {summary_path}")

        if failed_papers:
            self.logger.warning(f"Failed papers ({len(failed_papers)}):")
            for p in failed_papers:
                self.logger.warning(f"  - {p['file']}: {p['error'][:100]}...")

        summary["kg_backend"] = "sqlite" if db_mode else "json"
        if db_mode and store is not None:
            try:
                if self.config.storage.get("export_json"):
                    out_dir = Path(
                        self.config.storage.get("export_json_dir") or kg_global_path.parent
                    )
                    if not out_dir.is_absolute():
                        out_dir = _ROOT / out_dir
                    target = out_dir / f"{kg_global_path.stem}.json"
                    store.to_json(target)
                    summary["kg_export_json"] = str(target)
                    self.logger.info(f"Global KG exported to JSON: {target}")
                    _write_summary(summary_path, summary)
            finally:
                store.close()

        return summary

    async def run_assemble_only(
        self,
        input_dir: str,
        output_dir: str,
        domain: str = "space_biology",
        pattern: str = "*.md",
        limit: int = 0,
        file_list: str = None,
        cache_suffix: str = None,
        mode: str = "direct",
        max_iterations: int = None,
        force: bool = False,
        conflict_mode: str = "llm",
        rebuild_source: str = "per_paper_cache",
        no_summarizer: bool = False,
        no_annotator: bool = False,
        no_correction: bool = False,
        no_conflict: bool = False,
        no_dedup: bool = False,
        paper_timeout: int = 3600,
    ) -> Dict:
        """**只跑全局拼装阶段**：逐篇结果一律取自缓存，绝不回落去重新抽取。

        这是"从逐篇缓存重建全局知识图谱"的唯一入口。它不新写合并逻辑，而是先做两道
        硬前置检查、再走 :meth:`run_batch` 的同一条路径（``merge_paper_to_global`` 逐篇
        并入 → ``_run_global_dedup`` 全局去重/冲突），保证重建结果与主线口径一致。

        两道前置检查：
        1. **逐篇 KG 缓存必须齐全** —— 缺任何一篇都直接报错。``run_batch`` 命中不了缓存
            时会退回真正的抽取（要调 LLM），重建场景下那是灾难而不是降级。
        2. **embedding 必须可用** —— 去重靠它，不可用时 ``DedupAgent`` 会静默退回字符
            相似度，产出的图与主线不可比。
        """
        previous_suffix = os.environ.get("CACHE_SUFFIX")
        if force:
            raise RuntimeError(
                "--assemble-only 与 --force 互斥：force 会绕过缓存重新抽取（调 LLM）"
            )
        if cache_suffix:
            os.environ["CACHE_SUFFIX"] = cache_suffix
        else:
            os.environ.pop("CACHE_SUFFIX", None)

        try:
            files = _resolve_input_files(input_dir, pattern, limit, file_list, self.logger)
            if not files:
                raise RuntimeError(f"No files matching {pattern} in {input_dir}")

            probe = KGOrchestrator(kg_global_path=self.kg_global_path)
            missing = []
            for fp in files:
                kg_file = probe._get_stage_files(fp.stem).get("kg")
                if not kg_file or not probe._is_cache_valid(kg_file, min_entries=1):
                    missing.append(str(kg_file))
            if missing:
                preview = ", ".join(Path(m).name for m in missing[:5])
                raise RuntimeError(
                    f"逐篇缓存缺失 {len(missing)}/{len(files)}（例如 {preview}）。"
                    f"cache_suffix={cache_suffix!r}；拒绝回落重新抽取（那会调用 LLM）"
                )
            self.logger.info(
                f"[assemble-only] {len(files)}/{len(files)} 篇逐篇缓存齐全（suffix={cache_suffix!r}）"
            )

            probe.assert_embeddings_ready()
        finally:
            if previous_suffix is None:
                os.environ.pop("CACHE_SUFFIX", None)
            else:
                os.environ["CACHE_SUFFIX"] = previous_suffix

        self.logger.info(f"[assemble-only] 开始拼装：conflict_mode={conflict_mode}")
        summary = await self.run_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            domain=domain,
            pattern=pattern,
            limit=limit,
            mode=mode,
            max_iterations=max_iterations,
            force=force,
            run_dedup=not no_dedup,
            no_correction=no_correction,
            no_conflict=no_conflict,
            no_dedup=no_dedup,
            no_summarizer=no_summarizer,
            no_annotator=no_annotator,
            paper_timeout=paper_timeout,
            cache_suffix=cache_suffix,
            file_list=file_list,
            write_paper_outputs=False,
            conflict_mode=conflict_mode,
            rebuild_source=rebuild_source,
        )
        summary["assemble_only"] = True
        summary["rebuild_source"] = rebuild_source
        summary_path = Path(output_dir) / "batch_summary.json"
        if summary_path.parent.exists():
            _write_summary(summary_path, summary)
        return summary

    def show_config(self):
        print_header("Configuration", self.logger)
        order = self.config.agent_order
        print_info(f"Agent chain ({len(order)}):", self.logger)
        for agent in order:
            status = "enabled" if self.config.is_agent_enabled(agent) else "disabled"
            print_info(f"  [{status}] {agent}", self.logger)

        # 模型名以 LLMFactory 的解析结果为准（显式参数 > LLM_MODEL > LOCAL_MODEL > 内置默认）。
        # 这里曾写死回落值 "deepseek-ai/DeepSeek-V3.2"，而 pipeline.yaml 根本没有
        # agent.llm.model 这一项，于是 --show-config 永远打印一个与真实后端无关的名字。
        from agent.llm_factory import LLMFactory

        effective = LLMFactory()
        print_info(f"LLM: {effective.llm_model} @ {effective.llm_base_url}", self.logger)
        print_info(
            f"Global KG path: {self.kg_global_path}（.db 为 SQLite，.json 为兼容 JSON）",
            self.logger,
        )
        print_info("Modes:", self.logger)
        print_info("  --direct     : Extract once, no correction (baseline)", self.logger)
        print_info(
            "  --iterative  : Extract, check quality, retry low-quality chunks, correct",
            self.logger,
        )
        print_info(
            f"  max_iterations: {self.config.quality_scoring.get('max_retries', 2)} (Agent mode only)",
            self.logger,
        )
        print_info("Ablation controls:", self.logger)
        print_info("  --no-correction : Disable iterative correction", self.logger)
        print_info("  --no-conflict   : Disable conflict resolution", self.logger)
        print_info("  --no-dedup      : Disable semantic deduplication", self.logger)
        print_info("  --no-summarizer : Disable summarizer agent", self.logger)
        print_info("  --no-annotator  : Disable annotator agent", self.logger)
        print_info("Batch timeout per paper: 7200s (configurable via --timeout)", self.logger)


async def run_dedup_only(kg_global_path: str = None, no_conflict: bool = False) -> Dict:
    orch = KGOrchestrator(kg_global_path=kg_global_path)
    orch._load_global_kg()
    try:
        return await orch._run_global_dedup(no_conflict=no_conflict)
    finally:
        if hasattr(orch, "agents") and "normalization" in orch.agents:
            norm_agent = orch.agents["normalization"]
            if hasattr(norm_agent, "shutdown"):
                try:
                    await norm_agent.shutdown()
                except Exception as e:
                    logging.getLogger("Pipeline").warning(f"Dedup shutdown error: {e}")


def generate_cache_suffix(args) -> Optional[str]:
    parts = []
    if args.output:
        config_name = Path(args.output).name
        if config_name:
            parts.append(config_name)
    parts.append("agent" if args.iterative else "direct")
    if args.no_summarizer:
        parts.append("nosum")
    if args.no_annotator:
        parts.append("noann")
    if args.no_correction:
        parts.append("nocr")
    if args.no_conflict:
        parts.append("noconf")
    if args.no_dedup:
        parts.append("nodedup")
    return "_".join(parts) if parts else None


def main():
    parser = argparse.ArgumentParser(
        description="Knowledge Graph Construction Pipeline",
        epilog="""
Modes:
  --direct     : Extract once, no correction (baseline)
  --iterative  : Extract, check quality, retry low-quality chunks, correct

Examples:
  python pipeline.py --direct -i paper.md -o result.json
  python pipeline.py --iterative -i paper.md -o result.json
  python pipeline.py --batch --direct -i data/raw/md/ -o output/ --limit 10
  python pipeline.py --batch --iterative -i data/raw/md/ -o output/ --limit 10

Ablation examples:
  python pipeline.py --batch --direct -i data/raw/md/ -o output/direct_pure/ --limit 10 --no-dedup
  python pipeline.py --batch --iterative -i data/raw/md/ -o output/agent_no_dedup/ --limit 10 --no-dedup
  python pipeline.py --batch --iterative -i data/raw/md/ -o output/agent_no_conflict/ --limit 10 --no-conflict
        """,
    )

    parser.add_argument("-i", "--input", help="Input file or directory")
    parser.add_argument("-o", "--output", help="Output path")

    parser.add_argument("--batch", action="store_true", help="Batch mode")
    parser.add_argument("-d", "--domain", default="space_biology", help="Domain")
    parser.add_argument("-p", "--pattern", default="*.md", help="File pattern for batch")
    parser.add_argument("-l", "--limit", type=int, default=0, help="File limit for batch")
    parser.add_argument(
        "--timeout", type=int, default=7200, help="Timeout seconds per paper (default: 7200)"
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--direct", action="store_true", help="Direct mode: extract once, no correction (baseline)"
    )
    mode_group.add_argument(
        "--iterative",
        action="store_true",
        help="Agent mode: extract, check quality, retry low-quality chunks, correct",
    )
    parser.add_argument(
        "--max-iter", type=int, default=None, help="Max iterations (Agent mode only, default: 2)"
    )

    parser.add_argument(
        "--force", action="store_true", help="Force re-extract (ignore progress cache)"
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help="只跑全局拼装阶段：逐篇结果全部取自缓存，缺一篇即报错，"
        "绝不回落重新抽取（不调抽取用 LLM）",
    )
    parser.add_argument(
        "--assemble-conflict",
        choices=["skip", "deterministic", "llm"],
        default=None,
        help="全局冲突消解档位：skip 不做 / deterministic 置信度差规则 / "
        "llm 问模型（判定结果按组内容落盘缓存）。默认 llm"
        "（--no-conflict 时默认 skip）",
    )
    parser.add_argument("--no-dedup", action="store_true", help="Disable semantic deduplication")
    parser.add_argument("--no-conflict", action="store_true", help="Disable conflict resolution")
    parser.add_argument("--no-correction", action="store_true", help="Disable iterative correction")
    parser.add_argument("--no-summarizer", action="store_true", help="Disable summarizer agent")
    parser.add_argument("--no-annotator", action="store_true", help="Disable annotator agent")
    parser.add_argument(
        "--cache-suffix",
        type=str,
        default=None,
        help="Custom cache suffix for isolation between experiments (auto-generated if not set)",
    )
    parser.add_argument("--dedup", action="store_true", help="Run global deduplication only")
    parser.add_argument(
        "--kg-global-path",
        default=None,
        help="Global KG path (for isolation in comparison experiments; "
        ".db = SQLite, .json = legacy JSON)",
    )
    parser.add_argument(
        "--file-list",
        default=None,
        help="Text file with one input filename per line; processes exactly those "
        "files (use for a reproducible, randomly sampled subset)",
    )
    parser.add_argument("--show-config", action="store_true", help="Display config")
    parser.add_argument("--stats", action="store_true", help="Show statistics")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    progress_group = parser.add_mutually_exclusive_group()
    progress_group.add_argument("--progress", action="store_true", help="Force progress bars")
    progress_group.add_argument("--no-progress", action="store_true", help="Disable progress bars")

    args = parser.parse_args()

    if args.direct:
        mode = "direct"
        max_iter = 1
    elif args.iterative:
        mode = "agent"
        max_iter = args.max_iter if args.max_iter is not None else 2
    else:
        mode = "direct"
        max_iter = 1

    if args.progress:
        os.environ["FORCE_PROGRESS"] = "1"
    elif args.no_progress:
        os.environ["FORCE_PROGRESS"] = "0"

    setup_logging(verbose=args.verbose, log_file="logs/pipeline.log")
    logger = logging.getLogger("Pipeline")

    print_header("Knowledge Graph Construction Pipeline", logger)

    print_stats(
        {
            "Mode": "Direct" if mode == "direct" else "Agent",
            "Max Iterations": max_iter,
            "Input": args.input or "None",
            "Output": args.output or "auto",
            "Batch": args.batch,
            "Force": args.force,
            "Timeout": args.timeout,
        },
        "Configuration",
        logger,
    )

    if args.show_config:
        Pipeline(verbose=args.verbose, kg_global_path=args.kg_global_path).show_config()
        return

    if args.stats:
        from agent import KGOrchestrator

        KGOrchestrator(kg_global_path=args.kg_global_path).print_statistics()
        return

    if args.dedup:
        print_info("Running global deduplication only...", logger)
        result = asyncio.run(run_dedup_only(args.kg_global_path, no_conflict=args.no_conflict))
        print_success(f"Global dedup completed: {len(result)} merges", logger)
        return

    if not args.input:
        parser.print_help()
        print_error("--input required", logger)
        return

    pipeline = Pipeline(verbose=args.verbose, kg_global_path=args.kg_global_path)

    cache_suffix = args.cache_suffix
    if cache_suffix is None and args.batch:
        cache_suffix = generate_cache_suffix(args)

    if args.batch:
        output_dir = args.output or f"output/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dedup = not args.no_dedup

        print_info(f"Output directory: {output_dir}", logger)
        print_info(f"Cache suffix: {cache_suffix or 'none'}", logger)

        if args.assemble_only:
            if not args.kg_global_path:
                print_error(
                    "--assemble-only 必须显式给 --kg-global-path（避免写到默认的 "
                    "data/final/kg_global.db 上）",
                    logger,
                )
                return
            print_info(f"Assemble-only: conflict_mode={args.assemble_conflict or 'llm'}", logger)
            asyncio.run(
                pipeline.run_assemble_only(
                    input_dir=args.input,
                    output_dir=output_dir,
                    domain=args.domain,
                    pattern=args.pattern,
                    limit=args.limit,
                    file_list=args.file_list,
                    cache_suffix=cache_suffix,
                    mode=mode,
                    max_iterations=max_iter,
                    force=args.force,
                    conflict_mode=args.assemble_conflict or ("skip" if args.no_conflict else "llm"),
                    no_correction=args.no_correction,
                    no_conflict=args.no_conflict,
                    no_dedup=args.no_dedup,
                    no_summarizer=args.no_summarizer,
                    no_annotator=args.no_annotator,
                    paper_timeout=args.timeout,
                )
            )
            print_success("Assemble-only complete", logger)
            return

        asyncio.run(
            pipeline.run_batch(
                input_dir=args.input,
                output_dir=output_dir,
                domain=args.domain,
                pattern=args.pattern,
                limit=args.limit,
                mode=mode,
                max_iterations=max_iter,
                force=args.force,
                run_dedup=run_dedup,
                no_correction=args.no_correction,
                no_conflict=args.no_conflict,
                no_dedup=args.no_dedup,
                no_summarizer=args.no_summarizer,
                no_annotator=args.no_annotator,
                paper_timeout=args.timeout,
                cache_suffix=cache_suffix,
                file_list=args.file_list,
                conflict_mode=args.assemble_conflict,
            )
        )
        print_success("Batch processing complete", logger)
    else:
        print_info(f"Processing single file: {args.input}", logger)
        asyncio.run(
            pipeline.run_paper(
                args.input,
                args.output,
                args.domain,
                mode,
                max_iter,
                args.force,
                no_correction=args.no_correction,
                no_conflict=args.no_conflict,
                no_dedup=args.no_dedup,
                no_summarizer=args.no_summarizer,
                no_annotator=args.no_annotator,
                timeout_seconds=args.timeout,
                cache_suffix=cache_suffix,
            )
        )
        print_success("Single file processing complete", logger)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()
