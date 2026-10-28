#!/usr/bin/env python3
"""
single_agent_baseline.py — Single-Agent Baseline for KG Construction

One-shot extraction from raw text without any multi-agent collaboration,
summarization, annotation, or caching.

Usage:
    python scripts/kg/single_agent_baseline.py -i paper.md -o result.json
    python scripts/kg/single_agent_baseline.py --batch -i data/raw/md/ -o output/ --limit 10
"""

import sys
import json
import asyncio
import argparse
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from agent.llm_factory import LLMFactory
from agent.config import PipelineConfig, get_config
from agent.json_utils import extract_json_object
from agent.data_types import (
    get_source_entries,
    merge_into,
    set_source_entries,
    source_file_names,
)


def _single_source(source_file: Optional[str], chunk_id: Any) -> List[Dict[str, Any]]:
    """本基线每个知识单元来自**一个**分块的抽取，直接构造规范化来源。"""
    if not source_file:
        return []
    ids = []
    if isinstance(chunk_id, int) and chunk_id >= 0:
        ids = [chunk_id]
    return [{"file": source_file, "chunk_ids": ids}]


logger = logging.getLogger(__name__)

try:
    from tqdm import tqdm as _RealTqdm

    HAS_TQDM = True
except ImportError:
    _RealTqdm = None
    HAS_TQDM = False


class _FallbackTqdm:
    """tqdm 缺失时的简易进度条。"""

    def __init__(self, total: int = 0, desc: str = "", unit: str = "", **kwargs):
        self.total = total
        self.desc = desc
        self.unit = unit
        self.n = 0

    def update(self, n: int = 1) -> None:
        self.n += n
        if self.total > 0 and (self.n % max(1, self.total // 20) == 0 or self.n == self.total):
            print(f"\r{self.desc}: {self.n}/{self.total}", end="")

    def close(self) -> None:
        if self.total > 0:
            if self.n < self.total:
                print(f"\r{self.desc}: {self.n}/{self.total}")
            print("")

    def set_postfix(self, **kwargs) -> None:
        pass


def _progress(*args: Any, **kwargs: Any) -> Any:
    if HAS_TQDM and _RealTqdm is not None:
        return _RealTqdm(*args, **kwargs)
    return _FallbackTqdm(*args, **kwargs)


SINGLE_AGENT_EXTRACTION_PROMPT = """Extract biomedical entities, binary relations and hyperedges from the text below in a single pass.

Text:
{text}

1. Entities. Valid types: DISEASE, PHENOTYPE, ANATOMY, CELL, ORGANISM, GENE, PROTEIN,
   CHEMICAL_OR_DRUG, BIOLOGICAL_PROCESS, METHOD, ENVIRONMENTAL_FACTOR, ORGANIZATION.
   For each: name, type, short description, evidence sentence quoted from the text, and
   the three scores confidence / clarity / relevance (0-1).

2. Binary relations. Directed semantic relations between any pair of entities.
   For each: head entity, relation label, tail entity, evidence sentence, and the three
   scores. Infer relation labels from context; do not use a predefined list.

3. Hyperedges. Associations involving three or more entities.
   For each: the participating entity names, a natural-language description, the evidence
   sentence, and the three scores.

Scoring:
- confidence: how well the evidence supports the extraction (0 = speculation, 1 = stated
  in the text).
- clarity: how unambiguous the entity or relation is.
- relevance: how relevant it is to biomedical research.
- All scores in [0, 1]. Use 0.5 when uncertain.

Output this JSON and nothing else:
{{
    "knowledge_nodes": [
        {{
            "id": "unique id (E1, E2, ...)",
            "name": "entity name",
            "type": "one of the 12 types above",
            "description": "short definition or context",
            "evidence": "supporting sentence from the text",
            "confidence": 0.85,
            "clarity": 0.90,
            "relevance": 0.88
        }}
    ],
    "binary_relations": [
        {{
            "head": "head entity name (must match a name in knowledge_nodes)",
            "relation": "relation label",
            "tail": "tail entity name (must match a name in knowledge_nodes)",
            "evidence": "supporting sentence from the text",
            "confidence": 0.85,
            "clarity": 0.90,
            "relevance": 0.88
        }}
    ],
    "hyperedges": [
        {{
            "entities": ["entity name 1", "entity name 2", "entity name 3"],
            "description": "semantic description of this n-ary relation",
            "evidence": "supporting sentence from the text",
            "confidence": 0.80,
            "clarity": 0.85,
            "relevance": 0.82
        }}
    ]
}}

Requirements:
- Entity names are consistent across the whole output.
- Every entity referenced by binary_relations or hyperedges appears in knowledge_nodes.
- Output the JSON object only, with no explanation and no markdown.
- If the text holds no entities, return {{"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}}
"""


class SimpleChunker:
    """按段落切分，再按字符上限切长段。"""

    def __init__(self, chunk_size: int = 3000, min_chunk_size: int = 200):
        # Chunks are non-overlapping, matching the main pipeline (agent/core/chunking.py).
        self.chunk_size = chunk_size
        self.min_chunk_size = min_chunk_size

    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        if not text:
            return []
        text = self._clean_text(text)
        paragraphs = self._split_paragraphs(text)
        if not paragraphs:
            paragraphs = [text]
        chunks = self._build_chunks(paragraphs)
        chunks = [c for c in chunks if len(c["text"]) >= self.min_chunk_size]
        if not chunks and text and len(text) >= self.min_chunk_size:
            chunks = [{"text": text, "chunk_index": 0, "char_count": len(text)}]
        return chunks

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"\[\d+\]", "", text)
        return text.strip()

    def _split_paragraphs(self, text: str) -> List[str]:
        raw_paragraphs = re.split(r"\n\s*\n", text)
        paragraphs = []
        for para in raw_paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(para) > self.chunk_size * 2:
                sentences = re.split(r"(?<=[。！？.!?])\s*", para)
                current = []
                current_len = 0
                for sent in sentences:
                    sent = sent.strip()
                    if not sent:
                        continue
                    if current_len + len(sent) > self.chunk_size and current:
                        paragraphs.append("".join(current))
                        current = []
                        current_len = 0
                    current.append(sent)
                    current_len += len(sent)
                if current:
                    paragraphs.append("".join(current))
            else:
                paragraphs.append(para)
        return paragraphs

    def _build_chunks(self, paragraphs: List[str]) -> List[Dict[str, Any]]:
        if not paragraphs:
            return []
        chunks = []
        current_chunk = []
        current_len = 0
        for para in paragraphs:
            para_len = len(para)
            if para_len > self.chunk_size:
                if current_chunk:
                    chunks.append(
                        {
                            "text": "".join(current_chunk),
                            "chunk_index": len(chunks),
                            "char_count": current_len,
                        }
                    )
                    current_chunk = []
                    current_len = 0
                sub_chunks = self._split_long_paragraph(para)
                for sub in sub_chunks:
                    chunks.append(
                        {
                            "text": sub,
                            "chunk_index": len(chunks),
                            "char_count": len(sub),
                        }
                    )
                continue
            if current_len + para_len > self.chunk_size and current_chunk:
                chunks.append(
                    {
                        "text": "".join(current_chunk),
                        "chunk_index": len(chunks),
                        "char_count": current_len,
                    }
                )
                current_chunk = []
                current_len = 0
            current_chunk.append(para)
            current_len += para_len
        if current_chunk:
            chunks.append(
                {
                    "text": "".join(current_chunk),
                    "chunk_index": len(chunks),
                    "char_count": current_len,
                }
            )
        return chunks

    def _split_long_paragraph(self, text: str) -> List[str]:
        sentences = re.split(r"(?<=[。！？.!?])\s*", text)
        chunks = []
        current = []
        current_len = 0
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if current_len + len(sent) > self.chunk_size and current:
                chunks.append("".join(current))
                current = []
                current_len = 0
            current.append(sent)
            current_len += len(sent)
        if current:
            chunks.append("".join(current))
        return chunks


class SingleAgentExtractor:
    """单智能体抽取器：每个分块一次性抽取实体、二元关系、超边。"""

    def __init__(
        self,
        llm_factory: LLMFactory,
        config: PipelineConfig,
        chunk_size: int = 3000,
        max_concurrent_chunks: int = 4,
        chunk_timeout: float = 300.0,
        max_retries_per_chunk: int = 3,
        min_chunk_size: int = 200,
        chunk_dump_dir: Optional[str] = None,
        chunk_dump_suffix: str = "baseline_single_agent",
    ):
        self.llm_factory = llm_factory
        self.config = config
        self.chunk_size = chunk_size
        self.min_chunk_size = min_chunk_size
        # 分块原文落盘目录/后缀：不传则不落盘（离线可用 dump_single_agent_chunks.py 补）
        self.chunk_dump_dir = chunk_dump_dir
        self.chunk_dump_suffix = chunk_dump_suffix
        self.max_concurrent_chunks = max_concurrent_chunks
        self.chunk_timeout = chunk_timeout
        self.max_retries_per_chunk = max_retries_per_chunk

        self._token_usage = {"prompt": 0, "completion": 0, "total": 0}
        self._processed_chunks = 0
        self._failed_chunks = 0
        self._chunker = SimpleChunker(chunk_size, min_chunk_size)

    def _get_llm(self):
        return self.llm_factory.create(temperature=0.0, timeout=self.chunk_timeout)

    def _extract_usage(self, response) -> Dict[str, int]:
        usage = {"prompt": 0, "completion": 0, "total": 0}
        try:
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                meta = response.usage_metadata
                usage["prompt"] = meta.get("input_tokens", 0)
                usage["completion"] = meta.get("output_tokens", 0)
                usage["total"] = meta.get("total_tokens", 0)
            elif hasattr(response, "response_metadata"):
                meta = response.response_metadata
                if "token_usage" in meta:
                    tu = meta["token_usage"]
                    usage["prompt"] = tu.get("prompt_tokens", 0)
                    usage["completion"] = tu.get("completion_tokens", 0)
                    usage["total"] = tu.get("total_tokens", 0)
                elif "usage" in meta:
                    tu = meta["usage"]
                    usage["prompt"] = tu.get("prompt_tokens", 0)
                    usage["completion"] = tu.get("completion_tokens", 0)
                    usage["total"] = tu.get("total_tokens", 0)
        except Exception:
            pass
        return usage

    async def _extract_from_chunk(
        self,
        chunk_text: str,
        chunk_id: int,
        source_file: str = "",
    ) -> Tuple[Dict[str, Any], bool, Optional[str]]:
        if not chunk_text or len(chunk_text) < 20:
            return {}, True, ""

        prompt = SINGLE_AGENT_EXTRACTION_PROMPT.format(text=chunk_text[:8000])

        last_error = None
        for attempt in range(self.max_retries_per_chunk):
            try:
                llm = self._get_llm()
                response = await asyncio.wait_for(llm.ainvoke(prompt), timeout=self.chunk_timeout)
                usage = self._extract_usage(response)
                self._token_usage["prompt"] += usage.get("prompt", 0)
                self._token_usage["completion"] += usage.get("completion", 0)
                self._token_usage["total"] += usage.get("total", 0)

                data = extract_json_object(response.content)
                normalized = self._normalize_output(data, chunk_id, source_file)
                return normalized, True, ""

            except asyncio.TimeoutError as e:
                last_error = f"Timeout: {e}"
                logger.warning(
                    f"Chunk {chunk_id} attempt {attempt + 1}/{self.max_retries_per_chunk} timeout"
                )
                if attempt < self.max_retries_per_chunk - 1:
                    await asyncio.sleep(2 ** (attempt + 1))
            except Exception as e:
                last_error = str(e)
                logger.warning(
                    f"Chunk {chunk_id} attempt {attempt + 1}/{self.max_retries_per_chunk} failed: {e}"
                )
                if attempt < self.max_retries_per_chunk - 1:
                    await asyncio.sleep(2**attempt)

        return {}, False, last_error

    def _normalize_output(
        self,
        data: Dict[str, Any],
        chunk_id: int,
        source_file: str = "",
    ) -> Dict[str, Any]:
        """归一化 LLM 输出，与多智能体流程对齐。

        头/尾不在 knowledge_nodes 里的关系被丢弃；不足 3 个实体命中列表的超边被丢弃。
        """
        knowledge_nodes = data.get("knowledge_nodes", [])
        if not isinstance(knowledge_nodes, list):
            knowledge_nodes = []

        binary_relations = data.get("binary_relations", [])
        if not isinstance(binary_relations, list):
            binary_relations = []

        hyperedges = data.get("hyperedges", [])
        if not isinstance(hyperedges, list):
            hyperedges = []

        for i, node in enumerate(knowledge_nodes):
            if not node.get("id"):
                node["id"] = f"E{i + 1}"
            node.setdefault("type", "UNKNOWN")
            node.setdefault("description", "")
            node.setdefault("evidence", "")
            node.setdefault("source_files", _single_source(source_file, chunk_id))
            node.setdefault("normalized_id", "N/A")

            if "confidence" not in node or node["confidence"] is None:
                node["confidence"] = 0.0
            if "clarity" not in node or node["clarity"] is None:
                node["clarity"] = 0.0
            if "relevance" not in node or node["relevance"] is None:
                node["relevance"] = 0.0

            node["confidence"] = max(0.0, min(1.0, node["confidence"]))
            node["clarity"] = max(0.0, min(1.0, node["clarity"]))
            node["relevance"] = max(0.0, min(1.0, node["relevance"]))

        name_to_id = {}
        for node in knowledge_nodes:
            name = node.get("name", "").strip()
            if name:
                name_to_id[name.lower()] = node.get("id")

        filtered_relations = []
        dropped_relations = 0
        for r in binary_relations:
            head = (r.get("head") or "").strip()
            tail = (r.get("tail") or "").strip()
            if not head or not tail or not r.get("relation"):
                dropped_relations += 1
                continue
            if head.lower() not in name_to_id or tail.lower() not in name_to_id:
                dropped_relations += 1
                continue

            if "confidence" not in r or r["confidence"] is None:
                r["confidence"] = 0.0
            if "clarity" not in r or r["clarity"] is None:
                r["clarity"] = 0.0
            if "relevance" not in r or r["relevance"] is None:
                r["relevance"] = 0.0
            r["confidence"] = max(0.0, min(1.0, r["confidence"]))
            r["clarity"] = max(0.0, min(1.0, r["clarity"]))
            r["relevance"] = max(0.0, min(1.0, r["relevance"]))
            r.setdefault("evidence", "")
            r.setdefault("source_files", _single_source(source_file, chunk_id))
            filtered_relations.append(r)

        if dropped_relations > 0:
            logger.debug(
                f"[SingleAgent] chunk {chunk_id}: dropped {dropped_relations} "
                f"relations whose head/tail not in entity list"
            )

        filtered_hyperedges = []
        dropped_hyperedges = 0
        for h in hyperedges:
            entities = h.get("entities", [])
            if not isinstance(entities, list):
                entities = []
            matched = [
                e
                for e in entities
                if isinstance(e, str) and e.strip() and e.strip().lower() in name_to_id
            ]
            if len(matched) < 3:
                dropped_hyperedges += 1
                continue

            if "confidence" not in h or h["confidence"] is None:
                h["confidence"] = 0.0
            if "clarity" not in h or h["clarity"] is None:
                h["clarity"] = 0.0
            if "relevance" not in h or h["relevance"] is None:
                h["relevance"] = 0.0
            h["confidence"] = max(0.0, min(1.0, h["confidence"]))
            h["clarity"] = max(0.0, min(1.0, h["clarity"]))
            h["relevance"] = max(0.0, min(1.0, h["relevance"]))
            h["entities"] = matched
            h.setdefault("evidence", "")
            h.setdefault("source_files", _single_source(source_file, chunk_id))
            filtered_hyperedges.append(h)

        if dropped_hyperedges > 0:
            logger.debug(
                f"[SingleAgent] chunk {chunk_id}: dropped {dropped_hyperedges} "
                f"hyperedges with <3 entities in list"
            )

        return {
            "knowledge_nodes": knowledge_nodes,
            "binary_relations": filtered_relations,
            "hyperedges": filtered_hyperedges,
        }

    def _dedup_exact(self, items: List[Dict], key_fields) -> List[Dict]:
        if not items:
            return items
        seen = set()
        deduped = []
        for item in items:
            if isinstance(key_fields, str):
                key = item.get(key_fields, "").lower().strip()
            else:
                key = tuple(item.get(f, "").lower().strip() for f in key_fields)
            if key and key not in seen:
                seen.add(key)
                deduped.append(item)
        return deduped

    def _read_file(self, path: str) -> str:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        for encoding in ["utf-8", "utf-8-sig", "latin-1", "cp1252", "gb18030"]:
            try:
                with open(path, "r", encoding=encoding) as f:
                    content = f.read()
                    if content and len(content) > 10:
                        return content
            except (UnicodeError, FileNotFoundError):
                continue
        try:
            with open(path, "rb") as f:
                return f.read().decode("utf-8", errors="ignore")
        except Exception:
            return ""

    def _read_pdf(self, path: str) -> str:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        try:
            import PyPDF2

            text = ""
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        except ImportError:
            logger.warning("PyPDF2 not installed, falling back to raw read")
            return self._read_file(path)
        except Exception as e:
            logger.warning(f"PDF extraction failed for {path}: {e}, falling back to raw read")
            return self._read_file(path)

    def _dump_chunks(self, input_path: str, chunks: List[Dict[str, Any]]) -> None:
        """把分块原文落盘，供 ``ChunkStore`` 按 chunk_id 回溯（忠实度核验要用）。

        之前只写了 ``source_files[].chunk_ids`` 却没存原文，核验时解析不到分块。
        切块本身是确定性的（不调 LLM），所以已经跑过的篇可以用
        ``scripts/data_prep/dump_single_agent_chunks.py`` 离线补写，不必重跑。
        """
        if not self.chunk_dump_dir or not chunks:
            return
        stem = Path(input_path).stem
        out = Path(self.chunk_dump_dir) / f"{stem}_{self.chunk_dump_suffix}_chunks.json"
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "source_file": Path(input_path).name,
                        "cache_suffix": self.chunk_dump_suffix,
                        "chunk_count": len(chunks),
                        "chunks": [
                            {
                                "chunk_index": c["chunk_index"],
                                "text": c["text"],
                                "char_count": c.get("char_count", len(c.get("text", ""))),
                                "origin": "single_agent_chunk",
                            }
                            for c in chunks
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception as e:  # 落盘失败不阻断抽取，但必须喊出来
            logger.warning(f"  分块缓存写入失败（该篇无法做忠实度核验）: {e}")

    def _read_input(self, input_path: str) -> str:
        file_path = Path(input_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return self._read_pdf(input_path)
        return self._read_file(input_path)

    async def extract_single(
        self,
        input_path: str,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # 计数必须在每篇开头清零：extractor 在批处理里是复用的一个实例，不清零的话
        # 每篇结果里的 chunks_processed / tokens 都是**累计值**（第 2 篇报的是前两篇之和）。
        self._token_usage = {"prompt": 0, "completion": 0, "total": 0}
        self._processed_chunks = 0
        self._failed_chunks = 0

        start_time = datetime.now()

        logger.info(f"Reading: {input_path}")
        raw_text = self._read_input(input_path)
        if not raw_text or len(raw_text) < 50:
            logger.warning(
                f"File {input_path} has insufficient content (got {len(raw_text)} chars)"
            )
            return self._empty_result(input_path, f"Insufficient content: {len(raw_text)} chars")

        chunks = self._chunker.chunk_text(raw_text)
        self._dump_chunks(input_path, chunks)
        logger.info(f"Chunked into {len(chunks)} chunks, starting extraction...")

        if not chunks:
            logger.warning(f"No chunks generated from {input_path}")
            return self._empty_result(input_path, "No chunks generated from text")

        semaphore = asyncio.Semaphore(self.max_concurrent_chunks)
        pbar = _progress(total=len(chunks), desc="Extracting chunks", unit="chunk")

        async def process_one(chunk: Dict) -> Dict[str, Any]:
            async with semaphore:
                result, success, error = await self._extract_from_chunk(
                    chunk_text=chunk["text"],
                    chunk_id=chunk["chunk_index"],
                    source_file=Path(input_path).name,
                )
                if success:
                    self._processed_chunks += 1
                else:
                    self._failed_chunks += 1
                    pbar.set_postfix(failed=chunk["chunk_index"])
                    logger.warning(f"Chunk {chunk['chunk_index']} failed: {error}")
                pbar.update(1)
                return result

        tasks = [process_one(chunk) for chunk in chunks]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        pbar.close()

        all_nodes: List[Dict[str, Any]] = []
        all_relations: List[Dict[str, Any]] = []
        all_hyperedges: List[Dict[str, Any]] = []

        for result in results:
            if not isinstance(result, dict):
                logger.warning(f"Chunk processing exception: {result}")
                continue
            all_nodes.extend(result.get("knowledge_nodes", []))
            all_relations.extend(result.get("binary_relations", []))
            all_hyperedges.extend(result.get("hyperedges", []))

        all_nodes = self._dedup_exact(all_nodes, "name")
        all_relations = self._dedup_exact(all_relations, ("head", "relation", "tail"))
        all_hyperedges = self._dedup_exact(all_hyperedges, "description")

        elapsed = (datetime.now() - start_time).total_seconds()

        result = {
            "source_file": Path(input_path).name,
            "metadata": {
                "single_agent": True,
                "chunks_processed": self._processed_chunks,
                "chunks_failed": self._failed_chunks,
                "total_chunks": len(chunks),
                "extraction_time": datetime.now().isoformat(),
                "chunk_size": self.chunk_size,
            },
            "statistics": {
                "total_entities": len(all_nodes),
                "total_binary_relations": len(all_relations),
                "total_hyperedges": len(all_hyperedges),
                "processing_time_seconds": elapsed,
                "mode": "single_agent_baseline",
                "iteration_count": 1,
            },
            "knowledge_nodes": all_nodes,
            "binary_relations": all_relations,
            "hyperedges": all_hyperedges,
            "agent_log": [
                {
                    "agent": "SingleAgentExtractor",
                    "status": "completed",
                    "elapsed_seconds": elapsed,
                    "metrics": {
                        "chunks_processed": self._processed_chunks,
                        "chunks_failed": self._failed_chunks,
                        "tokens": self._token_usage,
                    },
                }
            ],
        }

        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved: {output_file}")

        return result

    def _empty_result(self, input_path: str, reason: str = "") -> Dict[str, Any]:
        return {
            "source_file": Path(input_path).name,
            "metadata": {
                "single_agent": True,
                "error": reason or "Empty or insufficient content",
            },
            "statistics": {
                "total_entities": 0,
                "total_binary_relations": 0,
                "total_hyperedges": 0,
                "processing_time_seconds": 0.0,
                "mode": "single_agent_baseline",
                "iteration_count": 1,
            },
            "knowledge_nodes": [],
            "binary_relations": [],
            "hyperedges": [],
            "agent_log": [],
        }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "processed_chunks": self._processed_chunks,
            "failed_chunks": self._failed_chunks,
            "token_usage": self._token_usage,
        }


def merge_to_global(global_kg: Dict[str, Any], paper_result: Dict[str, Any]) -> Dict[str, Any]:
    global_kg.setdefault("knowledge_nodes", [])
    global_kg.setdefault("binary_relations", [])
    global_kg.setdefault("hyperedges", [])

    existing_names = {}
    for node in global_kg["knowledge_nodes"]:
        name = node.get("name", "").lower().strip()
        if name:
            existing_names[name] = node

    for node in paper_result.get("knowledge_nodes", []):
        name = node.get("name", "").lower().strip()
        if not name:
            continue
        if name in existing_names:
            existing = existing_names[name]
            merge_into(existing, node)
            if node.get("evidence") and node["evidence"] not in existing.get("evidence", ""):
                existing["evidence"] = (
                    (existing.get("evidence", "") + "; " + node["evidence"])
                    if existing.get("evidence")
                    else node["evidence"]
                )
            if node.get("confidence", 0) > existing.get("confidence", 0):
                existing["confidence"] = node["confidence"]
            if node.get("clarity", 0) > existing.get("clarity", 0):
                existing["clarity"] = node["clarity"]
            if node.get("relevance", 0) > existing.get("relevance", 0):
                existing["relevance"] = node["relevance"]
        else:
            set_source_entries(node, get_source_entries(node))
            global_kg["knowledge_nodes"].append(node)
            existing_names[name] = node

    existing_binary = set()
    for r in global_kg["binary_relations"]:
        key = (
            r.get("head", "").lower().strip(),
            r.get("relation", "").lower().strip(),
            r.get("tail", "").lower().strip(),
        )
        existing_binary.add(key)

    for r in paper_result.get("binary_relations", []):
        key = (
            r.get("head", "").lower().strip(),
            r.get("relation", "").lower().strip(),
            r.get("tail", "").lower().strip(),
        )
        if key not in existing_binary:
            global_kg["binary_relations"].append(r)
            existing_binary.add(key)

    existing_hyper = set()
    for h in global_kg["hyperedges"]:
        entities = sorted([e.lower().strip() for e in h.get("entities", []) if e])
        existing_hyper.add("|".join(entities))

    for h in paper_result.get("hyperedges", []):
        entities = sorted([e.lower().strip() for e in h.get("entities", []) if e])
        if not entities:
            continue
        key = "|".join(entities)
        if key not in existing_hyper:
            global_kg["hyperedges"].append(h)
            existing_hyper.add(key)

    return global_kg


async def run_batch(
    input_dir: str,
    output_dir: str,
    pattern: str = "*.md",
    limit: int = 0,
    chunk_size: int = 3000,
    max_concurrent: int = 4,
    timeout: float = 300.0,
    max_retries: int = 3,
    min_chunk_size: int = 200,
    force: bool = False,
    file_list: str = None,
) -> Dict[str, Any]:
    in_path = Path(input_dir)
    if not in_path.exists():
        raise FileNotFoundError(f"Directory not found: {input_dir}")

    # 显式清单优先：消融实验必须让基线跑在同一个子集上，否则"同子集对比"不成立
    # （--limit 只按文件名前缀截前 N 个）。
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
        # 清单已经是最终名单，--limit 不再叠加：两者同时给时截断会静默砍掉清单里的文件，
        # "同子集对比"的前提就没了。
    else:
        files = sorted(available.values())
        if limit > 0:
            files = files[:limit]

    if not files:
        logger.warning(f"No files matching {pattern} in {input_dir}")
        return {"total": 0, "completed": 0, "failed": 0}

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 分块缓存与逐篇缓存都用输出目录名做后缀（与 _merge_and_save 里的约定一致）
    chunk_suffix = out_path.name or "baseline_single_agent"

    global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}

    global_kg_path = out_path / "kg_global.json"
    if global_kg_path.exists() and not force:
        try:
            with open(global_kg_path, "r") as f:
                global_kg = json.load(f)
            logger.info(
                f"Loaded existing global KG: {len(global_kg.get('knowledge_nodes', []))} entities"
            )
        except Exception as e:
            # 绝不能静默 pass：第一篇成功后就会用这份空 dict 覆盖 kg_global.json，
            # 把已积累的知识删掉。把坏文件改名留档。
            broke = global_kg_path.with_name(
                f"{global_kg_path.stem}.corrupt-{int(datetime.now().timestamp())}.json"
            )
            try:
                global_kg_path.replace(broke)
                logger.error(
                    f"Existing global KG is unreadable ({type(e).__name__}: {e})；"
                    f"已改名保留为 {broke.name}，本次将从一个空 KG 重新累积"
                )
            except OSError as move_err:
                logger.error(
                    f"Existing global KG is unreadable ({type(e).__name__}: {e})，"
                    f"且改名失败（{move_err}）；为避免覆盖，本次拒绝写入 kg_global.json"
                )
                raise

    processed_names = set()
    for node in global_kg.get("knowledge_nodes", []):
        for sf in source_file_names(node):
            if sf:
                processed_names.add(sf)

    # 溯源戳：下游的忠实度核验要按这个后缀去找 data/processed/chunks/<stem>_<后缀>_chunks.json。
    # 不写的话 ChunkStore 只能按 stem 猜候选，条目可能对到别的配置的块上。
    global_kg.setdefault("metadata", {})["cache_suffix"] = chunk_suffix

    config = get_config()
    llm_factory = LLMFactory()
    extractor = SingleAgentExtractor(
        llm_factory=llm_factory,
        config=config,
        chunk_size=chunk_size,
        min_chunk_size=min_chunk_size,
        max_concurrent_chunks=max_concurrent,
        chunk_timeout=timeout,
        max_retries_per_chunk=max_retries,
        chunk_dump_dir=str(ROOT_DIR / "data" / "processed" / "chunks"),
        chunk_dump_suffix=chunk_suffix,
    )

    results = []
    failed = []

    batch_pbar = _progress(total=len(files), desc="Processing files", unit="file")

    for i, fp in enumerate(files, 1):
        if not force and fp.name in processed_names:
            logger.info(f"[{i}/{len(files)}] {fp.name} already processed, skipping")
            batch_pbar.update(1)
            continue

        logger.info(f"[{i}/{len(files)}] {fp.name}")
        out_file = out_path / f"{fp.stem}_result.json"

        try:
            result = await extractor.extract_single(str(fp), str(out_file))
            if result.get("statistics", {}).get("total_entities", 0) == 0:
                logger.warning(f"  No entities extracted from {fp.name}")
                failed.append({"file": fp.name, "error": "No entities extracted"})
            else:
                merge_to_global(global_kg, result)
                results.append(result)

                with open(global_kg_path, "w", encoding="utf-8") as f:
                    json.dump(global_kg, f, ensure_ascii=False, indent=2)

                stats = result.get("statistics", {})
                logger.info(
                    f"  OK entities={stats.get('total_entities', 0)}, "
                    f"binary={stats.get('total_binary_relations', 0)}, "
                    f"hyper={stats.get('total_hyperedges', 0)}, "
                    f"time={stats.get('processing_time_seconds', 0):.1f}s"
                )

        except FileNotFoundError as e:
            logger.error(f"  FILE NOT FOUND: {e}")
            failed.append({"file": fp.name, "error": str(e)})
        except Exception as e:
            logger.error(f"  FAILED: {e}")
            failed.append({"file": fp.name, "error": str(e)})
        finally:
            batch_pbar.update(1)

    batch_pbar.close()

    summary = {
        "timestamp": datetime.now().isoformat(),
        "mode": "single_agent_baseline",
        "total_files": len(files),
        "completed": len(results),
        "failed": len(failed),
        "global_kg_path": str(global_kg_path),
        "global_kg_stats": {
            "entities": len(global_kg.get("knowledge_nodes", [])),
            "binary_relations": len(global_kg.get("binary_relations", [])),
            "hyperedges": len(global_kg.get("hyperedges", [])),
        },
        "failed_files": failed,
    }

    with open(out_path / "batch_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(f"Batch complete: {len(results)} succeeded, {len(failed)} failed")
    return summary


async def run_single(
    input_path: str,
    output_path: str,
    chunk_size: int = 3000,
    timeout: float = 300.0,
    max_retries: int = 3,
    min_chunk_size: int = 200,
    max_concurrent: int = 4,
) -> Dict[str, Any]:
    config = get_config()
    llm_factory = LLMFactory()
    extractor = SingleAgentExtractor(
        llm_factory=llm_factory,
        config=config,
        chunk_size=chunk_size,
        min_chunk_size=min_chunk_size,
        max_concurrent_chunks=max_concurrent,
        chunk_timeout=timeout,
        max_retries_per_chunk=max_retries,
        chunk_dump_dir=str(ROOT_DIR / "data" / "processed" / "chunks"),
        chunk_dump_suffix=Path(output_path).name or "baseline_single_agent",
    )
    return await extractor.extract_single(input_path, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Single-Agent Baseline: One-shot KG extraction from raw text",
    )
    parser.add_argument("-i", "--input", required=True, help="Input file or directory")
    parser.add_argument("-o", "--output", required=True, help="Output path (file or directory)")
    parser.add_argument("--batch", action="store_true", help="Batch mode (input is directory)")
    parser.add_argument("--pattern", default="*.md", help="File pattern for batch (default: *.md)")
    parser.add_argument("--limit", type=int, default=0, help="File limit for batch")
    parser.add_argument(
        "--file-list",
        default=None,
        help="显式文件清单（每行一个文件名）。消融实验用它把基线对齐到同一个子集，"
        "例如 config/subset100.txt；与 --limit 互不影响，清单优先。",
    )

    parser.add_argument(
        "--chunk-size", type=int, default=3000, help="Chunk size in characters (default: 3000)"
    )
    parser.add_argument(
        "--min-chunk-size", type=int, default=200, help="Minimum chunk size (default: 200)"
    )

    parser.add_argument(
        "--max-concurrent", type=int, default=4, help="Max concurrent LLM requests (default: 4)"
    )
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="Timeout per chunk in seconds (default: 300)"
    )
    parser.add_argument(
        "--max-retries", type=int, default=3, help="Max retries per chunk (default: 3)"
    )

    parser.add_argument("--force", action="store_true", help="Force reprocess existing files")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    try:
        if args.batch:
            result = asyncio.run(
                run_batch(
                    input_dir=args.input,
                    output_dir=args.output,
                    pattern=args.pattern,
                    limit=args.limit,
                    chunk_size=args.chunk_size,
                    min_chunk_size=args.min_chunk_size,
                    max_concurrent=args.max_concurrent,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    force=args.force,
                    file_list=args.file_list,
                )
            )
            print(f"\nBatch complete: {result['completed']} succeeded, {result['failed']} failed")
            print(f"   Global KG: {result['global_kg_path']}")
            print(f"   Entities: {result['global_kg_stats']['entities']}")
            print(f"   Binary relations: {result['global_kg_stats']['binary_relations']}")
            print(f"   Hyperedges: {result['global_kg_stats']['hyperedges']}")
        else:
            result = asyncio.run(
                run_single(
                    input_path=args.input,
                    output_path=args.output,
                    chunk_size=args.chunk_size,
                    min_chunk_size=args.min_chunk_size,
                    max_concurrent=args.max_concurrent,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                )
            )
            stats = result.get("statistics", {})
            print(f"\nExtraction complete: {args.output}")
            print(f"   Entities: {stats.get('total_entities', 0)}")
            print(f"   Binary relations: {stats.get('total_binary_relations', 0)}")
            print(f"   Hyperedges: {stats.get('total_hyperedges', 0)}")
            print(f"   Time: {stats.get('processing_time_seconds', 0):.1f}s")

    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()
