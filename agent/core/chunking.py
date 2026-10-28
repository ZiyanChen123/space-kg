# pyright: reportAttributeAccessIssue=false
import asyncio
import time
import logging
import re
import hashlib
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass, field

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput
from ..llm_factory import LLMFactory
from ..config import get_config

logger = logging.getLogger(__name__)


class SegmentScores(BaseModel):
    scores: List[float] = Field(default_factory=list)


@dataclass
class Paragraph:
    content: str = ""
    metadata: dict = field(default_factory=dict)


class ChunkerAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="ChunkerAgent")

        cfg = get_config()
        chunk_cfg = cfg.chunking

        self.chunk_size = config.get("chunk_size", chunk_cfg.get("chunk_size", 3000))
        self.min_chunk_size = config.get("min_chunk_size", chunk_cfg.get("min_chunk_size", 200))
        self.relevance_threshold = config.get("relevance_threshold", 0.2)
        self.batch_size = config.get("batch_size", 5)
        self.max_batches = config.get("max_batches", 20)
        self.max_concurrent_batches = config.get("max_concurrent_batches", 3)

        self.model = config.get("model")
        self.temperature = config.get("temperature", chunk_cfg.get("temperature", 0.1))
        self.score_timeout = float(config.get("timeout", 600.0))

        self.headers = [
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
            ("####", "h4"),
            ("#####", "h5"),
            ("######", "h6"),
        ]
        self.headers = sorted(self.headers, key=lambda x: len(x[0]), reverse=True)

        self.system_prompt = (
            "Rate each text segment's relevance for space biology knowledge extraction.\n"
            "0.7-1.0: experimental results about space conditions, specific gene/protein/drug relationships\n"
            "0.3-0.69: space biology background, methods with space adaptations\n"
            "0.0-0.29: generic protocols, references, boilerplate\n"
            'Output a JSON object {"scores": [0.0-1.0, ...]} with exactly one score per input segment, in order.'
        )

    def _is_valid_heading(self, line: str, sep: str) -> bool:
        stripped = line.strip()
        if not stripped.startswith(sep):
            return False
        after_sep = stripped[len(sep) :].strip()
        if not after_sep:
            return False
        if re.match(r"^[\d\s\.\-]+$", after_sep):
            return False
        if after_sep.lower().startswith("todo") or after_sep.lower().startswith("fixme"):
            return False
        return True

    def _split_by_headers(self, text: str, metadata: dict) -> List[Paragraph]:
        lines = text.split("\n")
        paragraphs = []
        current_meta = metadata.copy()
        header_stack = []
        current_content = []
        seen_headers = set()
        seen_content_hashes = set()

        for line in lines:
            stripped = line.strip()
            header_level = None
            header_name = None
            header_data = None

            for sep, name in self.headers:
                if self._is_valid_heading(line, sep):
                    header_level = len(sep)
                    header_name = name
                    header_data = stripped[len(sep) :].strip()
                    break

            if header_level is not None:
                header_key = f"{header_level}_{header_data}"
                if header_key in seen_headers:
                    continue
                seen_headers.add(header_key)

                if current_content:
                    content_str = "\n".join(current_content).strip()
                    content_hash = hashlib.md5(content_str.encode()).hexdigest()
                    if content_hash not in seen_content_hashes:
                        seen_content_hashes.add(content_hash)
                        paragraphs.append(
                            Paragraph(content=content_str, metadata=current_meta.copy())
                        )
                    current_content = []

                while header_stack and header_stack[-1][0] >= header_level:
                    header_stack.pop()
                header_stack.append((header_level, header_name, header_data))

                current_meta = metadata.copy()
                current_meta.update({h[1]: h[2] for h in header_stack})
                current_content.append(line)
            else:
                current_content.append(line)

        if current_content:
            content_str = "\n".join(current_content).strip()
            content_hash = hashlib.md5(content_str.encode()).hexdigest()
            if content_hash not in seen_content_hashes:
                seen_content_hashes.add(content_hash)
                paragraphs.append(Paragraph(content=content_str, metadata=current_meta.copy()))

        return paragraphs

    def _split_long_paragraph(self, text: str, target_size: int) -> List[str]:
        if not text or len(text) <= target_size:
            return [text]

        sentence_endings = r"(?<=[。！？.!?])\s*"
        sentences = re.split(sentence_endings, text)

        chunks = []
        current = []
        current_len = 0

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            sent_len = len(sent)

            if sent_len > target_size:
                if current:
                    chunks.append("".join(current))
                    current = []
                    current_len = 0

                sub_parts = re.split(r"(?<=[,;，；])\s*", sent)
                for part in sub_parts:
                    part = part.strip()
                    if not part:
                        continue
                    if len(part) > target_size:
                        for i in range(0, len(part), target_size):
                            chunks.append(part[i : i + target_size])
                    else:
                        chunks.append(part)
                continue

            if current_len + sent_len > target_size and current:
                chunks.append("".join(current))
                current = []
                current_len = 0

            current.append(sent)
            current_len += sent_len

        if current:
            chunks.append("".join(current))

        return chunks

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        text = io.raw_text
        if not text:
            raise RuntimeError(f"[{self.name}] No text to segment: raw_text is empty")

        cleaned_text = text

        paragraphs = self._split_by_headers(cleaned_text, io.metadata)

        if not paragraphs:
            raise RuntimeError(f"[{self.name}] No paragraphs generated from text")

        segments = []
        chunk_counter = 0

        buffer_parts = []
        buffer_len = 0
        target_size = self.chunk_size

        for para in paragraphs:
            content = para.content.strip()
            if not content:
                continue
            para_len = len(content)

            if para_len > target_size:
                if buffer_parts:
                    chunk_text = "".join(buffer_parts)
                    segments.append(
                        {
                            "text": chunk_text,
                            "chunk_index": chunk_counter,
                            "relevance_score": 0.0,
                            "char_count": len(chunk_text),
                        }
                    )
                    chunk_counter += 1
                    buffer_parts = []
                    buffer_len = 0

                sub_chunks = self._split_long_paragraph(content, target_size)
                for sub_text in sub_chunks:
                    sub_text = sub_text.strip()
                    if len(sub_text) >= self.min_chunk_size:
                        segments.append(
                            {
                                "text": sub_text,
                                "chunk_index": chunk_counter,
                                "relevance_score": 0.0,
                                "char_count": len(sub_text),
                            }
                        )
                        chunk_counter += 1
                continue

            if buffer_len + para_len >= target_size and buffer_parts:
                chunk_text = "".join(buffer_parts)
                segments.append(
                    {
                        "text": chunk_text,
                        "chunk_index": chunk_counter,
                        "relevance_score": 0.0,
                        "char_count": len(chunk_text),
                    }
                )
                chunk_counter += 1
                buffer_parts = [content]
                buffer_len = para_len
            else:
                buffer_parts.append(content)
                buffer_len += para_len

        if buffer_parts:
            chunk_text = "".join(buffer_parts)
            if len(chunk_text) >= self.min_chunk_size:
                segments.append(
                    {
                        "text": chunk_text,
                        "chunk_index": chunk_counter,
                        "relevance_score": 0.0,
                        "char_count": len(chunk_text),
                    }
                )
                chunk_counter += 1
            else:
                if segments:
                    segments[-1]["text"] = segments[-1]["text"] + "\n\n" + chunk_text
                    segments[-1]["char_count"] = len(segments[-1]["text"])

        if not segments:
            raise RuntimeError(f"[{self.name}] No segments generated from text")

        max_segments = self.batch_size * self.max_batches
        if len(segments) > max_segments:
            logger.info(f"[{self.name}] Limiting segments from {len(segments)} to {max_segments}")
            segments = segments[:max_segments]

        logger.info(f"[{self.name}] Scoring {len(segments)} segments with LLM...")
        segments, failed_batches = await self._batch_score_concurrent(segments)

        if failed_batches:
            logger.warning(
                f"[{self.name}] {failed_batches} batches failed permanently, using default scores for affected segments"
            )
            # 为所有 segments 确保有评分，失败 batch 的评分已设为 0.1
            io.metadata["chunker_failed_batches"] = failed_batches

        io.segments = segments
        io.relevant_segments = [
            s for s in segments if s.get("relevance_score", 0) > self.relevance_threshold
        ]

        if not io.relevant_segments:
            logger.warning(
                f"[{self.name}] No relevant segments found (all {len(segments)} <= {self.relevance_threshold})"
            )

        elapsed = time.time() - t_start
        self._log_step(
            io,
            f"Segmented: {len(segments)} total, {len(io.relevant_segments)} relevant "
            f"(threshold={self.relevance_threshold}), failed_batches={failed_batches}",
            elapsed,
        )
        return io

    async def _batch_score_concurrent(self, segments: List[Dict]) -> Tuple[List[Dict], int]:
        batches = []
        for i in range(0, len(segments), self.batch_size):
            batches.append(segments[i : i + self.batch_size])

        logger.info(
            f"[{self.name}] {len(batches)} batches, concurrency={self.max_concurrent_batches}"
        )

        semaphore = asyncio.Semaphore(self.max_concurrent_batches)

        async def score_batch_with_semaphore(
            batch: List[Dict], batch_idx: int
        ) -> Tuple[List[Dict], bool]:
            async with semaphore:
                logger.info(f"[{self.name}] Scoring batch {batch_idx + 1}/{len(batches)}")
                batch_texts = [f"Segment {j + 1}:\n{s['text'][:750]}" for j, s in enumerate(batch)]
                scores, success = await self._score_batch_with_retry(batch_texts, batch_idx + 1)
                if success:
                    for j, seg in enumerate(batch):
                        seg["relevance_score"] = scores[j] if j < len(scores) else 0.1
                    return batch, True
                else:
                    logger.warning(
                        f"[{self.name}] Batch {batch_idx + 1} failed permanently, assigning default score 0.1 to {len(batch)} segments"
                    )
                    for seg in batch:
                        seg["relevance_score"] = 0.1
                    return batch, False

        tasks = [score_batch_with_semaphore(batch, idx) for idx, batch in enumerate(batches)]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_segments = []
        failed_batches = 0
        for idx, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning(
                    f"[{self.name}] Batch {idx + 1} failed with exception: {result}, assigning default scores"
                )
                for seg in batches[idx]:
                    seg["relevance_score"] = 0.1
                    all_segments.append(seg)
                failed_batches += 1
                continue
            if not isinstance(result, tuple):
                continue
            batch, success = result
            all_segments.extend(batch)
            if not success:
                failed_batches += 1

        return all_segments, failed_batches

    async def _score_batch_with_retry(
        self, segment_texts: List[str], batch_num: int
    ) -> Tuple[List[float], bool]:
        if not segment_texts:
            return [], True

        prompt = (
            "Rate the relevance of each segment below for space biology knowledge extraction.\n"
            'Return a JSON object with a "scores" array whose length exactly matches the number of segments, '
            "each score between 0.0 and 1.0, in the same order as the segments.\n\n"
            + "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(segment_texts))
        )

        max_retries = 3
        base_delay = 5

        llm = self._build_llm(temperature=self.temperature)
        structured_llm = llm.with_structured_output(SegmentScores, include_raw=True)

        for attempt in range(max_retries):
            try:
                response = await asyncio.wait_for(
                    self._call_llm(
                        structured_llm,
                        [SystemMessage(content=self.system_prompt), HumanMessage(content=prompt)],
                    ),
                    timeout=self.score_timeout,
                )

                if hasattr(response, "scores"):
                    scores = [max(0.0, min(1.0, float(s))) for s in (response.scores or [])]
                else:
                    # 处理可能是字典的情况
                    if isinstance(response, dict) and "scores" in response:
                        scores = [max(0.0, min(1.0, float(s))) for s in response["scores"]]
                    else:
                        logger.warning(
                            f"[ChunkerAgent] Batch {batch_num}: unexpected response type, using fallback"
                        )
                        scores = []

                if len(scores) < len(segment_texts):
                    logger.warning(
                        f"[{self.name}] Batch {batch_num}: LLM returned {len(scores)} scores for "
                        f"{len(segment_texts)} segments; padding missing ones with 0.1"
                    )
                    scores += [0.1] * (len(segment_texts) - len(scores))
                logger.debug(f"[{self.name}] Batch {batch_num} scores: {scores}")
                return scores[: len(segment_texts)], True

            except asyncio.TimeoutError:
                if attempt < max_retries - 1:
                    wait = base_delay * (2**attempt)
                    logger.warning(
                        f"[{self.name}] Batch {batch_num} timeout, retry {attempt + 1}/{max_retries} in {wait}s"
                    )
                    await asyncio.sleep(wait)
                    continue
                else:
                    logger.error(
                        f"[{self.name}] Batch {batch_num} failed after {max_retries} retries"
                    )
                    return [0.1] * len(segment_texts), False

            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"[{self.name}] Batch {batch_num} error: {e}, retrying...")
                    await asyncio.sleep(base_delay)
                    continue
                logger.error(
                    f"[{self.name}] Batch {batch_num} failed after {max_retries} retries: {e}"
                )
                return [0.1] * len(segment_texts), False

        return [0.1] * len(segment_texts), False
