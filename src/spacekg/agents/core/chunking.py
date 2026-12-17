"""分块智能体。按配置的块大小和最小长度切分文档，保留段落元数据。"""

import asyncio
import time
import logging
import re
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass, field

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput
from ..llm_factory import LLMFactory
from ..config import get_config
from .segmentation import segment_text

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

    def _split_long_paragraph(self, text: str, target_size: int) -> List[str]:
        """Thin wrapper; canonical logic lives in :mod:`agent.core.segmentation`."""
        from .segmentation import split_long_paragraph

        return split_long_paragraph(text, target_size)

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        self._padded_scores = 0
        text = io.raw_text
        if not text:
            raise RuntimeError(f"[{self.name}] No text to segment: raw_text is empty")

        segments = segment_text(
            text, io.metadata, self.chunk_size, self.min_chunk_size
        )
        if not segments:
            raise RuntimeError("No segments generated from text")

        max_segments = self.batch_size * self.max_batches
        if len(segments) > max_segments:
            logger.info(f"[{self.name}] Limiting segments from {len(segments)} to {max_segments}")
            io.metadata["chunker_truncated_segments"] = len(segments) - max_segments
            segments = segments[:max_segments]

        logger.info(f"[{self.name}] Scoring {len(segments)} segments with LLM...")
        segments, failed_batches = await self._batch_score_concurrent(segments)

        if getattr(self, "_padded_scores", 0):
            io.metadata["chunker_padded_scores"] = self._padded_scores
        if failed_batches:
            logger.warning(
                f"[{self.name}] {failed_batches} batches failed permanently, using default scores for affected segments"
            )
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
                    padded = len(segment_texts) - len(scores)
                    scores += [0.1] * padded
                    self._padded_scores = getattr(self, "_padded_scores", 0) + padded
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
