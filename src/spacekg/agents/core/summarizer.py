"""分块摘要智能体。为长分块生成抽取用摘要，并保留父块号供溯源。"""

import asyncio
import time
import logging
from typing import Dict, List, Any

from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput
from ..llm_factory import LLMFactory
from ..config import PipelineConfig

logger = logging.getLogger(__name__)

class SummaryItem(BaseModel):
    index: int = Field(default=0, description="1-based segment number")
    summary: str = Field(default="", description="Condensed summary, entity markers kept")

class SummaryList(BaseModel):
    summaries: List[SummaryItem] = Field(
        default_factory=list, description="Summaries of all segments"
    )

def _get_text(s) -> str:
    if isinstance(s, dict):
        return (s.get("text") or s.get("content") or s.get("summary") or "").strip()
    return (s or "").strip()

class SummarizerAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="SummarizerAgent")
        scfg = PipelineConfig().agent_chain.get("summarizer", {})

        self.model = config.get("model")
        self.temperature = config.get("temperature", 0.1)
        self.batch_size = config.get("batch_size", 5)
        self.max_segments = config.get("max_segments", 100)
        self.max_input_length = config.get("max_input_length", 0)
        self.max_concurrent_batches = config.get("max_concurrent_batches", 3)
        self.enabled = config.get("enabled", True)

        self.min_process_chars = scfg.get("min_process_chars", 50)

        self._decisions: Dict[str, int] = {
            "condensed": 0,
            "passed": 0,
            "missing": 0,
            "fallback_original": 0,
            "truncated": 0,
        }

        self.system_prompt = (
            "You are a Summarizer Agent for a biomedical knowledge graph construction system.\n"
            "Condense text segments into short, information-dense summaries.\n"
            "Entities in the input carry @[TYPE]$name$ markers.\n"
            "Keep every marker exactly as it is. Never drop or rewrite one.\n"
            "Example: '@[PROTEIN]$IL-6$' stays '@[PROTEIN]$IL-6$', not 'IL-6'.\n"
            "Rules:\n"
            "1. Preserve every entity marker (@[TYPE]$name$) as given.\n"
            "2. Preserve every relationship and numeric value.\n"
            "3. Drop methodological details, citations and boilerplate.\n"
            "4. Keep the key biomedical facts.\n"
            "5. Output valid JSON matching the required schema."
        )

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        self._decisions = {k: 0 for k in self._decisions}

        if not self.enabled:
            logger.info(f"[{self.name}] Disabled by config, skipping")
            self._log_step(io, "Skipped (disabled by config)", time.time() - t_start)
            return io

        text_sources = io.annotated_segments if io.annotated_segments else io.relevant_segments
        if not text_sources:
            text_sources = io.segments
        if not text_sources:
            logger.warning(f"[{self.name}] No text sources to process")
            return io

        if len(text_sources) > self.max_segments:
            self._decisions["truncated"] = len(text_sources) - self.max_segments
            text_sources = text_sources[: self.max_segments]

        if io.summaries and len(io.summaries) > 0:
            logger.info(
                f"[{self.name}] Summaries already exist ({len(io.summaries)} items), skipping"
            )
            return io

        pending = []
        for idx, s in enumerate(text_sources):
            content = _get_text(s)
            if not content or len(content) < self.min_process_chars:
                continue
            if self.max_input_length > 0 and len(content) > self.max_input_length:
                content = content[: self.max_input_length] + "..."
            chunk_index = s.get("chunk_index", idx) if isinstance(s, dict) else idx
            pending.append(
                {
                    "content": content,
                    "chunk_index": chunk_index,
                }
            )

        if not pending:
            logger.warning(f"[{self.name}] No texts with sufficient length to process")
            return io

        outputs = await self._condense_batches(pending)
        logger.info(f"[{self.name}] Condensation decisions: {self._decisions}")

        new_summaries = []
        for i, out in enumerate(outputs):
            text = out["text"]
            new_summaries.append(
                {
                    "summary": text,
                    "chunk_index": i,
                    "parent_chunk_index": out.get("parent_chunk_index"),
                    "decision": out.get("decision"),
                }
            )

        io.summaries = new_summaries
        io.metadata["summarizer_split_enabled"] = False
        io.metadata["summarizer_original_segments"] = len(pending)
        io.metadata["summarizer_output_subchunks"] = len(new_summaries)
        io.metadata["summarizer_decisions"] = dict(self._decisions)
        io.metadata["summarizer_missing"] = int(self._decisions["missing"])

        elapsed = time.time() - t_start
        self._log_step(
            io,
            f"Produced {len(io.summaries)} summaries from {len(pending)} segments ({elapsed:.2f}s)",
            elapsed,
        )
        return io

    async def _condense_batches(self, items: List[Dict]) -> List[Dict]:
        if not items:
            return []
        batches = [items[i : i + self.batch_size] for i in range(0, len(items), self.batch_size)]
        semaphore = asyncio.Semaphore(self.max_concurrent_batches)

        from ..logging_utils import make_progress

        pbar = make_progress("Condensation", len(batches), "batch")

        async def worker(batch: List[Dict], _idx: int) -> List[Dict]:
            async with semaphore:
                result = await self._condense_batch_structured(batch)
            if pbar is not None:
                pbar.update(1)
            return result

        batched_results = await asyncio.gather(
            *(worker(b, idx) for idx, b in enumerate(batches)), return_exceptions=True
        )
        if pbar is not None:
            pbar.close()

        outputs: List[Dict] = []
        for idx, batch in enumerate(batches):
            result = batched_results[idx]
            if isinstance(result, BaseException):
                logger.warning(f"[{self.name}] Condense batch {idx + 1} failed: {result}")
                for item in batch:
                    outputs.append(
                        {
                            "text": item["content"],
                            "parent_chunk_index": item["chunk_index"],
                            "decision": "fallback_original",
                        }
                    )
                    self._decisions["fallback_original"] += 1
                continue
            outputs.extend(result)
        return outputs

    async def _condense_batch_structured(self, items: List[Dict]) -> List[Dict]:
        if not items:
            return []
        texts = [item["content"] for item in items]
        indices = [item["chunk_index"] for item in items]
        numbered_texts = "\n\n".join([f"[Segment {i + 1}]\n{t}" for i, t in enumerate(texts)])

        prompt = f"""Condense each of the following {len(texts)} text segments.

Rules:
- Preserve every @[TYPE]$name$ entity marker exactly as it appears.
- Never output a plain entity name without its marker.
- Preserve relationships and key numeric values.
- Drop methodological details, citations and boilerplate.
- Keep each summary to a short, self-contained paragraph of biomedical facts.

{numbered_texts}

Return a JSON object with a "summaries" array, each item holding:
- "index": the segment number (1-based)
- "summary": the condensed text
"""

        try:
            llm = self._build_llm(temperature=self.temperature)
            structured_llm = llm.with_structured_output(SummaryList, include_raw=True)
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(content=self.system_prompt),
                    HumanMessage(content=prompt),
                ],
            )

            summary_map = {item.index: item.summary for item in response.summaries}

            outputs = []
            for i, (text, chunk_index) in enumerate(zip(texts, indices)):
                summary = summary_map.get(i + 1)
                if summary is None:
                    summary = text
                    self._decisions["missing"] += 1
                    decision = "missing_fallback"
                elif summary != text and len(summary) < len(text) * 0.9:
                    self._decisions["condensed"] += 1
                    decision = "condensed"
                else:
                    self._decisions["passed"] += 1
                    decision = "passed"
                outputs.append(
                    {
                        "text": summary,
                        "parent_chunk_index": chunk_index,
                        "decision": decision,
                    }
                )
            return outputs

        except Exception as e:
            logger.warning(f"[{self.name}] Structured condensation failed: {e}")
            outputs = []
            for idx, chunk_index in enumerate(indices):
                outputs.append(
                    {
                        "text": texts[idx],
                        "parent_chunk_index": chunk_index,
                        "decision": "fallback_original",
                    }
                )
                self._decisions["fallback_original"] += 1
            return outputs
