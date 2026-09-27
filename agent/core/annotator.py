import re
import time
import asyncio
import logging
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput, KGEntity
from ..llm_factory import LLMFactory
from ..config import normalize_entity_type, get_bioportal_api_key

logger = logging.getLogger(__name__)


class AnnotatorMode(Enum):
    PRE_EXTRACTION = "pre_extraction"
    POST_EXTRACTION = "post_extraction"


# Canonical marker format. The API annotators (PubTator / BioPortal) emit
# ``@[TYPE]$term$`` and every consumer — the extraction prompts, the summarizer
# system prompt, the reference tables in the docs — documents that form. The
# bracket-less ``@TYPE$term$`` written by an earlier revision is also recognised
# so that already-cached annotated files are repaired on the next pass.
_ANNOTATION_RE = re.compile(r'@\[([^\]]+)\]\$([^$]+)\$')
_LEGACY_ANNOTATION_RE = re.compile(r'@([A-Z][A-Z_]{2,})\$([^$]+)\$')

_MARKER_STRIP_RES = (_ANNOTATION_RE, _LEGACY_ANNOTATION_RE)


def strip_annotations(text: str) -> str:
    """Reduce any annotation marker back to its bare term.

    Peeling is repeated because historically a nested marker such as
    ``@[GENE]$@[GENE]$TP53$$`` could be written; one pass only unwraps the outer
    layer. Brackets left over from a malformed marker are then dropped.
    """
    if not text or '$' not in text:
        return text
    for _ in range(5):
        before = text
        for pattern in _MARKER_STRIP_RES:
            text = pattern.sub(r'\2', text)
        text = re.sub(r'@\[[^\]]*\]\s*(?!\$)', '', text)
        if text == before:
            break
    return text


def _collect_tagged_entities(entities: List[Any], max_entities: int,
                             min_name_length: int = 4) -> List[Tuple[str, str]]:
    """Normalised, de-duplicated ``(name, TYPE)`` pairs, longest name first."""
    best: Dict[str, Tuple[str, str]] = {}
    for e in entities:
        if isinstance(e, KGEntity):
            name, raw_type = e.name.strip(), e.entity_type
        elif isinstance(e, dict):
            name, raw_type = (e.get("name") or "").strip(), e.get("type", "")
        else:
            continue
        etype = normalize_entity_type(raw_type)
        if not name or not etype or len(name) < min_name_length:
            continue
        key = name.lower()
        existing = best.get(key)
        # Prefer the longest spelling of a name, and keep the first type seen.
        if existing is None or len(name) > len(existing[0]):
            best[key] = (name, etype)
    ordered = sorted(best.values(), key=lambda nt: len(nt[0]), reverse=True)
    return ordered[:max_entities]


def _name_pattern(name: str) -> str:
    """`re.escape`d name, anchored at word boundaries where they apply.

    Without the boundaries an entity called "flight" would also match inside the
    word "spaceflight", producing markers in the middle of unrelated tokens.
    """
    prefix = r'(?<!\w)' if name[:1].isalnum() or name[:1] == '_' else ''
    suffix = r'(?!\w)' if name[-1:].isalnum() or name[-1:] == '_' else ''
    return f"{prefix}{re.escape(name)}{suffix}"


def reannotate_with_entities(text: str, entities: List[Any], max_entities: int = 100) -> str:
    """Re-tag ``text`` with the canonical ``@[TYPE]$name$`` markers.

    Entities are matched in a single left-to-right pass, longest name first. Because
    ``re.sub`` never rescans the text it has already produced, a marker can never be
    written inside another marker. The previous implementation looped per entity and
    re-scanned the accumulating string, which corrupted overlapping names::

        "Spaceflight induces ..." -> "@ENVIRONMENTAL_FACTOR$Space@BIOLOGICAL_PROCESS$flight$$"
    """
    clean_text = strip_annotations(text)

    tagged = _collect_tagged_entities(entities, max_entities)
    if not tagged:
        return clean_text

    by_lower = {name.lower(): (name, etype) for name, etype in tagged}
    pattern = re.compile("|".join(_name_pattern(name) for name, _ in tagged), re.IGNORECASE)
    used: set = set()

    def _replace(match: "re.Match") -> str:
        key = match.group(0).lower()
        if key in used:
            return match.group(0)
        entry = by_lower.get(key)
        if entry is None:
            return match.group(0)
        used.add(key)
        name, etype = entry
        return f"@[{etype}]${name}$"

    return pattern.sub(_replace, clean_text)


class AnnotatorAgent(BaseAgent):

    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="AnnotatorAgent")

        self.mode = config.get("mode", AnnotatorMode.PRE_EXTRACTION.value)

        self.enable_pubtator = config.get("enable_pubtator", True)
        self.pubtator_proxy = config.get("pubtator_proxy", None)

        self.enable_bioportal = config.get("enable_bioportal", True)
        self.bioportal_proxy = config.get("bioportal_proxy", None)

        self.bioportal_api_key = config.get("bioportal_api_key") or get_bioportal_api_key()

        self.max_entities_for_tagging = config.get("max_entities_for_tagging", 100)
        self.max_concurrent = config.get("max_concurrent_requests", 3)
        self.api_timeout = config.get("api_timeout", 30.0)
        self.max_retries = config.get("max_retries", 3)

        self._pubtator = None
        self._bioportal = None

        self._failure_count = 0
        self._failure_threshold = 10

        logger.info(f"[{self.name}] Initialized with mode={self.mode}, concurrent={self.max_concurrent}")

    def _get_pubtator(self):
        if self._pubtator is None and self.enable_pubtator:
            try:
                from src.data.pubtator_annotator import PubTatorAnnotator
                self._pubtator = PubTatorAnnotator(
                    proxy=self.pubtator_proxy,
                    debug=False
                )
                logger.info(f"[{self.name}] PubTator annotator initialized")
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to init PubTator: {e}")
                self.enable_pubtator = False
        return self._pubtator

    def _get_bioportal(self):
        if self._bioportal is None and self.enable_bioportal:
            try:
                from src.data.ontology_annotator import create_ontology_annotator
                self._bioportal = create_ontology_annotator(
                    proxy=self.bioportal_proxy,
                    debug=False,
                    api_key=self.bioportal_api_key
                )
                logger.info(f"[{self.name}] BioPortal annotator initialized")
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to init BioPortal: {e}")
                self.enable_bioportal = False
        return self._bioportal

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        text_sources = self._get_text_sources(io)

        if not text_sources:
            logger.warning(f"[{self.name}] No text sources to annotate")
            return io

        self._failure_count = 0

        if self.mode == AnnotatorMode.PRE_EXTRACTION.value:
            annotated_sources = await self._annotate_with_apis(text_sources, io)
            io.annotated_segments = annotated_sources
            logger.info(f"[{self.name}] Pre-annotation complete: {len(annotated_sources)} segments")

        elif self.mode == AnnotatorMode.POST_EXTRACTION.value:
            entities = io.normalized_entities or io.entities
            if not entities:
                logger.warning(f"[{self.name}] No entities available for post-annotation")
                return io
            annotated_sources = await self._annotate_with_entities(text_sources, entities)
            io.annotated_segments = annotated_sources
            logger.info(f"[{self.name}] Post-annotation complete: {len(annotated_sources)} segments")

        elapsed = time.time() - t_start
        self._log_step(io, f"Annotated {len(text_sources)} segments (mode={self.mode})", elapsed)
        return io

    def _get_text_sources(self, io: IntermediateOutput) -> List[Dict]:
        if self.mode == AnnotatorMode.PRE_EXTRACTION.value:
            if io.relevant_segments:
                return io.relevant_segments
            if io.segments:
                return io.segments
            return []
        else:
            if io.annotated_segments:
                return io.annotated_segments
            if io.summaries:
                return io.summaries
            if io.relevant_segments:
                return io.relevant_segments
            if io.segments:
                return io.segments
            return []

    async def _annotate_with_apis(
        self,
        text_sources: List[Dict],
        io: IntermediateOutput
    ) -> List[Dict]:

        pubtator = self._get_pubtator()
        bioportal = self._get_bioportal()

        if not pubtator and not bioportal:
            logger.warning(f"[{self.name}] No annotation APIs available")
            return text_sources

        logger.info(f"[{self.name}] Starting annotation for {len(text_sources)} segments with concurrency={self.max_concurrent}")

        semaphore = asyncio.Semaphore(self.max_concurrent)
        results: List[Optional[Dict]] = [None] * len(text_sources)

        async def annotate_one(idx: int, source: Dict) -> Tuple[int, Dict]:
            async with semaphore:
                annotated = await self._annotate_single_with_timeout(source, io, pubtator, bioportal)
                return idx, annotated

        tasks = [annotate_one(i, src) for i, src in enumerate(text_sources)]
        completed = await asyncio.gather(*tasks, return_exceptions=True)

        for item in completed:
            if isinstance(item, Exception):
                logger.warning(f"[{self.name}] Annotation task failed: {item}")
                self._failure_count += 1
                if self._failure_count >= self._failure_threshold:
                    logger.error(f"[{self.name}] Too many failures ({self._failure_count}), raising")
                    raise RuntimeError(f"Annotation failures exceeded threshold {self._failure_threshold}")
                continue
            if not isinstance(item, tuple):
                continue
            idx, annotated = item
            results[idx] = annotated

        for i, src in enumerate(text_sources):
            if results[i] is None:
                if isinstance(src, dict):
                    results[i] = {**src, "has_annotations": False}
                else:
                    results[i] = {"text": str(src), "content": str(src), "has_annotations": False}

        return [item for item in results if item is not None]

    async def _annotate_single_with_timeout(
        self,
        source: Dict,
        io: IntermediateOutput,
        pubtator,
        bioportal
    ) -> Dict:
        return await asyncio.wait_for(
            self._annotate_single_with_retry(source, io, pubtator, bioportal),
            timeout=self.api_timeout * 3
        )

    async def _annotate_single_with_retry(
        self,
        source: Dict,
        io: IntermediateOutput,
        pubtator,
        bioportal
    ) -> Dict:
        max_retries = self.max_retries
        last_error = None

        for attempt in range(max_retries):
            try:
                return await self._annotate_single(source, io, pubtator, bioportal)
            except asyncio.TimeoutError as e:
                last_error = e
                if attempt < max_retries - 1:
                    wait = 1.0 * (2 ** attempt)
                    logger.warning(f"[{self.name}] Annotation timeout, retry {attempt+1}/{max_retries} in {wait}s")
                    await asyncio.sleep(wait)
                    continue
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    wait = 0.5 * (2 ** attempt)
                    logger.warning(f"[{self.name}] Annotation error: {e}, retry {attempt+1}/{max_retries}")
                    await asyncio.sleep(wait)
                    continue

        logger.warning(f"[{self.name}] Annotation failed after {max_retries} retries: {last_error}")
        if isinstance(source, dict):
            return {**source, "has_annotations": False}
        return {"text": str(source), "content": str(source), "has_annotations": False}

    async def _annotate_single(
        self,
        source: Dict,
        io: IntermediateOutput,
        pubtator,
        bioportal
    ) -> Dict:
        if isinstance(source, dict):
            text = source.get("text") or source.get("content") or source.get("summary") or ""
            metadata = {k: v for k, v in source.items() if k not in ("text", "content", "summary")}
        else:
            text = str(source)
            metadata = {}

        if not text or len(text) < 20:
            return {**metadata, "text": text, "content": text, "has_annotations": False} if metadata else {"text": text, "content": text, "has_annotations": False}

        annotated_text = text
        pubtator_count = 0
        bioportal_count = 0
        doi = io.metadata.get("doi", "")

        if pubtator and doi:
            try:
                annotated_text, count, _ = await asyncio.wait_for(
                    self._run_async(pubtator.apply_to_text, annotated_text, doi),
                    timeout=self.api_timeout
                )
                pubtator_count = count
            except asyncio.TimeoutError:
                logger.debug(f"[{self.name}] PubTator timeout for segment")
                raise
            except Exception as e:
                logger.debug(f"[{self.name}] PubTator failed: {e}")
                raise

        if bioportal:
            try:
                annotated_text, count, _ = await asyncio.wait_for(
                    self._run_async(bioportal.annotate, annotated_text),
                    timeout=self.api_timeout
                )
                bioportal_count = count
            except asyncio.TimeoutError:
                logger.debug(f"[{self.name}] BioPortal timeout for segment")
                raise
            except Exception as e:
                logger.debug(f"[{self.name}] BioPortal failed: {e}")
                raise

        annotated_text = self._clean_annotations(annotated_text)

        result = {
            "text": annotated_text,
            "content": annotated_text,
            "pubtator_count": pubtator_count,
            "bioportal_count": bioportal_count,
            "has_annotations": pubtator_count + bioportal_count > 0,
            **metadata
        }
        return result

    async def _annotate_with_entities(
        self,
        text_sources: List[Dict],
        entities: List[Any]
    ) -> List[Dict]:
        annotated_sources = []
        for source in text_sources:
            if isinstance(source, dict):
                text = source.get("text") or source.get("content") or source.get("summary") or ""
                metadata = {k: v for k, v in source.items() if k not in ("text", "content", "summary")}
            else:
                text = str(source)
                metadata = {}

            if not text:
                annotated_sources.append(source)
                continue

            tagged_text = reannotate_with_entities(text, entities, self.max_entities_for_tagging)

            annotated_sources.append({
                "text": tagged_text,
                "content": tagged_text,
                "entity_tag_count": tagged_text.count("@["),
                "has_annotations": "@[" in tagged_text,
                **metadata
            })

        return annotated_sources

    def _clean_annotations(self, text: str) -> str:
        """Keep only the first marker for each distinct term.

        The API annotators mark every occurrence, which bloats the extraction
        prompt. Both the canonical ``@[TYPE]$term$`` and the bracket-less legacy
        form are recognised, and the marker is rewritten canonically.
        """
        if not text or '$' not in text:
            return text

        matches = []
        for pattern in _MARKER_STRIP_RES:
            matches.extend(pattern.findall(text))
        if not matches:
            return text

        first_type: Dict[str, str] = {}
        for etype, term in matches:
            term = strip_annotations(term).strip()
            if term and len(term) >= 2 and term not in first_type:
                first_type[term] = etype.strip()

        if not first_type:
            return strip_annotations(text)

        pattern = re.compile(
            "|".join(
                _name_pattern(term)
                for term in sorted(first_type, key=len, reverse=True)
            ),
            re.IGNORECASE,
        )
        lower_map = {term.lower(): (term, etype) for term, etype in first_type.items()}
        emitted: set = set()
        plain = strip_annotations(text)

        def _replace(match: "re.Match") -> str:
            term = match.group(0)
            entry = lower_map.get(term.lower())
            if entry is None:
                return term
            key, etype = entry
            if key in emitted:
                return term
            emitted.add(key)
            return f"@[{etype}]${term}$"

        return pattern.sub(_replace, plain)

    async def _run_async(self, func, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, func, *args, **kwargs)

