"""文档读取与元数据抽取。把原始 markdown 转成统一文档对象。"""

import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field, field_validator

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput
from ..llm_factory import LLMFactory
from ..text_clean import clean_full_text, expand_abbreviations

logger = logging.getLogger(__name__)

class DocumentMetadata(BaseModel):
    """结构化输出：论文元数据。"""

    title: str = Field(default="N/A", description="Paper title")
    authors: list = Field(default_factory=list, description="Author list")
    journal: Optional[str] = Field(default="N/A", description="Journal name")
    pub_date: Optional[str] = Field(default="N/A", description="Publication date")
    doi: Optional[str] = Field(default="N/A", description="DOI")
    abstract: str = Field(default="", description="Abstract text")

_STRICT_ENCODINGS = ("utf-8-sig", "utf-8")
_LEGACY_ENCODINGS = ("gb18030", "cp1252", "latin-1")

def _encoding_damage(text: str) -> int:
    """Count characters that indicate a wrong decoding choice."""
    damage = text.count("\ufffd")
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in "\t\n\r":
            damage += 1
        elif ch in "\u00c2\u00c3\u00e2\u20ac":
            damage += 1
    return damage

def _decode_bytes(data: bytes) -> str:
    if not data:
        return ""
    for enc in _STRICT_ENCODINGS:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue

    candidates = []
    for enc in _LEGACY_ENCODINGS:
        try:
            candidates.append(data.decode(enc))
        except UnicodeDecodeError:
            continue
    if not candidates:
        return data.decode("utf-8", errors="ignore")
    return min(candidates, key=_encoding_damage)

class IngestionAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="IngestionAgent")
        self.extract_llm_metadata = config.get("extract_llm_metadata", True)
        self.expand_abbreviations = config.get("expand_abbreviations", True)
        self.system_prompt = (
            "You are the Ingestion Agent for the Space Biology Knowledge Graph.\n"
            "Extract structured metadata from scientific documents.\n"
            "Fields: title, authors, journal, pub_date, doi, abstract.\n"
            "Output as clean JSON with no extra text."
        )

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        input_path = io.source_file or ""

        if not input_path:
            raw_text = io.raw_text or ""
        elif input_path.lower().endswith(".pdf"):
            raw_text = self._read_pdf(input_path)
        else:
            raw_text = self._read_file(input_path)

        try:
            cleaned = clean_full_text(raw_text)
        except Exception as exc:
            cleaned = raw_text
            io.metadata["ingestion_clean_fallback"] = str(exc)

        expansions: Dict[str, str] = {}
        if self.expand_abbreviations:
            try:
                cleaned, expansions = expand_abbreviations(cleaned)
            except Exception as exc:
                logger.warning("[%s] 缩写展开失败，按原文继续: %s", self.name, exc)
                io.metadata["ingestion_abbrev_fallback"] = str(exc)
            if expansions:
                logger.info(
                    "[%s] 缩写展开 %d 个: %s",
                    self.name,
                    len(expansions),
                    ", ".join(f"{k}->{v}" for k, v in list(expansions.items())[:5]),
                )

        io.raw_text = cleaned
        io.metadata["input_path"] = input_path
        io.metadata["text_length"] = len(cleaned)
        io.metadata["file_type"] = Path(input_path).suffix if input_path else "text"
        if expansions:
            io.metadata["alias_expansions"] = expansions

        authoritative_doi = (io.metadata.get("doi") or "").strip()

        if not self.extract_llm_metadata:
            meta = self._default_metadata()
            io.metadata["llm_metadata"] = "disabled"
        elif len(cleaned) > 50:
            try:
                meta = await self._extract_metadata(cleaned)
                io.metadata["llm_metadata"] = "ok"
            except Exception as e:
                logger.warning(f"[{self.name}] LLM metadata extraction failed: {e}")
                meta = self._default_metadata()
                io.metadata["llm_metadata"] = "failed"
        else:
            meta = self._default_metadata()
            io.metadata["llm_metadata"] = "skipped_short"

        for key, value in meta.items():
            if key == "doi" and authoritative_doi:
                io.metadata["llm_doi"] = value
                continue
            io.metadata[key] = value

        if authoritative_doi:
            io.metadata["doi"] = authoritative_doi

        elapsed = time.time() - t_start
        self._log_step(io, f"Document ingested ({len(cleaned)} chars)", elapsed)
        return io

    def _read_pdf(self, path: str) -> str:
        try:
            import PyPDF2
        except ImportError:
            logger.error(f"[{self.name}] PyPDF2 is not installed; cannot read {path}")
            return ""
        try:
            parts = []
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        parts.append(page_text)
            return "\n".join(parts)
        except Exception as e:
            logger.error(f"[{self.name}] Failed to extract text from PDF {path}: {e}")
            return ""

    def _read_file(self, path: str) -> str:
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError as e:
            logger.warning(f"[{self.name}] Could not read {path}: {e}")
            return ""
        return _decode_bytes(data)

    async def _extract_metadata(self, text: str) -> Dict[str, Any]:
        text_sample = text[:3000]
        if len(text) > 3000:
            text_sample += "\n...[truncated]..."

        prompt = (
            "Extract metadata from this scientific document's beginning.\n"
            "Fields: title, authors (list of strings), journal, pub_date, doi, abstract.\n\n"
            "Document text (first portion):\n" + text_sample
        )

        llm = self._build_llm(temperature=0.1).with_structured_output(DocumentMetadata)
        response = await self._call_llm(
            llm, [SystemMessage(content=self.system_prompt), HumanMessage(content=prompt)]
        )
        try:
            return self._normalize_metadata(response.model_dump())
        except Exception as e:
            logger.warning(f"[{self.name}] Metadata normalization failed: {e}")
            return self._default_metadata()

    def _normalize_metadata(self, raw: Dict) -> Dict[str, Any]:
        authors = raw.get("authors", [])
        if isinstance(authors, str):
            authors = [a.strip() for a in authors.split(",") if a.strip()]
        elif not isinstance(authors, list):
            authors = []
        return {
            "title": str(raw.get("title", "N/A")).strip() or "N/A",
            "authors": authors,
            "journal": str(raw.get("journal", "N/A")).strip() or "N/A",
            "pub_date": str(raw.get("pub_date", "N/A")).strip() or "N/A",
            "doi": str(raw.get("doi", "N/A")).strip() or "N/A",
            "abstract": str(raw.get("abstract", "")).strip(),
        }

    def _default_metadata(self) -> Dict[str, Any]:
        return {
            "title": "N/A",
            "authors": [],
            "journal": "N/A",
            "pub_date": "N/A",
            "doi": "N/A",
            "abstract": "",
        }
