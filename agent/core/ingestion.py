# pyright: reportAttributeAccessIssue=false
"""
core/ingestion.py — Document reading and metadata extraction.
"""

import re
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field, field_validator

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput
from ..llm_factory import LLMFactory

logger = logging.getLogger(__name__)


class DocumentMetadata(BaseModel):
    """结构化输出：论文元数据。"""
    title: str = Field(default="N/A", description="Paper title")
    authors: list = Field(default_factory=list, description="Author list")
    journal: Optional[str] = Field(default="N/A", description="Journal name")
    pub_date: Optional[str] = Field(default="N/A", description="Publication date")
    doi: Optional[str] = Field(default="N/A", description="DOI")
    abstract: str = Field(default="", description="Abstract text")

    @field_validator('journal', 'pub_date', 'doi', mode='before')
    @classmethod
    def _validate_optional_string(cls, v):
        """将 None 转为 'N/A'，确保字段始终为字符串"""
        return v if v is not None else "N/A"


_CONTROL_CHARS_RE = re.compile(r'[\x00-\x08\x0B\x0C\x0E-\x1F]')

# Only recognisable inline/tag markup is stripped. The tag body is forbidden from
# containing '<' or '>', which bounds every match and guarantees that a stray '<'
# (e.g. the inequality in "p < 0.05") can never swallow the text up to the next '>'.
_HTML_COMMENT_RE = re.compile(r'<!--.*?-->', re.DOTALL)
_XML_DECL_RE = re.compile(r'<\?[^<>]*?\?>')
_DOCTYPE_RE = re.compile(r'<!(?:DOCTYPE|ENTITY)[^<>]*?>', re.IGNORECASE)
_HTML_TAG_RE = re.compile(
    r'</?(?:'
    r'html|head|body|title|meta|link|style|script|'
    r'p|div|span|br|hr|sup|sub|i|b|u|em|strong|small|big|tt|code|pre|blockquote|'
    r'ul|ol|li|dl|dt|dd|table|thead|tbody|tfoot|tr|td|th|caption|col|colgroup|'
    r'h[1-6]|a|img|figure|figcaption|font|center|'
    r'jats:[a-z-]+|xref|italic|bold|sc|monospace|named-content|'
    r'mml:[a-z-]+|math|annotation|semantics|tex-math'
    r')\b[^<>]*?/?>',
    re.IGNORECASE,
)

_TABLE_SEPARATOR_RE = re.compile(r'^\s*\|?[\s:|-]*-[\s:|-]*\|[\s:|-]*$')
_CODE_FENCE_RE = re.compile(r'^\s*(?:```|~~~)')

# "p < 0.05" style statistics and LaTeX subscripts both contain '<'; they must survive.
_BRACKET_CITATION_RE = re.compile(r'\[\s*\d+(?:\s*[-,–]\s*\d+)*\s*\]')
# A bare "(24)" is ambiguous (it is as likely to be a real quantity as a citation),
# so only unambiguous citation clusters such as "(1,2)" or "(3-5)" are stripped.
_PAREN_CITATION_CLUSTER_RE = re.compile(r'\(\s*\d+(?:\s*[-,–]\s*\d+)+\s*\)')


def _clean_text(text: str) -> str:
    return _CONTROL_CHARS_RE.sub('', text)


def _remove_html_tags(text: str) -> str:
    """Strip inline markup tags only, leaving angle brackets that are real text.

    Replacing ``<[^>]+>`` removes everything between an unmatched ``<`` and the
    next ``>``. In this corpus that deletes an average of 6.5 kB per paper
    (17 % of the whole corpus) because statistics ("p < 0.05") and LaTeX
    ("$x < 0.01$") contain lone ``<`` characters. Matching named tags only keeps
    the surrounding prose intact.
    """
    text = _HTML_COMMENT_RE.sub('', text)
    text = _XML_DECL_RE.sub('', text)
    text = _DOCTYPE_RE.sub('', text)
    return _HTML_TAG_RE.sub('', text)


def _remove_markdown_images(text: str) -> str:
    return re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', text)


def _convert_markdown_links(text: str) -> str:
    return re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)


def _remove_tables(text: str) -> str:
    """Drop pipe tables, detected structurally instead of by the presence of '|'.

    The previous implementation entered "table mode" on any line containing '|'
    and then discarded every following non-blank line, so prose after a table
    (or any line with a single pipe, e.g. a bitwise-or or an equation) was lost.
    A table is now recognised by a header row followed by a ``|---|`` separator.
    """
    lines = text.split('\n')
    result = []
    i = 0
    n = len(lines)
    in_fence = False
    while i < n:
        line = lines[i]
        if _CODE_FENCE_RE.match(line):
            in_fence = not in_fence
            result.append(line)
            i += 1
            continue
        if (not in_fence
                and line.count('|') >= 2
                and i + 1 < n
                and _TABLE_SEPARATOR_RE.match(lines[i + 1])):
            i += 2
            while i < n and '|' in lines[i]:
                i += 1
            continue
        result.append(line)
        i += 1
    return '\n'.join(result)


def _remove_references(text: str) -> str:
    text = _BRACKET_CITATION_RE.sub('', text)
    text = _PAREN_CITATION_CLUSTER_RE.sub('', text)
    return text


def _fix_number_format(text: str) -> str:
    text = re.sub(r'(\d+)\s*\.\s*(\d+)', r'\1.\2', text)
    text = re.sub(r'(\d+)\s*-\s*(\d+)', r'\1-\2', text)
    text = re.sub(r'(\d+)\s*%\s*', r'\1%', text)
    return text


def _remove_extra_whitespace(text: str) -> str:
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    return text


def clean_full_text(text: str) -> str:
    """完整清洗文档文本"""
    text = _clean_text(text)
    text = _remove_html_tags(text)
    text = _convert_markdown_links(text)
    text = _remove_markdown_images(text)
    text = _remove_tables(text)
    text = _remove_references(text)
    text = _fix_number_format(text)
    text = _remove_extra_whitespace(text)

    lines = text.split('\n')
    merged = []
    for i, line in enumerate(lines):
        if not line.strip():
            merged.append(line)
            continue
        if not re.search(r'[。！？\.!\?]$', line.strip()) and i < len(lines) - 1 and lines[i + 1].strip():
            merged.append(line + ' ')
        else:
            merged.append(line)
    text = '\n'.join(merged)

    return text.strip()


# 导出清洗函数供其他模块复用
__all__ = [
    "clean_full_text",
    "_clean_text",
    "_remove_html_tags",
    "_remove_markdown_images",
    "_convert_markdown_links",
    "_remove_tables",
    "_remove_references",
    "_fix_number_format",
    "_remove_extra_whitespace",
]


# Strict UTF-8 first, then the legacy candidates. ``latin-1`` never raises, so it
# must stay last; ordering it earlier (as before) made ``cp1252``/``gb18030`` dead
# code and silently mojibake'd every non-UTF-8 file. All legacy candidates are
# decoded and the one with the fewest suspicious characters wins.
_STRICT_ENCODINGS = ('utf-8-sig', 'utf-8')
_LEGACY_ENCODINGS = ('gb18030', 'cp1252', 'latin-1')


def _encoding_damage(text: str) -> int:
    """Count characters that indicate a wrong decoding choice."""
    damage = text.count('\ufffd')
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in '\t\n\r':
            damage += 1
        # Mojibake signatures left behind by decoding UTF-8 bytes as cp1252.
        elif ch in '\u00c2\u00c3\u00e2\u20ac':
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
        return data.decode('utf-8', errors='ignore')
    return min(candidates, key=_encoding_damage)


class IngestionAgent(BaseAgent):

    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="IngestionAgent")
        # Metadata extraction costs one LLM round-trip per document and nothing in
        # the pipeline consumes title/authors/journal/abstract, so batch runs may
        # switch it off via `ingestion.llm_metadata: false` in config/pipeline.yaml.
        self.extract_llm_metadata = config.get("extract_llm_metadata", True)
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
        elif input_path.lower().endswith('.pdf'):
            raw_text = self._read_pdf(input_path)
        else:
            raw_text = self._read_file(input_path)

        try:
            cleaned = clean_full_text(raw_text)
        except Exception:
            cleaned = raw_text

        io.raw_text = cleaned
        io.metadata["input_path"] = input_path
        io.metadata["text_length"] = len(cleaned)
        io.metadata["file_type"] = Path(input_path).suffix if input_path else "text"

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
                # Keep the filename-derived DOI; record the model's guess for audit.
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
            with open(path, 'rb') as f:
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
            with open(path, 'rb') as f:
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
        response = await self._call_llm(llm, [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=prompt)
        ])
        try:
            return self._normalize_metadata(response.model_dump())
        except Exception as e:
            logger.warning(f"[{self.name}] Metadata normalization failed: {e}")
            return self._default_metadata()

    def _normalize_metadata(self, raw: Dict) -> Dict[str, Any]:
        authors = raw.get("authors", [])
        if isinstance(authors, str):
            authors = [a.strip() for a in authors.split(',') if a.strip()]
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
        return {"title": "N/A", "authors": [], "journal": "N/A",
                "pub_date": "N/A", "doi": "N/A", "abstract": ""}