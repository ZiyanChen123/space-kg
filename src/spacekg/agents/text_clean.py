"""知识图谱表面字符串清洗。提供缩写展开、Unicode/空白归一化与实体名清洗。"""

from __future__ import annotations

import re
import unicodedata

_GREEK = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "omicron": "ο",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
}

_ANNOTATION_MATH_RE = re.compile(r"@\[\s*\$([^$]*)\$\s*\]")
_ANNOTATION_TERM_RE = re.compile(r"@\[[^\]]*\]\$\s*([^$]*?)\s*\$")
_LEGACY_ANNOTATION_RE = re.compile(r"@[A-Z][A-Z_]{2,}\$([^$]*)\$")
_ANNOTATION_LEFT_RE = re.compile(r"@\[[^\]]*\]")
_GREEK_RE = re.compile(
    r"\\(alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|omicron|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega)(?![A-Za-z])"
)
_LATEX_CMD_RE = re.compile(
    r"\\("
    r"breve|overline|operatorname|mathrm|mathbf|mathit|mathsf|textbf|textit|textrm|text"
    r"|vec|bar|hat|tilde|rm|bf|it|em"
    r")(?![A-Za-z])\s*"
)
_SUBSUP_RE = re.compile(r"[_^]\s*\{([^{}]*)\}")
_SUBSCRIPT_RE = re.compile(r"(?<=[^\W\d_])\s*_(?=\s*\d)")
_MATH_SPAN_RE = re.compile(r"\$([^$]*)\$")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_UNDERSCORE_RE = re.compile(r"__(.+?)__")
_MD_EM_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")

def _clean_math_expr(text: str) -> str:
    """把一段 LaTeX 数学文本转成裸文本：希腊字母、字体宏、上下标。"""
    text = _GREEK_RE.sub(lambda m: _GREEK.get(m.group(1), m.group(1)), text)
    text = _LATEX_CMD_RE.sub("", text)
    text = text.replace("\\", "")
    text = _SUBSUP_RE.sub(lambda m: m.group(1).strip(), text)
    text = text.replace("{", "").replace("}", "")
    return _SUBSCRIPT_RE.sub("", text)

def sanitize_surface_name(value: str) -> str:
    """清洗实体名/关系端点/超边成员；无标记时原样返回。"""
    if not value:
        return value
    s = unicodedata.normalize("NFKC", str(value)).strip()
    if not s:
        return s

    s = _ANNOTATION_MATH_RE.sub(r"\1", s)
    s = _ANNOTATION_TERM_RE.sub(r"\1", s)
    s = _LEGACY_ANNOTATION_RE.sub(r"\1", s)
    s = _ANNOTATION_LEFT_RE.sub("", s)

    s = _MATH_SPAN_RE.sub(lambda m: _clean_math_expr(m.group(1)), s)
    if "\\" in s:
        s = _clean_math_expr(s)
    s = s.replace("$", "")

    s = _MD_BOLD_RE.sub(r"\1", s)
    s = _MD_UNDERSCORE_RE.sub(r"\1", s)
    s = _MD_EM_RE.sub(r"\1", s)
    s = _MD_CODE_RE.sub(r"\1", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _HTML_TAG_RE.sub("", s)

    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"([α-ωΑ-Ω])\s+(\d)", r"\1\2", s)
    for _ in range(3):
        s = re.sub(r"\b([A-Z])\s+([A-Z])\b", r"\1\2", s)
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s*/\s*", "/", s)
    s = s.strip(" \t\r\n:;,.")
    s = s.strip()
    return s

_TEXT_PAIR_PAREN_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9\-']*(?:\s+[A-Za-z0-9\-']+){0,7})\s*\(\s*([A-Z][A-Z0-9\-]{1,9})\s*\)"
)
_TEXT_PAIR_REV_RE = re.compile(
    r"\b([A-Z][A-Z0-9\-]{1,9})\s*\(\s*([A-Za-z][A-Za-z0-9\-']*(?:\s+[A-Za-z0-9\-']+){0,7})\s*\)"
)

_SKIP_ACRONYMS = {
    "ci", "sd", "se", "hr", "or", "rr", "ir", "df", "iqr", "anova",
    "us", "uk", "eu", "un", "who", "fig", "tab", "eq", "ref", "vs", "et", "al",
    "id", "no", "yes", "all", "and", "the", "not", "min", "max", "avg", "std",
    "dna", "rna", "cdna", "mrna", "atp", "adp", "nadh", "fda", "nasa", "esa",
    "cm", "mm", "nm", "kg", "mg", "ml", "dl", "hz", "khz", "mhz", "kpa", "mmhg",
    "sec", "hrs", "yr", "yrs", "wk", "wks", "mr", "ct", "pet",
}

_TEXT_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

def _align_full_form(window: str, acronym: str):
    """把缩写逐字母对到窗口里的词首（Schwartz–Hearst 式），返回最短后缀。

    这是唯一可靠的判据：``magnetic resonance images`` 对 ``MRI`` 是
    M-R-I 三个词首；而 ``astronauts who had undergone magnetic resonance
    images`` 虽然"看起来更像句子"，对不上就是噪声，直接丢掉。
    对不上（``ICP`` vs ``could produce elevated intracranial pressure``）时返回
    None——宁可不展开，也不要把半句话塞进正文。
    """
    letters = [c for c in str(acronym or "").lower() if c.isalnum()]
    if not letters:
        return None
    tokens = [(m.group(0), m.start()) for m in _TEXT_TOKEN_RE.finditer(window or "")]
    if not tokens:
        return None
    need = len(letters) - 1
    start_at = None
    for index in range(len(tokens) - 1, -1, -1):
        if need < 0:
            break
        word = tokens[index][0]
        if word[0].lower() == letters[need]:
            start_at = tokens[index][1]
            need -= 1
    if need >= 0 or start_at is None:
        return None
    full = window[start_at:].strip(" ,;:-.")
    merged = re.match(r"^([A-Za-z])\s+([a-z][A-Za-z0-9\-]{6,})", full)
    if merged and merged.group(1).lower() == letters[0]:
        full = merged.group(1) + merged.group(2) + full[merged.end():]
    return full or None

def _text_looks_like_full_form(text: str) -> bool:
    """展开结果的基本形状检查（真正的结构判据在 ``_align_full_form``）。"""
    words = str(text or "").split()
    if not 1 <= len(words) <= 8:
        return False
    if not 6 <= len(text) <= 90:
        return False
    if any(w.isupper() and len(w) >= 3 for w in words):
        return False
    return any(c.islower() for c in text)

def iter_definition_pairs(text: str):
    """产出 (全称, 缩写)：``Full (ACR)`` 与 ``ACR (Full)`` 两种写法都认。"""
    for match in _TEXT_PAIR_PAREN_RE.finditer(text or ""):
        full = _align_full_form(match.group(1), match.group(2))
        if full and _text_looks_like_full_form(full):
            yield full, match.group(2).strip()
    for match in _TEXT_PAIR_REV_RE.finditer(text or ""):
        full = _align_full_form(match.group(2), match.group(1))
        if full and _text_looks_like_full_form(full):
            yield full, match.group(1).strip()

def find_abbreviation_pairs(text: str) -> dict:
    """缩写/全称(小写) -> [对应写法, ...]，双向都收，并做过剪枝排序。

    排序：首字母大写的优先，其次词多的优先。
    剪枝：``Astronaut with Spaceflight-Associated Neuro-Ocular Syndrome``
    只是别人更短写法的延长版，留着会把缩写展开成半截标题。
    """
    mapping: dict = {}
    for full, acronym in iter_definition_pairs(text):
        for key, value in ((acronym.lower(), full), (full.lower(), acronym)):
            if len(key) < 2 or key == value.lower():
                continue
            bucket = mapping.setdefault(key, [])
            if value not in bucket:
                bucket.append(value)

    for values in mapping.values():
        values.sort(key=lambda v: (0 if v[:1].isupper() else 1, -len(v)))

    all_values = {value.lower() for bucket in mapping.values() for value in bucket}

    def has_shorter_suffix(value: str) -> bool:
        words = value.lower().split()
        return any(" ".join(words[i:]) in all_values for i in range(1, len(words)))

    for key, values in mapping.items():
        mapping[key] = [value for value in values if not has_shorter_suffix(value)]
    return mapping

def expand_abbreviations(text: str, min_len: int = 3, max_len: int = 8):
    """把定义之后的缩写替换成全称，返回 (新文本, {缩写: 全称})。

    括号里那次定义（``... syndrome (SANS)``）**保持原样**：既避免
    ``Full (Full)`` 这种重复，也让抽取还能看到"这个全称也写作 SANS"。
    """
    if not text:
        return text, {}
    mapping = find_abbreviation_pairs(text)
    best = {}
    for full, acronym in iter_definition_pairs(text):
        if acronym in best or acronym.lower() in _SKIP_ACRONYMS:
            continue
        if not (min_len <= len(acronym) <= max_len) or not any(ch.isupper() for ch in acronym):
            continue
        ranked = mapping.get(acronym.lower()) or []
        if ranked:
            best[acronym] = ranked[0]
        elif full:
            best[acronym] = full
    if not best:
        return text, {}

    out = text
    applied = {}
    for acronym in sorted(best, key=len, reverse=True):
        full = best[acronym]
        replaced, count = re.subn(
            r"\b" + re.escape(acronym) + r"(\d{0,3})\b", full + r"\1", out
        )
        if count:
            out = replaced
            applied[acronym] = full

    for full in dict.fromkeys(applied.values()):
        out = re.sub(
            r"(" + re.escape(full) + r")\s*\(\s*" + re.escape(full) + r"\s*\)",
            r"\1",
            out,
            flags=re.IGNORECASE,
        )
    return out, applied

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_XML_DECL_RE = re.compile(r"<\?[^<>]*?\?>")
_DOCTYPE_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)[^<>]*?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(
    r"</?(?:"
    r"html|head|body|title|meta|link|style|script|"
    r"p|div|span|br|hr|sup|sub|i|b|u|em|strong|small|big|tt|code|pre|blockquote|"
    r"ul|ol|li|dl|dt|dd|table|thead|tbody|tfoot|tr|td|th|caption|col|colgroup|"
    r"h[1-6]|a|img|figure|figcaption|font|center|"
    r"jats:[a-z-]+|xref|italic|bold|sc|monospace|named-content|"
    r"mml:[a-z-]+|math|annotation|semantics|tex-math"
    r")\b[^<>]*?/?>",
    re.IGNORECASE,
)

_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*\|[\s:|-]*$")
_CODE_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")

_BRACKET_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[-,–]\s*\d+)*\s*\]")
_PAREN_CITATION_CLUSTER_RE = re.compile(r"\(\s*\d+(?:\s*[-,–]\s*\d+)+\s*\)")

def _clean_text(text: str) -> str:
    return _CONTROL_CHARS_RE.sub("", text)

def _remove_html_tags(text: str) -> str:
    """Strip inline markup tags only, leaving angle brackets that are real text.

    Replacing ``<[^>]+>`` removes everything between an unmatched ``<`` and the
    next ``>``. In this corpus that deletes an average of 6.5 kB per paper
    (17 % of the whole corpus) because statistics ("p < 0.05") and LaTeX
    ("$x < 0.01$") contain lone ``<`` characters. Matching named tags only keeps
    the surrounding prose intact.
    """
    text = _HTML_COMMENT_RE.sub("", text)
    text = _XML_DECL_RE.sub("", text)
    text = _DOCTYPE_RE.sub("", text)
    return _HTML_TAG_RE.sub("", text)

def _remove_markdown_images(text: str) -> str:
    return re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)

def _convert_markdown_links(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

def _remove_tables(text: str) -> str:
    """Drop pipe tables, detected structurally instead of by the presence of '|'.

    The previous implementation entered "table mode" on any line containing '|'
    and then discarded every following non-blank line, so prose after a table
    (or any line with a single pipe, e.g. a bitwise-or or an equation) was lost.
    A table is now recognised by a header row followed by a ``|---|`` separator.
    """
    lines = text.split("\n")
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
        if (
            not in_fence
            and line.count("|") >= 2
            and i + 1 < n
            and _TABLE_SEPARATOR_RE.match(lines[i + 1])
        ):
            i += 2
            while i < n and "|" in lines[i]:
                i += 1
            continue
        result.append(line)
        i += 1
    return "\n".join(result)

def _remove_references(text: str) -> str:
    text = _BRACKET_CITATION_RE.sub("", text)
    text = _PAREN_CITATION_CLUSTER_RE.sub("", text)
    return text

def _fix_number_format(text: str) -> str:
    text = re.sub(r"(\d+)\s*\.\s*(\d+)", r"\1.\2", text)
    text = re.sub(r"(\d+)\s*-\s*(\d+)", r"\1-\2", text)
    text = re.sub(r"(\d+)\s*%\s*", r"\1%", text)
    return text

def _remove_extra_whitespace(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +", " ", text)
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

    lines = text.split("\n")
    merged = []
    for i, line in enumerate(lines):
        if not line.strip():
            merged.append(line)
            continue
        if (
            not re.search(r"[。！？\.!\?]$", line.strip())
            and i < len(lines) - 1
            and lines[i + 1].strip()
        ):
            merged.append(line + " ")
        else:
            merged.append(line)
    text = "\n".join(merged)

    return text.strip()

__all__ = ["sanitize_surface_name", "expand_abbreviations", "find_abbreviation_pairs", "iter_definition_pairs", "clean_full_text"]
