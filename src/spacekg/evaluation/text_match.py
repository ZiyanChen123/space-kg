"""Strict and tolerant text-span matching."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Optional, Tuple

_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon",
    "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "π": "pi",
    "σ": "sigma", "τ": "tau", "φ": "phi", "χ": "chi", "ω": "omega",
}

def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))

def _latex_text(m: re.Match) -> str:
    x = m.group(1)
    x = re.sub(
        r"\\(alpha|beta|gamma|delta|epsilon|kappa|lambda|mu|nu|pi|sigma|tau|phi|chi|omega)\b",
        lambda g: g.group(1),
        x,
    )
    x = re.sub(r"\\[a-zA-Z]+", " ", x)
    return re.sub(r"[{}^_]", "", x)

def _canon(s: str) -> str:
    """Unicode/LaTeX/标点无关的规范串：OCR 错字、markup、断行不应导致判错。"""
    s = unicodedata.normalize("NFKC", str(s or "")).casefold()
    s = s.replace("µ", "μ")
    s = "".join(_GREEK.get(ch, ch) for ch in s)
    s = re.sub(r"\$([^$]*)\$", _latex_text, s)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", s)

def span_match(span: str, passage: str) -> Tuple[Optional[bool], Optional[bool]]:
    """返回 (严格逐字, 容错匹配)。"""
    if not span:
        return None, None
    strict = _norm(span) in _norm(passage)
    s, p = _canon(span), _canon(passage)
    if not s:
        return strict, False
    if s in p:
        return strict, True
    frags = [_canon(x) for x in re.split(r"\.\.\.|…", span)]
    frags = [x for x in frags if len(x) >= 8]
    if frags and all(x in p for x in frags):
        return strict, True
    if len(p) < len(s):
        return strict, SequenceMatcher(None, s, p).ratio() >= 0.9
    best = 0.0
    step = max(1, len(s) // 20)
    for i in range(0, len(p) - len(s) + 1, step):
        ratio = SequenceMatcher(None, s, p[i:i + len(s)]).ratio()
        if ratio > best:
            best = ratio
            if best >= 0.95:
                break
    return strict, best >= 0.9

#: 兼容旧调用名
_span_match = span_match

__all__ = ["span_match", "_span_match", "_canon", "_norm"]