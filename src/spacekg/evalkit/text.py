"""分词、清洗与 RRF 融合。"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]{1,}")

def tok(
    text: str,
    stopwords: Optional[Sequence[str]] = None,
    min_len: int = 3,
) -> List[str]:
    stop = set(stopwords or ())
    return [
        t
        for t in TOKEN_RE.findall((text or "").lower())
        if len(t) > min_len - 1 and t not in stop
    ]

def clean(text: str, strip_tags: bool = True) -> str:
    text = re.sub(r"@+\[[^\]]+\]\$([^$]*)\$", r"\1", text or "")
    if strip_tags:
        text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()

def dedup(seq: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(seq))

def rrf(
    rankings: Sequence[Sequence[Any]],
    weights: Optional[Sequence[float]] = None,
    k: float = 60.0,
) -> List[Tuple[Any, float]]:
    """Reciprocal rank fusion，返回按分数降序的 (key, score)。"""
    ws = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(ws) != len(rankings):
        raise ValueError(
            f"rrf weights 长度 {len(ws)} 与 rankings 数量 {len(rankings)} 不一致"
        )
    score: Dict[Any, float] = {}
    for ranking, weight in zip(rankings, ws):
        for rank, key in enumerate(ranking):
            score[key] = score.get(key, 0.0) + weight / (k + rank + 1)
    return sorted(score.items(), key=lambda item: -item[1])

def rrf_keys(
    rankings: Sequence[Sequence[Any]],
    weights: Optional[Sequence[float]] = None,
    k: float = 60.0,
) -> List[Any]:
    return [key for key, _ in rrf(rankings, weights=weights, k=k)]
