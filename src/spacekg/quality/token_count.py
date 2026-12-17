#!/usr/bin/env python
"""本地 token 计数与校准。用 tiktoken 和服务端校准估算 Qwen token。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests

try:
    import tiktoken
except ImportError:
    tiktoken = None

LM_URL = "http://127.0.0.1:1234/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.5-9b"

def tiktoken_count(text: str, encoding: str = "cl100k_base") -> int:
    if tiktoken is None:
        return max(1, int(len(text or "") / 4))
    enc = tiktoken.get_encoding(encoding)
    return len(enc.encode(text or ""))

def api_prompt_tokens(text: str, model: str = DEFAULT_MODEL, url: str = LM_URL,
                      timeout: int = 120) -> int:
    resp = requests.post(
        url,
        json={"model": model, "messages": [{"role": "user", "content": text}],
              "max_tokens": 1, "temperature": 0, "reasoning_effort": "none"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return int(resp.json()["usage"]["prompt_tokens"])

@dataclass
class Calibration:
    slope: float = 1.0
    intercept: float = 0.0
    mae: float = 0.0
    n: int = 0
    ratio: float = 1.0

    def count(self, text: str) -> int:
        return max(1, int(round(self.slope * tiktoken_count(text) + self.intercept)))

    def as_dict(self) -> Dict[str, Any]:
        return {"slope": round(self.slope, 4), "intercept": round(self.intercept, 4),
                "mae": round(self.mae, 3), "n": self.n, "ratio": round(self.ratio, 4),
                "source": "tiktoken_cl100k_calibrated"}

def load_calibration(path: str) -> Optional[Calibration]:
    p = Path(path)
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return Calibration(slope=float(d.get("slope", 1.0)),
                       intercept=float(d.get("intercept", 0.0)),
                       mae=float(d.get("mae", 0.0)), n=int(d.get("n", 0)),
                       ratio=float(d.get("ratio", 1.0)))

def calibrate(texts: List[str], model: str = DEFAULT_MODEL, url: str = LM_URL) -> Calibration:
    xs, ys = [], []
    for t in texts:
        x = tiktoken_count(t)
        y = api_prompt_tokens(t, model=model, url=url)
        xs.append(x)
        ys.append(y)
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if len(x) >= 2 and x.std() > 0:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope, intercept = 1.0, 0.0
    pred = slope * x + intercept
    return Calibration(slope=float(slope), intercept=float(intercept),
                       mae=float(np.mean(np.abs(pred - y))), n=len(x),
                       ratio=float(y.sum() / max(1.0, x.sum())))

@dataclass
class TokenLedger:
    stage: str
    prompt: int = 0
    completion: int = 0
    total: int = 0
    calls: int = 0
    source: str = "exact_api"
    detail: List[Dict[str, Any]] = field(default_factory=list)

    def add_exact(self, prompt_tokens: int, completion_tokens: int = 0,
                  total_tokens: Optional[int] = None, label: str = "") -> None:
        self.prompt += int(prompt_tokens or 0)
        self.completion += int(completion_tokens or 0)
        self.total += int(total_tokens if total_tokens is not None
                          else self.prompt + self.completion)
        self.calls += 1
        if label:
            self.detail.append({"label": label, "prompt": int(prompt_tokens or 0),
                                "completion": int(completion_tokens or 0)})

    def add_text(self, text: str, cal: Calibration, label: str = "") -> None:
        n = cal.count(text)
        self.prompt += n
        self.total += n
        self.calls += 1
        self.source = "tiktoken_cl100k_calibrated"
        if label:
            self.detail.append({"label": label, "prompt": n, "completion": 0})

    def as_dict(self) -> Dict[str, Any]:
        return {"stage": self.stage, "prompt": self.prompt, "completion": self.completion,
                "total": self.total, "calls": self.calls, "source": self.source}

