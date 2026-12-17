"""磁盘缓存的模型身份与端点归一化。"""

from __future__ import annotations

import hashlib
import os
from urllib.parse import urlparse

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}

def endpoint_identity(url: str) -> str:
    """端点身份：只保留主机名（回环地址统一记 ``local``）。"""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        host = (urlparse(raw).hostname or "").strip()
    except ValueError:
        return raw
    if not host:
        return raw
    return "local" if host in _LOOPBACK else host

def model_tag(*extra: str) -> str:
    """模型维度标签（8 位）。没有任何身份信息时返回 ``nomodel``。"""
    parts = [
        os.getenv("LLM_MODEL", ""),
        os.getenv("GEN_MODEL_PATH", ""),
        os.getenv("LOCAL_MODEL", ""),
        endpoint_identity(os.getenv("LLM_BASE_URL", "")),
        *extra,
    ]
    raw = "|".join(str(p).strip() for p in parts if p and str(p).strip())
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8] if raw else "nomodel"

__all__ = ["endpoint_identity", "model_tag"]
