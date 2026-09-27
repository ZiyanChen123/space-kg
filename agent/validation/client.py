"""外部知识库统一 HTTP 客户端（缓存 + 限流 + 优雅降级）。"""

from __future__ import annotations

import json
import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import requests

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CACHE_DIR = ROOT_DIR / "cache" / "external"

HOST_MIN_INTERVAL: Dict[str, float] = {
    "data.bioontology.org": 0.4,
    "www.ncbi.nlm.nih.gov": 0.5,
    "www.ebi.ac.uk": 0.5,
    "api.platform.opentargets.org": 0.4,
    "dgidb.org": 0.4,
    "string-db.org": 0.4,
    "api.openalex.org": 0.3,
    "api.tavily.com": 0.5,
    "spoke.rbvi.ucsf.edu": 1.0,
    "api-v3.monarchinitiative.org": 0.5,
}

DEFAULT_TIMEOUT = 20.0

#: 瞬时故障重试：外部库（Europe PMC 尤其明显）偶发超时/5xx/429，
#: 过去 get_json 只发一次请求，失败就直接返回 None，于是工具层报
#: "文献检索失败（无返回）"，ReAct 智能体就此放弃 —— 机制检索拿不到任何分子材料。
#: 实测同一条检索式 `TET2 5-methylcytosine spaceflight` 会间歇性失败。
#:
#: 500 特意**不**重试：SPOKE 对不存在的路径
#: （如 ``/search/CellularComponent/DNA methylation``）稳定返回 500，
#: 重试 3 次只是把 3 倍无用请求打到对方，并让整条检索慢好几倍（实测一次推理
#: 因为这类重试多花了好几分钟）。连接异常仍然重试。
RETRY_ATTEMPTS = 3
RETRY_BACKOFF = 0.8
RETRY_STATUS = frozenset({429, 502, 503, 504})


@dataclass
class ApiCallStats:
    hits: int = 0
    misses: int = 0
    errors: int = 0
    by_source: Dict[str, int] = field(default_factory=dict)

    def record(self, source: str, cache_hit: bool, error: bool = False) -> None:
        if cache_hit:
            self.hits += 1
        else:
            self.misses += 1
            self.by_source[source] = self.by_source.get(source, 0) + 1
        if error:
            self.errors += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "errors": self.errors,
            "live_calls_by_source": dict(self.by_source),
        }


class ExternalKGCache:
    def __init__(self, cache_dir: Optional[Path] = None, enabled: bool = True):
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.enabled = enabled
        self._lock = threading.Lock()
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(source: str, payload: str) -> str:
        digest = hashlib.md5(payload.encode("utf-8")).hexdigest()[:20]
        safe_source = "".join(c if c.isalnum() or c in "-_" else "_" for c in source)
        return f"{safe_source}_{digest}.json"

    def get(self, source: str, payload: str) -> Optional[Any]:
        if not self.enabled:
            return None
        path = self.cache_dir / self._key(source, payload)
        if not path.exists():
            return None
        try:
            with self._lock, open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def set(self, source: str, payload: str, value: Any) -> None:
        if not self.enabled:
            return
        path = self.cache_dir / self._key(source, payload)
        try:
            with self._lock, open(path, "w", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False)
        except Exception as exc:
            logger.debug("cache write failed: %s", exc)


class ExternalKGClient:
    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
        timeout: float = DEFAULT_TIMEOUT,
        user_agent: str = "SpaceKG-Validator/1.0 (+https://github.com/)",
    ):
        self.cache = ExternalKGCache(cache_dir, enabled=use_cache)
        self.timeout = timeout
        self.stats = ApiCallStats()
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": user_agent,
            "Accept": "application/json, text/plain, */*",
        })
        self._last_call: Dict[str, float] = {}
        self._throttle_lock = threading.Lock()

    def _throttle(self, url: str) -> None:
        try:
            from urllib.parse import urlparse
            host = urlparse(url).netloc
        except Exception:
            host = ""
        interval = HOST_MIN_INTERVAL.get(host, 0.2)
        with self._throttle_lock:
            last = self._last_call.get(host, 0.0)
            wait = interval - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            self._last_call[host] = time.time()

    def get_json(self, source, url, params=None, headers=None):
        params = params or {}
        payload = url + "?" + urlencode(sorted((k, str(v)) for k, v in params.items()))
        cached = self.cache.get(source, payload)
        if cached is not None:
            self.stats.record(source, cache_hit=True)
            return cached

        self.stats.record(source, cache_hit=False)
        last_err = "未知错误"
        for attempt in range(RETRY_ATTEMPTS):
            self._throttle(url)
            try:
                resp = self._session.get(url, params=params, headers=headers,
                                         timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    self.cache.set(source, payload, data)
                    return data
                if resp.status_code not in RETRY_STATUS:
                    logger.debug("[%s] HTTP %s for %s", source, resp.status_code, url)
                    return None
                last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                self.stats.errors += 1
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < RETRY_ATTEMPTS:
                time.sleep(RETRY_BACKOFF * (2 ** attempt))
        # 重试耗尽：抬到 warning 级别 —— 静默的 None 会一路变成"查不到证据"，
        # 让整条检索看起来像是"文献里确实没有"，这个假象此前只留在 debug 里。
        logger.warning("[%s] 请求失败（已重试 %d 次）：%s（%s）",
                       source, RETRY_ATTEMPTS, last_err, url)
        return None

    def get_text(self, source, url, params=None):
        params = params or {}
        payload = "TEXT::" + url + "?" + urlencode(sorted((k, str(v)) for k, v in params.items()))
        cached = self.cache.get(source, payload)
        if cached is not None:
            self.stats.record(source, cache_hit=True)
            return cached.get("text")

        self.stats.record(source, cache_hit=False)
        self._throttle(url)
        try:
            resp = self._session.get(url, params=params, timeout=self.timeout)
            if resp.status_code != 200:
                return None
            text = resp.text
        except Exception as exc:
            self.stats.errors += 1
            logger.debug("[%s] request failed: %s", source, exc)
            return None

        self.cache.set(source, payload, {"text": text})
        return text

    def post_json(self, source, url, json_body=None, headers=None, data=None):
        payload = "POST::" + url + "::" + json.dumps(json_body or data, sort_keys=True, ensure_ascii=False)
        cached = self.cache.get(source, payload)
        if cached is not None:
            self.stats.record(source, cache_hit=True)
            return cached

        self.stats.record(source, cache_hit=False)
        self._throttle(url)
        try:
            if json_body is not None:
                resp = self._session.post(url, json=json_body, headers=headers, timeout=self.timeout)
            else:
                resp = self._session.post(url, data=data, headers=headers, timeout=self.timeout)
            if resp.status_code != 200:
                logger.debug("[%s] HTTP %s for %s", source, resp.status_code, url)
                return None
            result = resp.json()
        except Exception as exc:
            self.stats.errors += 1
            logger.debug("[%s] request failed: %s", source, exc)
            return None

        self.cache.set(source, payload, result)
        return result

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass

    def __enter__(self) -> "ExternalKGClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


_shared_client: Optional[ExternalKGClient] = None
_shared_lock = threading.Lock()


def get_shared_client() -> ExternalKGClient:
    global _shared_client
    with _shared_lock:
        if _shared_client is None:
            _shared_client = ExternalKGClient()
        return _shared_client


__all__ = [
    "ExternalKGClient",
    "ExternalKGCache",
    "ApiCallStats",
    "get_shared_client",
    "DEFAULT_CACHE_DIR",
]