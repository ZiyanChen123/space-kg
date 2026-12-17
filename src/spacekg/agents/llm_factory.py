from spacekg.paths import ROOT  # noqa: E402
"""LLM 客户端工厂与 token 记账。解析端点、创建 chat/embedding 客户端并记录调用用量。"""

import os
import time
import asyncio
import contextvars
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Iterator, List, Optional, Tuple, TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI
    from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

ENV_PATH = ROOT / "config" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
else:
    load_dotenv()

LOCAL_PLACEHOLDER_KEY = "local-no-key"

def _install_ipv4_only() -> None:
    """把 ``socket.getaddrinfo`` 限定在 AF_INET（进程级，幂等）。

    校园网节点常出现"域名有 AAAA 但 IPv6 没有路由"：解析优先返回 IPv6，
    连接会一直等到超时（curl 同样现象：卡满 25s 后 000），而 IPv4 其实是通的。
    设置 ``FORCE_IPV4=1`` 即可绕开。只影响本进程，不影响别的服务。
    """
    import socket

    if getattr(socket, "_spacekg_ipv4_only", False):
        return
    _orig = socket.getaddrinfo

    def _v4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _v4
    socket._spacekg_ipv4_only = True
    logger.info("FORCE_IPV4=1：DNS 解析已限定为 IPv4")

if os.getenv("FORCE_IPV4", "").strip().lower() in {"1", "true", "yes"}:
    _install_ipv4_only()

USAGE_LOG_ENV = "LLM_USAGE_LOG"
_usage_lock = None

def _record_line(payload: Dict[str, Any]) -> None:
    """把一条调用记录追加到 ``LLM_USAGE_LOG``（未设置则什么都不做）。"""
    path = os.getenv(USAGE_LOG_ENV, "").strip()
    if not path:
        return
    try:
        import json
        import threading

        global _usage_lock
        if _usage_lock is None:
            _usage_lock = threading.Lock()
        line = json.dumps(payload, ensure_ascii=False)
        with _usage_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        logger.debug("usage log failed", exc_info=True)

_USAGE_SCOPE: contextvars.ContextVar[Optional[Dict[str, int]]] = contextvars.ContextVar(
    "llm_usage_scope", default=None
)

@contextmanager
def usage_scope() -> Iterator[Dict[str, int]]:
    counter = {"prompt": 0, "completion": 0, "total": 0, "calls": 0,
               "estimated_calls": 0}
    token = _USAGE_SCOPE.set(counter)
    try:
        yield counter
    finally:
        _USAGE_SCOPE.reset(token)

_TOKEN_CAL = None

def estimate_tokens(text: str) -> int:
    """Estimate material tokens with the locally calibrated Qwen tokenizer proxy.

    Falls back to char/4 only when tiktoken or the calibration file is absent.
    """
    global _TOKEN_CAL
    if _TOKEN_CAL is None:
        try:
            import json as _json
            import tiktoken as _tiktoken
            cal_path = ROOT / "data/eval_local/token_calibration.json"
            d = _json.loads(cal_path.read_text(encoding="utf-8"))
            _TOKEN_CAL = (float(d.get("slope", 1.0)), float(d.get("intercept", 0.0)),
                          _tiktoken.get_encoding("cl100k_base"))
        except Exception:
            _TOKEN_CAL = (0.0, 0.0, None)
    slope, intercept, enc = _TOKEN_CAL
    if enc is None:
        return max(1, int(len(text or "") / 4))
    return max(1, int(round(slope * len(enc.encode(text or "")) + intercept)))

def record_usage(prompt_tokens: int = 0, completion_tokens: int = 0,
                 total_tokens: Optional[int] = None, model: str = "",
                 base_url: str = "", estimated: bool = False) -> None:
    """Record one LLM/embedding call into the current scope and the global log.

    ``estimated=True`` marks calls whose usage was reconstructed with
    :func:`estimate_tokens` (LightRAG and local embeddings), so downstream
    tables can separate exact provider usage from estimates.
    """
    pt = int(prompt_tokens or 0)
    ct = int(completion_tokens or 0)
    tt = int(total_tokens if total_tokens is not None else pt + ct)
    scope = _USAGE_SCOPE.get()
    if scope is not None:
        scope["calls"] += 1
        scope["prompt"] += pt
        scope["completion"] += ct
        scope["total"] += tt
        if estimated:
            scope["estimated_calls"] += 1
    _record_line({"ts": time.time(), "model": model, "base_url": base_url,
                  "elapsed_ms": 0.0, "ok": True, "error": "",
                  "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt,
                  "estimated": bool(estimated)})

def make_usage_callback(model_label: str = "", base_url: str = ""):
    """构造一个 LangChain 回调，采集每次 LLM 调用的 token 与耗时。

    为什么用回调而不是在 ``ainvoke`` 里记：流水线的大量调用走
    ``with_structured_output``，返回值是解析后的对象，拿不到 usage；
    回调在底层 chat 请求结束时被调用，两条路径都能覆盖。
    """
    from langchain_core.callbacks import BaseCallbackHandler

    class _UsageCallback(BaseCallbackHandler):
        def __init__(self) -> None:
            self._started: Dict[Any, float] = {}

        def on_chat_model_start(self, serialized, messages, *, run_id=None, **kwargs):
            self._started[run_id] = time.monotonic()

        def on_llm_start(self, serialized, prompts, *, run_id=None, **kwargs):
            self._started.setdefault(run_id, time.monotonic())

        def on_llm_end(self, response, *, run_id=None, **kwargs):
            started = self._started.pop(run_id, None)
            elapsed_ms = (time.monotonic() - started) * 1000.0 if started else 0.0
            llm_output = getattr(response, "llm_output", None) or {}
            usage = dict(llm_output.get("token_usage") or {})
            if not usage:
                for gen in getattr(response, "generations", []) or []:
                    for g in gen:
                        msg = getattr(g, "message", None)
                        meta = getattr(msg, "usage_metadata", None)
                        if meta:
                            usage = {
                                "prompt_tokens": meta.get("input_tokens"),
                                "completion_tokens": meta.get("output_tokens"),
                                "total_tokens": meta.get("total_tokens"),
                            }
                        if usage:
                            break
                    if usage:
                        break
            scope = _USAGE_SCOPE.get()
            if scope is not None:
                scope["calls"] += 1
                if usage:
                    scope["prompt"] += int(usage.get("prompt_tokens") or 0)
                    scope["completion"] += int(usage.get("completion_tokens") or 0)
                    scope["total"] += int(usage.get("total_tokens") or 0)
            _record_line(
                {
                    "ts": time.time(),
                    "model": llm_output.get("model_name") or model_label,
                    "base_url": base_url,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "ok": True,
                    "error": "",
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                    "estimated": False,
                }
            )

        def on_llm_error(self, error, *, run_id=None, **kwargs):
            started = self._started.pop(run_id, None)
            elapsed_ms = (time.monotonic() - started) * 1000.0 if started else 0.0
            _record_line(
                {
                    "ts": time.time(),
                    "model": model_label,
                    "base_url": base_url,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}"[:200],
                }
            )

    return _UsageCallback()

@dataclass
class LLMEndpoint:
    """一次任务使用的 LLM 接入点（OpenAI 兼容接口）。

    三项都可以留空：留空的部分回落到 ``config/.env``。界面上填了就以界面为准，
    这样换后端不用改服务器上的文件。``api_key`` 允许为空串（本地 Ollama 不校验）。
    """

    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None

    def cache_key(self) -> tuple:
        return (self.base_url or "", self.api_key or "", self.model or "")

    def describe(self) -> Dict[str, Any]:
        key = self.api_key or ""
        masked = f"{key[:6]}…{key[-4:]}" if len(key) > 12 else ("***" if key else "")
        return {
            "base_url": self.base_url or "",
            "model": self.model or "",
            "api_key": masked,
            "has_api_key": bool(key),
        }

class _TextJSONStructured:
    """把「普通 chat + JSON 解析」包装成 with_structured_output 的返回对象。

    LM Studio 只支持 response_format=json_schema/text；某些模型对 json_schema
    会长时间生成/卡住。``LLM_STRUCTURED_MODE=text`` 时完全不发 response_format，
    由 prompt 约束 JSON，再按 Pydantic 解析。
    """

    def __init__(self, llm, schema, max_attempts: int = 4, base_delay: float = 2.0):
        self._llm = llm
        self._schema = schema
        self._max_attempts = max(1, int(max_attempts))
        self._base_delay = max(0.0, float(base_delay))

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def _parse(self, response):
        from spacekg.evalkit.json_utils import extract_json_object

        content = getattr(response, "content", response)
        if isinstance(content, list):
            content = "".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in content)
        data = extract_json_object(str(content or ""))
        if data is None:
            raise ValueError(f"text structured output 不是合法 JSON：{str(content)[:300]}")
        validate = getattr(self._schema, "model_validate", None)
        if callable(validate):
            return validate(data)
        return self._schema.parse_obj(data)

    async def ainvoke(self, *args, **kwargs):
        last: BaseException = RuntimeError("text structured output failed")
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._parse(await self._llm.ainvoke(*args, **kwargs))
            except Exception as exc:
                last = exc
                if attempt >= self._max_attempts:
                    raise
                await asyncio.sleep(self._base_delay * (2 ** (attempt - 1)))
        raise last

    def invoke(self, *args, **kwargs):
        last: BaseException = RuntimeError("text structured output failed")
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._parse(self._llm.invoke(*args, **kwargs))
            except Exception as exc:
                last = exc
                if attempt >= self._max_attempts:
                    raise
                time.sleep(self._base_delay * (2 ** (attempt - 1)))
        raise last

class _RetryingChat:
    """
    给 ChatOpenAI 加一层**连接级重试**。

    LangChain/OpenAI 自带的 ``max_retries`` 只处理 429/5xx 这类 HTTP 状态码，对连接被
    重置、代理抖动、读取超时（``OpenAIConnectionError`` / ``APITimeoutError``）不重试，
    批量实验里这类瞬时故障会直接让单条样本失败。只重试网络层异常，**不重试**业务性错误
    （鉴权失败、参数错误等），避免把配置问题掩盖成"重试后仍失败"。

    对调用方透明：转发属性访问，并提供 ``ainvoke`` / ``invoke`` /
    ``with_structured_output``。
    """

    _RETRYABLE = (
        "OpenAIConnectionError",
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "RateLimitError",
        "ConnectError",
        "ReadTimeout",
        "RemoteProtocolError",
    )

    def __init__(self, llm, max_attempts: int = 4, base_delay: float = 2.0):
        self._llm = llm
        self._max_attempts = max(1, int(max_attempts))
        self._base_delay = max(0.0, float(base_delay))

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def __repr__(self) -> str:
        return f"<RetryingChat attempts={self._max_attempts} {self._llm!r}>"

    @classmethod
    def _is_retryable(cls, exc: BaseException) -> bool:
        name = type(exc).__name__
        if any(key in name for key in cls._RETRYABLE):
            return True
        cause = getattr(exc, "__cause__", None)
        if cause is not None and cause is not exc:
            return cls._is_retryable(cause)
        return False

    async def ainvoke(self, *args, **kwargs):
        last: BaseException = RuntimeError(f"LLM call gave up after {self._max_attempts} attempts")
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await self._llm.ainvoke(*args, **kwargs)
            except Exception as exc:
                last = exc
                if attempt >= self._max_attempts or not self._is_retryable(exc):
                    raise
                delay = self._base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "LLM 调用失败（%s），%.1fs 后重试 %d/%d",
                    type(exc).__name__,
                    delay,
                    attempt,
                    self._max_attempts,
                )
                await asyncio.sleep(delay)
        raise last

    def invoke(self, *args, **kwargs):
        last: BaseException = RuntimeError(f"LLM call gave up after {self._max_attempts} attempts")
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._llm.invoke(*args, **kwargs)
            except Exception as exc:
                last = exc
                if attempt >= self._max_attempts or not self._is_retryable(exc):
                    raise
                time.sleep(self._base_delay * (2 ** (attempt - 1)))
        raise last

    def with_structured_output(self, *args, **kwargs):
        _mode = os.getenv("LLM_STRUCTURED_MODE", "").strip().lower()
        if _mode == "text":
            schema = args[0] if args else kwargs.get("schema")
            if schema is None:
                raise ValueError("LLM_STRUCTURED_MODE=text 需要 Pydantic schema")
            return _TextJSONStructured(
                self._llm,
                schema,
                max_attempts=self._max_attempts,
                base_delay=self._base_delay,
            )
        if _mode == "json_schema" and str(kwargs.get("method") or "").lower() == "json_mode":
            kwargs["method"] = "json_schema"
        elif _mode == "json_mode":
            kwargs.setdefault("method", "json_mode")
        return _RetryingChat(
            self._llm.with_structured_output(*args, **kwargs),
            max_attempts=self._max_attempts,
            base_delay=self._base_delay,
        )

class LLMFactory:
    def __init__(
        self,
        debug: bool = False,
        endpoint: Optional[LLMEndpoint] = None,
    ):
        ep = endpoint or LLMEndpoint()

        self.llm_base_url = (
            ep.base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("LOCAL_BASE_URL")
            or "http://localhost:11434/v1"
        )
        self.llm_model = (
            ep.model or os.getenv("LLM_MODEL") or os.getenv("LOCAL_MODEL") or "qwen3.5:9b"
        )
        if ep.api_key is not None:
            self.llm_api_keys = [ep.api_key] if ep.api_key else [LOCAL_PLACEHOLDER_KEY]
        else:
            self.llm_api_keys = (
                self._load_api_keys("LLM_API_KEY")
                or self._load_api_keys("LOCAL_API_KEY")
                or [LOCAL_PLACEHOLDER_KEY]
            )

        self._env_base_url = os.getenv("LLM_BASE_URL") or os.getenv("LOCAL_BASE_URL") or ""

        self.embedding_base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv(
            "SILICONFLOW_BASE_URL"
        )
        self.embedding_api_keys = self._load_api_keys("EMBEDDING_API_KEY") or self._load_api_keys(
            "SILICONFLOW_API_KEY"
        )
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

        self._llm_cache: Dict[Tuple, "_RetryingChat"] = {}
        self._embedding_cache: Dict[Tuple, Any] = {}
        self._debug = debug or os.getenv("DEBUG", "false").lower() == "true"

        if self._debug:
            logger.info(f"LLM base_url: {self.llm_base_url}")
            logger.info(f"LLM model: {self.llm_model}")
            logger.info(f"LLM keys: {len(self.llm_api_keys)}")

    def _load_api_keys(self, env_var: str) -> List[str]:
        keys_str = os.getenv(env_var, "")
        if not keys_str:
            return []
        keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        return keys or [keys_str.strip()]

    def _reasoning_effort(self, base_url: str) -> Optional[str]:
        """Return the reasoning effort for local endpoints, or None for hosted endpoints."""
        if not base_url:
            return None
        candidates = ("localhost", "127.0.0.1", ":11434", ":11435", ":11436", "gpu01", "gpu02")
        local_hit = any(h in base_url for h in candidates)
        env_hit = bool(self._env_base_url) and base_url.rstrip("/") == self._env_base_url.rstrip(
            "/"
        )
        if not (local_hit or env_hit):
            return None
        effort = None
        try:
            from .config import PipelineConfig

            effort = PipelineConfig().get_nested("agent.llm.local_reasoning_effort")
        except Exception:
            effort = None
        effort = "none" if effort is None else str(effort).strip()
        if not effort or effort.lower() == "default":
            return None
        return effort

    def create(
        self,
        model: str = None,
        temperature: float = 0.0,
        timeout: float = None,
        max_retries: int = 0,
        api_key: str = None,
        base_url: str = None,
        max_tokens: Optional[int] = None,
        thinking: Optional[bool] = None,
    ) -> "ChatOpenAI":
        from langchain_openai import ChatOpenAI

        if timeout is None:
            try:
                from .config import PipelineConfig

                timeout = PipelineConfig().get_llm_timeout()
            except Exception:
                timeout = 600.0

        if api_key is None:
            api_key = self.llm_api_keys[0]
        if base_url is None:
            base_url = self.llm_base_url
        if model is None:
            model = self.llm_model

        extra_body = None

        _url = (base_url or "").lower()
        _effort = self._reasoning_effort(base_url)
        _backend = os.getenv("LLM_BACKEND", "").strip().lower()
        _thinking = bool(thinking)
        _answer_effort = os.getenv("LLM_ANSWER_REASONING_EFFORT", "medium").strip() or "medium"
        if ":1234" in _url or "lmstudio" in _url or "lm-studio" in _url:
            extra_body = (
                {
                    "reasoning_effort": _answer_effort,
                    "chat_template_kwargs": {"enable_thinking": True},
                }
                if _thinking
                else {
                    "reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )
            if self._debug:
                logger.debug(f"[LLMFactory] extra_body={extra_body} (LM Studio)")
        elif _backend == "vllm" or ":8000" in _url or ":8001" in _url or "vllm" in _url:
            extra_body = {"chat_template_kwargs": {"enable_thinking": _thinking}}
            if self._debug:
                logger.debug(f"[LLMFactory] extra_body={extra_body} (vLLM)")
        elif _effort is not None:
            extra_body = {
                "reasoning_effort": _answer_effort if _thinking else _effort
            }
            if self._debug:
                logger.debug(f"[LLMFactory] extra_body={extra_body} (Ollama)")
        elif _thinking:
            extra_body = {"enable_thinking": True}
            if self._debug:
                logger.debug(f"[LLMFactory] extra_body={extra_body} (cloud thinking)")
        elif os.getenv("LLM_CLOUD_DISABLE_THINKING", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        ):
            extra_body = {"enable_thinking": False}
            if self._debug:
                logger.debug(f"[LLMFactory] extra_body={extra_body}")

        cache_key = (
            model,
            base_url,
            api_key,
            temperature,
            timeout,
            max_tokens,
            max_retries,
            json.dumps(extra_body or {}, sort_keys=True, ensure_ascii=False),
        )
        cached = self._llm_cache.get(cache_key)
        if cached is not None:
            return cached

        client = _RetryingChat(
            ChatOpenAI(
                model=model,
                temperature=temperature,
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
                max_retries=max_retries,
                extra_body=extra_body,
                max_tokens=max_tokens,
                callbacks=[make_usage_callback(model, base_url)],
                stream_usage=True,
            )
        )
        self._llm_cache[cache_key] = client
        return client

    def create_embedding(
        self,
        model: str = None,
        api_key: str = None,
        timeout: float = 60.0,
    ) -> "OpenAIEmbeddings":
        from langchain_openai import OpenAIEmbeddings

        if model is None:
            model = self.embedding_model
        if api_key is None:
            if not self.embedding_api_keys:
                raise ValueError("No embedding API key available")
            api_key = self.embedding_api_keys[0]

        cache_key = ("embedding", model, self.embedding_base_url, api_key, timeout)
        cached = self._embedding_cache.get(cache_key)
        if cached is not None:
            return cached

        _base = (self.embedding_base_url or "").lower()
        _override = os.getenv("EMBEDDING_CTX_CHECK", "").strip()
        if _override in {"0", "1"}:
            ctx_check = _override == "1"
        else:
            ctx_check = _base.startswith("https://api.openai.com")

        _is_local = _base.startswith(("http://127.0.0.1", "http://localhost"))
        _chunk = int(os.getenv("EMBEDDING_CHUNK_SIZE", "64" if _is_local else "1000"))
        _timeout = float(os.getenv("EMBEDDING_TIMEOUT", "300" if _is_local else str(timeout)))

        client = OpenAIEmbeddings(
            model=model,
            base_url=self.embedding_base_url,
            api_key=api_key,
            timeout=_timeout,
            chunk_size=_chunk,
            check_embedding_ctx_length=ctx_check,
        )
        self._embedding_cache[cache_key] = client
        return client

