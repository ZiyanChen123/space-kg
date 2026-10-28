import os
import time
import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI
    from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

ENV_PATH = Path(__file__).parent.parent / "config" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
else:
    load_dotenv()

#: 本地 Ollama / LM Studio 不校验密钥，但 OpenAI 客户端要求 api_key 非空
#: （空串会抛 "Missing credentials"），所以没配密钥时用这个占位串。
LOCAL_PLACEHOLDER_KEY = "local-no-key"

#: 成本采集开关：指向一个 JSONL 文件路径即启用（不设则不写、不影响任何调用）。
#: 每次 LLM 调用成功/失败各写一行，字段见 :func:`_usage_payload`。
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
    except Exception:  # noqa: BLE001 - 采集失败绝不能影响主流程
        logger.debug("usage log failed", exc_info=True)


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
            _record_line({
                "ts": time.time(),
                "model": llm_output.get("model_name") or model_label,
                "base_url": base_url,
                "elapsed_ms": round(elapsed_ms, 1),
                "ok": True,
                "error": "",
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            })

        def on_llm_error(self, error, *, run_id=None, **kwargs):
            started = self._started.pop(run_id, None)
            elapsed_ms = (time.monotonic() - started) * 1000.0 if started else 0.0
            _record_line({
                "ts": time.time(),
                "model": model_label,
                "base_url": base_url,
                "elapsed_ms": round(elapsed_ms, 1),
                "ok": False,
                "error": f"{type(error).__name__}: {error}"[:200],
            })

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

    #: 需要重试的异常类名（LangChain 异常类名跨版本略有差异，按名匹配）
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

    # -- 透明转发 -----------------------------------------------------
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

        # 生效接入点：显式传入 > .env > 内置默认（本地 Ollama 的 OpenAI 兼容口）。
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
            # 空串也当成"没配"：OpenAI 客户端不接受空 api_key（会抛 Missing credentials），
            # 而本地 Ollama / LM Studio 根本不校验，给个占位串即可。
            self.llm_api_keys = [ep.api_key] if ep.api_key else [LOCAL_PLACEHOLDER_KEY]
        else:
            self.llm_api_keys = (
                self._load_api_keys("LLM_API_KEY")
                or self._load_api_keys("LOCAL_API_KEY")
                or [LOCAL_PLACEHOLDER_KEY]
            )

        #: .env 里配置的那一个接入点。只有当下发的 base_url 与它一致时才关思考模式
        #: （Ollama 专有参数，云端接口收到会报错）。
        self._env_base_url = os.getenv("LLM_BASE_URL") or os.getenv("LOCAL_BASE_URL") or ""

        # 嵌入模型：与 LLM 分开配置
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
        """本地接入点返回要下发的 reasoning_effort，云端返回 None。"""
        if not base_url or not self._env_base_url:
            return None
        if base_url.rstrip("/") != self._env_base_url.rstrip("/"):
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

        # 本地模型（Ollama / LM Studio）：关掉"思考"（reasoning）模式。隐藏推理不计入
        # 可见输出，只表现为每次调用慢一个数量级，并顶穿 chunk_timeout 丢整块结果。
        # 不设输出长度上限（推理内容也占 token，一设上限就会把 JSON 截断），真正的边界是
        # 上下文长度（OLLAMA_CONTEXT_LENGTH）。只在**用 .env 里那一个本地接入点**时下发：
        # reasoning_effort 是 Ollama 的扩展字段，换成云端 base_url 会被服务端拒绝。
        if self._reasoning_effort(base_url) is not None:
            extra_body = {"reasoning_effort": self._reasoning_effort(base_url)}
            if self._debug:
                logger.debug(f"[LLMFactory] extra_body={extra_body}")

        # One client per distinct configuration: building a fresh ChatOpenAI per call
        # leaked a new httpx connection pool every time, none of them ever closed.
        cache_key = (
            model,
            base_url,
            api_key,
            temperature,
            timeout,
            max_tokens,
            max_retries,
            tuple(sorted((extra_body or {}).items())),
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
                # 关系抽取等环节走流式（astream + 跑飞守卫）；不显式要 usage 时，
                # OpenAI 兼容口不会在流里返回 token 统计，成本采集会缺一半数据。
                stream_options={"include_usage": True},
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

        client = OpenAIEmbeddings(
            model=model,
            base_url=self.embedding_base_url,
            api_key=api_key,
            timeout=timeout,
        )
        self._embedding_cache[cache_key] = client
        return client


# ======================================================================
# 命令行接入点参数（各脚本共用，避免每个入口各写一份）
# ======================================================================


def add_llm_cli_args(parser) -> None:
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI 兼容接口地址，如 http://gpu01:11434/v1（默认取 config/.env）",
    )
    parser.add_argument(
        "--api-key", default=None, help="接口密钥（默认取 config/.env；本地 Ollama 可留空）"
    )
    parser.add_argument("--model", default=None, help="模型名（默认取 config/.env）")


def endpoint_from_args(args) -> Optional[LLMEndpoint]:
    if not any(getattr(args, k, None) for k in ("base_url", "api_key", "model")):
        return None
    return LLMEndpoint(
        base_url=getattr(args, "base_url", None),
        api_key=getattr(args, "api_key", None),
        model=getattr(args, "model", None),
    )
