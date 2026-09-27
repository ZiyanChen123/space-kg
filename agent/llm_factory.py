import os
import time
import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, TYPE_CHECKING
from enum import Enum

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


class LLMProvider(Enum):
    ICOMPIFY = "icompify"
    SILICONFLOW = "siliconflow"
    LOCAL = "local"


class _RetryingChat:
    """
    给 ChatOpenAI 加一层**连接级重试**。

    为什么需要这层：LangChain/OpenAI 客户端自带的 ``max_retries`` 只处理
    429/5xx 这类 HTTP 状态码，对**连接被重置、代理抖动、读取超时**等网络层
    异常（``OpenAIConnectionError`` / ``APITimeoutError``）不重试。
    在批量实验里这类瞬时故障会直接让单条样本失败，污染统计结果。

    该包装只重试网络层异常，**不重试**业务性错误（鉴权失败、参数错误等），
    避免把真正的配置问题掩盖成"重试后仍失败"。

    对调用方完全透明：转发属性访问，并实现与 ``ChatOpenAI`` 相同的
    ``ainvoke`` / ``invoke`` / ``with_structured_output`` 接口。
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

    # -- 重试逻辑 -----------------------------------------------------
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
        last: BaseException = RuntimeError(
            f"LLM call gave up after {self._max_attempts} attempts"
        )
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await self._llm.ainvoke(*args, **kwargs)
            except Exception as exc:
                last = exc
                if attempt >= self._max_attempts or not self._is_retryable(exc):
                    raise
                delay = self._base_delay * (2 ** (attempt - 1))
                logger.warning("LLM 调用失败（%s），%.1fs 后重试 %d/%d",
                               type(exc).__name__, delay, attempt, self._max_attempts)
                await asyncio.sleep(delay)
        raise last

    def invoke(self, *args, **kwargs):
        last: BaseException = RuntimeError(
            f"LLM call gave up after {self._max_attempts} attempts"
        )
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
        """结构化输出同样走重试包装。"""
        return _RetryingChat(
            self._llm.with_structured_output(*args, **kwargs),
            max_attempts=self._max_attempts,
            base_delay=self._base_delay,
        )


class LLMFactory:
    def __init__(
        self,
        debug: bool = False,
        provider: str = None
    ):
        # 主用 LLM (Icompify)
        self.llm_primary_base_url = os.getenv("ICOMPIFY_BASE_URL")
        self.llm_primary_api_keys = self._load_api_keys("ICOMPIFY_API_KEY")
        self.llm_primary_model = os.getenv("ICOMPIFY_MODEL", "deepseek-ai/DeepSeek-V4-Flash")

        # 备用 LLM (SiliconFlow)
        self.llm_secondary_base_url = os.getenv("SILICONFLOW_BASE_URL")
        self.llm_secondary_api_keys = self._load_api_keys("SILICONFLOW_API_KEY")
        self.llm_secondary_model = os.getenv("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4-Flash")

        # 本地 LLM (LM Studio)
        self.llm_local_base_url = os.getenv("LOCAL_BASE_URL", "http://localhost:1234/v1")
        self.llm_local_api_keys = self._load_api_keys("LOCAL_API_KEY") or ["lm-studio"]
        self.llm_local_model = os.getenv("LOCAL_MODEL", "qwen/qwen3.5-9b")

        # 默认使用本地模型
        self._provider = provider or os.getenv("LLM_PROVIDER", "local")
        try:
            self._provider_enum = LLMProvider(self._provider.lower())
        except ValueError:
            logger.warning(f"Unknown provider '{self._provider}', falling back to local")
            self._provider_enum = LLMProvider.LOCAL
            self._provider = "local"

        self._set_provider_config(self._provider_enum)

        # Embedding 配置
        self.embedding_base_url = os.getenv("SILICONFLOW_BASE_URL")
        self.embedding_api_keys = self._load_api_keys("SILICONFLOW_API_KEY")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

        self._llm_cache: Dict[Tuple, "_RetryingChat"] = {}
        self._embedding_cache: Dict[Tuple, Any] = {}
        self._debug = debug or os.getenv("DEBUG", "false").lower() == "true"

        if self._debug:
            logger.info(f"LLM provider: {self._provider}")
            logger.info(f"LLM base_url: {self.llm_base_url}")
            logger.info(f"LLM model: {self.llm_model}")
            logger.info(f"LLM keys: {len(self.llm_api_keys)}")

    def _set_provider_config(self, provider: LLMProvider):
        if provider == LLMProvider.ICOMPIFY:
            self.llm_base_url = self.llm_primary_base_url
            self.llm_api_keys = self.llm_primary_api_keys.copy()
            self.llm_model = self.llm_primary_model
        elif provider == LLMProvider.SILICONFLOW:
            self.llm_base_url = self.llm_secondary_base_url
            self.llm_api_keys = self.llm_secondary_api_keys.copy()
            self.llm_model = self.llm_secondary_model
        elif provider == LLMProvider.LOCAL:
            self.llm_base_url = self.llm_local_base_url
            self.llm_api_keys = self.llm_local_api_keys.copy()
            self.llm_model = self.llm_local_model
        else:
            self.llm_base_url = self.llm_primary_base_url
            self.llm_api_keys = self.llm_primary_api_keys.copy()
            self.llm_model = self.llm_primary_model

        self._key_to_base_url = {k: self.llm_base_url for k in self.llm_api_keys}
        self._key_to_model = {k: self.llm_model for k in self.llm_api_keys}

    def _load_api_keys(self, env_var: str) -> List[str]:
        keys_str = os.getenv(env_var, "")
        if not keys_str:
            return []
        keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        return keys or [keys_str.strip()]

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
            if not self.llm_api_keys:
                raise ValueError(f"No LLM API key available for provider: {self._provider}")
            api_key = self.llm_api_keys[0]
            if base_url is None:
                base_url = self.llm_base_url
            if model is None:
                model = self.llm_model

        if base_url is None:
            base_url = self._key_to_base_url.get(api_key, self.llm_base_url)
        if model is None:
            model = self._key_to_model.get(api_key, self.llm_model)

        extra_body = None

        # 本地模型（Ollama / LM Studio）：关掉"思考"（reasoning）模式。
        #
        # qwen3.5:9b 默认会先输出几千 token 的隐藏推理再给答案。实测同一个块
        # （2893 字符、16 个实体、prompt 6879 字符）：
        #     思考开: output_tokens=8271  耗时 270s  可见输出 3207 字符 / 5 条关系
        #     思考关: output_tokens= 591  耗时  20s  可见输出 2021 字符 / 4 条关系
        # 8271 token 却只有 3207 字符可见 —— 多出来的 ~7400 token 全是推理内容，
        # 而 Ollama 的 OpenAI 兼容接口**不返回**推理内容（additional_kwargs 里为空），
        # 所以这些 token 完全不可见，只表现为"每次调用慢 10 倍以上"，
        # 并顶穿 chunk_timeout 导致整块关系丢失。
        #
        # 不设输出长度上限（推理内容也占 token，一设上限就会把 JSON 截断）。
        # 上下文长度（OLLAMA_CONTEXT_LENGTH）才是真正的边界。
        if self._provider == "local":
            effort = None
            try:
                from .config import PipelineConfig

                effort = PipelineConfig().get_nested("agent.llm.local_reasoning_effort")
            except Exception:
                effort = None
            if effort is None:
                effort = "none"
            if str(effort).strip() and str(effort).strip().lower() != "default":
                extra_body = {"reasoning_effort": str(effort).strip()}
            if self._debug:
                logger.debug(f"[LLMFactory] Local mode, extra_body={extra_body}")

        elif self._provider == "siliconflow":
            extra_body = {"enable_thinking": False}
            if self._debug:
                logger.debug("[LLMFactory] SiliconFlow: enable_thinking=False")

        # One client per distinct configuration. Building a fresh ChatOpenAI per call
        # created a new httpx connection pool every time — ~300 per paper for entity
        # extraction alone (chunks x retries x agents), none of them ever closed.
        cache_key = (
            self._provider, model, base_url, api_key, temperature,
            timeout, max_tokens, max_retries,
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
