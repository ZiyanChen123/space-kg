import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel

from .data_types import IntermediateOutput
from .llm_factory import LLMFactory
from .config import PipelineConfig

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any], name: str = "BaseAgent"):
        self.llm_factory = llm_factory
        self.config = config
        self.name = name
        self.system_prompt = ""
        self._pipeline_config = None
        self._token_usage = {"prompt": 0, "completion": 0, "total": 0}

    @property
    def pipeline_config(self) -> PipelineConfig:
        if self._pipeline_config is None:
            self._pipeline_config = PipelineConfig()
        return self._pipeline_config

    @abstractmethod
    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        pass

    def _build_llm(
        self,
        model: str = None,
        temperature: float = 0.0,
        timeout: float = None,
        max_tokens: int = None,
    ) -> "ChatOpenAI":
        if timeout is None:
            timeout = self.config.get("timeout", self.config.get("llm_timeout", 600.0))
        # Note: for the local provider LLMFactory.create() deliberately drops
        # max_tokens so LM Studio manages the context window itself. Passing a value
        # here would be silently ignored, so it is not invented.
        return self.llm_factory.create(
            model=model, temperature=temperature, timeout=timeout, max_tokens=max_tokens
        )

    async def _call_llm(
        self,
        llm,
        messages: list,
    ) -> Union[dict, "BaseModel", str]:
        """
        调用 LLM，强制结构化输出（如果 LLM 配置了 output_schema）。
        如果结构化输出解析失败，直接抛出异常，不进行任何 fallback。
        保留 token 统计。
        """
        is_structured = hasattr(llm, "output_schema") and llm.output_schema is not None

        if is_structured:
            # 结构化调用
            response = await llm.ainvoke(messages)

            # 提取 token 使用量
            usage = self._extract_usage(response)
            if usage:
                self._token_usage["prompt"] += usage.get("prompt_tokens", 0)
                self._token_usage["completion"] += usage.get("completion_tokens", 0)
                self._token_usage["total"] += usage.get("total_tokens", 0)

            if isinstance(response, dict):
                # include_raw=True 的情况，检查 'parsed' 键
                parsed = response.get("parsed")
                if parsed is None:
                    # 解析失败，抛出异常
                    parsing_error = response.get("parsing_error", "unknown parsing error")
                    raise RuntimeError(f"Structured output parsing failed: {parsing_error}")
                return parsed
            else:
                # include_raw=False 或默认，直接返回 Pydantic 对象
                return response

        else:
            # 非结构化调用：直接返回字符串内容
            response = await llm.ainvoke(messages)
            usage = self._extract_usage(response)
            if usage:
                self._token_usage["prompt"] += usage.get("prompt_tokens", 0)
                self._token_usage["completion"] += usage.get("completion_tokens", 0)
                self._token_usage["total"] += usage.get("total_tokens", 0)
            return response.content

    def _extract_usage(self, response) -> Dict[str, int]:
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            meta = response.usage_metadata
            return {
                "prompt_tokens": meta.get("input_tokens", 0),
                "completion_tokens": meta.get("output_tokens", 0),
                "total_tokens": meta.get("total_tokens", 0),
            }
        if hasattr(response, "response_metadata"):
            meta = response.response_metadata
            if "token_usage" in meta:
                tu = meta["token_usage"]
                return {
                    "prompt_tokens": tu.get("prompt_tokens", 0),
                    "completion_tokens": tu.get("completion_tokens", 0),
                    "total_tokens": tu.get("total_tokens", 0),
                }
            elif "usage" in meta:
                tu = meta["usage"]
                return {
                    "prompt_tokens": tu.get("prompt_tokens", 0),
                    "completion_tokens": tu.get("completion_tokens", 0),
                    "total_tokens": tu.get("total_tokens", 0),
                }
        if hasattr(response, "additional_kwargs"):
            ak = response.additional_kwargs
            if "usage" in ak:
                tu = ak["usage"]
                return {
                    "prompt_tokens": tu.get("prompt_tokens", 0),
                    "completion_tokens": tu.get("completion_tokens", 0),
                    "total_tokens": tu.get("total_tokens", 0),
                }
        return {}

    def _log_step(self, io: IntermediateOutput, message: str, elapsed: float):
        logger.info(f"[{self.name}] {message} ({elapsed:.2f}s)")
        io.add_agent_log(self.name, "completed", elapsed, {"message": message})

    def get_token_usage(self) -> Dict[str, int]:
        return self._token_usage.copy()

    def reset_token_usage(self):
        self._token_usage = {"prompt": 0, "completion": 0, "total": 0}

    def __repr__(self) -> str:
        return f"{self.name}"

    async def shutdown(self) -> None:
        """子类可覆盖以释放资源（HTTP 客户端、文件句柄等）。默认无操作。"""
        return None
