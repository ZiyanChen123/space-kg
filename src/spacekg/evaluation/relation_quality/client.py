"""Asynchronous OpenAI-compatible judging client."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .rubric import PROMPT_SIGNATURE, REPAIR_MESSAGE, parse_reply

DEFAULT_BASE_URL = "http://127.0.0.1:8100/v1"
DEFAULT_MODEL = "DeepSeek-R1-Distill-Qwen-32B"

def resolve_endpoint(
    base_url: str = "", model: str = "", api_key: str = ""
) -> Tuple[str, str, str]:
    """CLI 参数 > 环境变量（AUD_BASE_URL / AUDIT_MODEL / AUD_API_KEY）> 本地默认。"""
    base = (
        base_url
        or os.getenv("AUD_BASE_URL")
        or os.getenv("AUDIT_BASE_URL")
        or DEFAULT_BASE_URL
    ).strip()
    resolved_model = (
        model
        or os.getenv("AUDIT_MODEL")
        or os.getenv("AUD_SERVED_NAME")
        or DEFAULT_MODEL
    ).strip()
    key = (api_key or os.getenv("AUD_API_KEY") or "local-no-key").strip()
    return base, resolved_model, key

def _record_usage(resp: Any, model: str = "") -> None:
    """把 token 用量记进统一账本；失败不影响判定。"""
    try:
        usage = getattr(resp, "usage", None)
        if usage is None:
            return
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        )
        from spacekg.agents.llm_factory import record_usage

        record_usage(prompt_tokens, completion_tokens, total_tokens, model=model)
    except Exception:
        pass

def _message_texts(message: Any) -> List[str]:
    """从一条回复里取出可解析的文本：content 优先，再回退 reasoning_content。"""
    texts: List[str] = []
    content = str(getattr(message, "content", "") or "").strip()
    if content:
        texts.append(content)
    extra = getattr(message, "model_extra", None) or {}
    reasoning = str(
        getattr(message, "reasoning_content", "") or extra.get("reasoning_content") or ""
    ).strip()
    if reasoning and reasoning not in texts:
        texts.append(reasoning)
    return texts

@dataclass
class JudgeResult:
    """一次单元判定的结果（重试后的最终态）。"""

    parsed: Optional[Dict[str, Any]] = None
    raw_text: str = ""
    reasoning_text: str = ""
    error: Optional[str] = None
    attempts: int = 0
    prompt_signature: str = PROMPT_SIGNATURE
    finish_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.parsed is not None

    def to_row_fields(self) -> Dict[str, Any]:
        """转成输出行需要的字段（全离散四轴，无总判）。"""
        parsed = self.parsed or {}
        fields: Dict[str, Any] = {
            "support": parsed.get("support"),
            "factual": parsed.get("factual"),
            "specificity": parsed.get("specificity"),
            "endpoint": parsed.get("endpoint"),
            "reason": parsed.get("reason") or "",
            "unparsed": not self.ok,
            "parse_error": None if self.ok else (self.error or "unparsed"),
            "attempts": self.attempts,
            "prompt_signature": self.prompt_signature,
            "raw_reply_chars": len(self.raw_text or ""),
            "reasoning_reply_chars": len(self.reasoning_text or ""),
            "finish_reason": self.finish_reason or "",
        }
        return fields

class RubricClient:
    """OpenAI 兼容判定客户端；构造时不联网，首次 ``judge`` 才建连接。"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        timeout: float = 600.0,
        retries: int = 2,
        temperature: float = 0.0,
        reasoning_effort: str = "",
    ):
        self.base_url, self.model, self.api_key = resolve_endpoint(base_url, model, api_key)
        self.timeout = float(timeout)
        self.retries = max(0, int(retries))
        self.temperature = float(temperature)
        self.reasoning_effort = str(reasoning_effort or "").strip()
        self._client: Any = None

    def _request_kwargs(self) -> Dict[str, Any]:
        """推理模型（如 Qwen3.5）可传 ``reasoning_effort='none'`` 关闭 thinking。"""
        if self.reasoning_effort:
            return {"extra_body": {"reasoning_effort": self.reasoning_effort}}
        return {}

    def _ensure_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key or "local-no-key",
                timeout=self.timeout,
                max_retries=0,  # 重试统一由本层控制，便于统计 attempts
            )
        return self._client

    async def judge(
        self,
        messages: List[Dict[str, str]],
        prompt_signature: str = PROMPT_SIGNATURE,
    ) -> JudgeResult:
        """对一组 messages 判定一次，负责重试与 JSON 修复提示。"""
        attempts = self.retries + 1
        base_messages = list(messages)
        current = list(base_messages)
        last_text = ""
        last_reasoning = ""
        last_error: Optional[str] = None
        last_finish = ""

        for attempt in range(1, attempts + 1):
            try:
                client = self._ensure_client()
                resp = await client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=current,
                    **self._request_kwargs(),
                )
                _record_usage(resp, self.model)
                message = resp.choices[0].message
                last_finish = str(getattr(resp.choices[0], "finish_reason", "") or "")
                texts = _message_texts(message)
                last_reasoning = texts[1] if len(texts) > 1 else ""
                last_text = texts[0] if texts else ""

                # 截断（finish_reason=length）意味着思考/输出把预算吃满了：正文可能为空或
                # 只有半截草稿。此时**绝不能**回退去解析 reasoning_content，否则会把思考
                # 中途的草稿 JSON 当成最终判定静默接受。直接记为 unparsed 并停止重试
                # （同样预算下重试必然再次截断，repair 只会更糟）。
                if last_finish == "length":
                    last_error = (
                        "truncated by token budget (finish_reason=length; "
                        f"reasoning_chars={len(last_reasoning)})"
                    )
                    break

                parse_error = "empty reply"
                for text in texts:
                    parsed, error = parse_reply(text)
                    if parsed is not None:
                        return JudgeResult(
                            parsed=parsed,
                            raw_text=last_text,
                            reasoning_text=last_reasoning,
                            error=None,
                            attempts=attempt,
                            prompt_signature=prompt_signature,
                            finish_reason=last_finish,
                        )
                    parse_error = error or parse_error
                last_error = parse_error
            except Exception as exc:  # 网络/超时/服务端错误：重试
                last_error = f"{type(exc).__name__}: {exc}"[:300]
                if attempt < attempts:
                    await asyncio.sleep(min(2 ** attempt, 8))
                continue

            if attempt < attempts:
                current = base_messages + [
                    {"role": "assistant", "content": (last_text or "")[:4000]},
                    {"role": "user", "content": REPAIR_MESSAGE},
                ]

        return JudgeResult(
            parsed=None,
            raw_text=last_text,
            reasoning_text=last_reasoning,
            error=last_error or "unparsed judge reply",
            attempts=attempts,
            prompt_signature=prompt_signature,
            finish_reason=last_finish,
        )

    async def aclose(self) -> None:
        client = self._client
        self._client = None
        if client is not None and hasattr(client, "close"):
            try:
                await client.close()
            except Exception:
                pass

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "JudgeResult",
    "RubricClient",
    "resolve_endpoint",
]