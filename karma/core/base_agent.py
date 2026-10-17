"""
Base agent class for the KARMA framework.

This module provides the abstract base class that all KARMA agents inherit from,
ensuring consistent interfaces and shared functionality.
"""

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
import json
import os
import re
import threading
import time
import logging
from openai import OpenAI

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for all KARMA agents.

    This class provides common functionality including LLM client management,
    token tracking, error handling, and performance monitoring.

    Attributes:
        client: OpenAI client instance
        model_name: LLM model identifier
        system_prompt: System prompt for the agent
        metrics: Performance tracking metrics
    """

    def __init__(self, client: OpenAI, model_name: str, system_prompt: str = ""):
        """
        Initialize the base agent.

        Args:
            client: OpenAI client instance
            model_name: LLM model identifier
            system_prompt: System prompt for the agent
        """
        self.client = client
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.metrics = {
            'total_calls': 0,
            'total_prompt_tokens': 0,
            'total_completion_tokens': 0,
            'total_time': 0.0,
            'error_count': 0
        }
        # Per-segment work is fanned out over a thread pool; the counters below are
        # updated from several threads at once.
        self._metrics_lock = threading.Lock()
        try:
            self.max_workers = max(1, int(os.getenv("KARMA_MAX_WORKERS", "4")))
        except ValueError:
            self.max_workers = 4

    @abstractmethod
    def process(self, *args, **kwargs) -> Any:
        """
        Main processing method for the agent.

        This method must be implemented by all concrete agent classes.
        """
        pass

    def _map_concurrent(self, func, items: List[Any]) -> List[Any]:
        """Apply ``func`` to every item, preserving order.

        ``KARMA_MAX_WORKERS`` (default 4) should match the concurrency the LLM
        server can actually serve.
        """
        items = list(items)
        if len(items) < 2 or self.max_workers <= 1:
            return [func(item) for item in items]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(func, items))

    def _make_llm_call(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None
    ) -> Tuple[str, int, int, float]:
        """
        Make a call to the LLM with error handling and metrics tracking.

        Args:
            prompt: User prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_prompt: Override system prompt for this call

        Returns:
            Tuple of (response_content, prompt_tokens, completion_tokens, processing_time)

        Raises:
            Exception: If the LLM call fails
        """
        start_time = time.time()

        try:
            messages = [
                {"role": "system", "content": system_prompt or self.system_prompt},
                {"role": "user", "content": prompt}
            ]

            call_kwargs = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature
            }

            # 各 agent 的 MAX_OUTPUT_TOKENS 仍保留，只在下发时忽略。
            _ = max_tokens

            # 本地模型关掉思考，否则 token 预算会被思考吃光、正文为空（实体抽取会整体产出 0）。
            call_kwargs["extra_body"] = {"reasoning_effort": "none"}

            response = self.client.chat.completions.create(**call_kwargs)

            message = response.choices[0].message if response.choices else None
            content = (message.content if message else None) or ""
            content = content.strip()
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            processing_time = time.time() - start_time

            if not content:
                # 成功响应但正文为空：最典型是思考型模型把 token 预算耗尽在思考上
                # （finish_reason=length），此时上层会看到"解析不出条目"却查不到原因。
                finish = getattr(response.choices[0], "finish_reason", None) if response.choices else None
                logger.warning(
                    f"{self.__class__.__name__} 响应正文为空: finish_reason={finish}, "
                    f"completion_tokens={completion_tokens}, max_tokens="
                    f"{call_kwargs.get('max_tokens')}"
                )

            # Update metrics
            with self._metrics_lock:
                self.metrics['total_calls'] += 1
                self.metrics['total_prompt_tokens'] += prompt_tokens
                self.metrics['total_completion_tokens'] += completion_tokens
                self.metrics['total_time'] += processing_time

            return content, prompt_tokens, completion_tokens, processing_time

        except Exception as e:
            processing_time = time.time() - start_time
            with self._metrics_lock:
                self.metrics['error_count'] += 1
                self.metrics['total_time'] += processing_time

            logger.error(f"{self.__class__.__name__} LLM call failed: {str(e)}")
            raise

    def _extract_float_from_text(self, text: str, default: float = 0.5) -> float:
        """
        Extract a float value from a model response.

        Args:
            text: Text containing the score
            default: Value returned when no usable number is present

        Returns:
            Extracted value clamped to [0.0, 1.0]
        """
        decimals = re.findall(r'\d*\.\d+', text)
        if decimals:
            try:
                return max(0.0, min(1.0, float(decimals[0])))
            except ValueError:
                pass

        # No decimal: accept a bare integer only when it is a plausible 0/1 score.
        integers = re.findall(r'\b\d+\b', text)
        for token in integers:
            try:
                value = float(token)
            except ValueError:
                continue
            if 0 <= value <= 1:
                return value

        return default

    @staticmethod
    def _scan_balanced(text: str, start: int) -> Optional[Any]:
        """Parse the balanced JSON value beginning at ``start``, or None."""
        opener = text[start]
        closer = "}" if opener == "{" else "]"
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        return None
        return None

    def _parse_json_response(self, response: str) -> Any:
        """Extract the first balanced JSON object *or* array from a model response."""
        if not response:
            return None

        text = response
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if fence:
            text = fence.group(1).strip()

        for match in re.finditer(r'[{\[]', text):
            parsed = self._scan_balanced(text, match.start())
            if parsed is not None:
                return parsed

        # 截断输出（生成触顶）会让整个数组没有闭合括号，上面一个都取不到。
        # 这里退一步：把能配平的**单个对象**收集起来，至少保住已生成的部分。
        salvaged = []
        for match in re.finditer(r'\{', text):
            parsed = self._scan_balanced(text, match.start())
            if isinstance(parsed, dict):
                salvaged.append(parsed)
        if salvaged:
            logger.warning(f"JSON 数组未闭合（疑似输出被截断），已按单对象抢救出 {len(salvaged)} 条")
            return salvaged
        return None

    @staticmethod
    def _as_list(payload: Any, *keys: str) -> List[Any]:
        """Coerce a parsed payload into a list of records.

        Handles the three shapes models actually emit: a bare array, an object
        wrapping the array under a known key, and a single record object.
        """
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in keys:
                value = payload.get(key)
                if isinstance(value, list):
                    return value
            return [payload] if payload else []
        return []

    def get_metrics(self) -> Dict:
        """
        Get performance metrics for this agent.

        Returns:
            Dictionary of performance metrics
        """
        with self._metrics_lock:
            return self.metrics.copy()


    def __str__(self) -> str:
        """String representation of the agent."""
        return f"{self.__class__.__name__}(model={self.model_name})"

    def __repr__(self) -> str:
        """Detailed representation of the agent."""
        return f"{self.__class__.__name__}(model={self.model_name}, calls={self.metrics['total_calls']})"