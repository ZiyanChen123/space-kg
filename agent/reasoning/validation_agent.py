"""假说外部断言核验智能体（接入推理主流程）。

对假说中的**每条断言**（二元关系、超边）调用独立的 ReAct 核验智能体，
由它在外部知识库工具返回的真实证据上逐条判断该断言是否获得外部支持。
超边整体作为一条断言核验，不拆对。

产出指标只有一个：**外部断言支持率** = 被外部证据支持的断言条数占比。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

from .hypothesis import Hypothesis
from ..validation.assertion import assertions_from_hypothesis
from ..validation.external_verifier import ExternalAssertionVerifier
from ..validation.protocol import (
    DEFAULT_ENABLE_WEB_SEARCH,
    DEFAULT_VERIFY_ITERATIONS,
)

logger = logging.getLogger(__name__)


class HypothesisValidationAgent:
    def __init__(
        self,
        llm_factory: Optional[Any] = None,
        sources: Optional[Sequence[Any]] = None,
        verifier: Optional[ExternalAssertionVerifier] = None,
        enabled: bool = True,
        max_items: int = 60,
        concurrency: int = 3,
        max_iterations: int = DEFAULT_VERIFY_ITERATIONS,
        enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH,
    ):
        self.enabled = enabled
        self.llm_factory = llm_factory
        self._sources = sources
        self._verifier = verifier
        self.max_items = max(1, int(max_items))
        self.concurrency = max(1, int(concurrency))
        self.max_iterations = max(1, int(max_iterations))
        self.enable_web_search = enable_web_search

    def _get_verifier(self) -> ExternalAssertionVerifier:
        if self._verifier is None:
            if self.llm_factory is None:
                raise RuntimeError("外部断言核验需要 LLM 骨干：未提供 llm_factory")
            self._verifier = ExternalAssertionVerifier(
                llm_factory=self.llm_factory,
                sources=self._sources,
                max_iterations=self.max_iterations,
                enable_web_search=self.enable_web_search,
            )
        return self._verifier

    async def validate(
        self,
        hypothesis: Hypothesis,
        target: str = "",
        entity_types: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}

        assertions = assertions_from_hypothesis(hypothesis.to_dict())
        if len(assertions) > self.max_items:
            assertions = assertions[: self.max_items]

        if not assertions:
            return {
                "enabled": True,
                "target": target,
                "n_assertions": 0,
                "n_supported": 0,
                "external_assertion_support_rate": None,
                "items": [],
            }

        try:
            verifier = self._get_verifier()
            if entity_types:
                verifier._tools_owner.entity_types.update(entity_types)
            results = await verifier.verify_many(
                assertions, concurrency=self.concurrency, progress=False
            )
        except Exception as exc:
            logger.warning("[ValidationAgent] 外部断言核验失败，已跳过: %s", exc)
            return {
                "enabled": True,
                "error": str(exc),
                "n_assertions": len(assertions),
                "external_assertion_support_rate": None,
                "items": [],
            }

        summary = ExternalAssertionVerifier.summarize(results)
        return {
            "enabled": True,
            "target": target,
            **summary,
            "items": [v.to_dict() for v in results],
        }


__all__ = ["HypothesisValidationAgent"]
