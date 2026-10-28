"""web_agent.py — ReAct 联网检索基线智能体。"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ..llm_factory import LLMFactory
from ..validation.assertion import parse_assertions
from .web_tools import build_web_tools

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You answer scientific questions with a web search tool and a page
reader.

Work in a ReAct loop:
1. Identify the key concepts of the question and the evidence needed.
2. Search with web_search, as often as needed, broad first and then narrow. It returns
   titles, URLs and short snippets, not page bodies.
3. When a snippet carries the fact you need, call web_fetch on that URL to read the page
   body. Use it whenever the evidence has to be read in full, not only when the snippet
   looks promising.
4. Draw the conclusion from the retrieved evidence.

Answer requirements:
- Answer in Chinese. State the conclusion first (yes / no / insufficient evidence), then
  list the supporting evidence with source numbers.
- Use only the retrieved evidence. Do not fabricate. Say "insufficient evidence" when
  nothing is found.
- Output structured assertions, in the same format the knowledge graph methods use:
  * binary: {{"kind": "binary", "head": "head entity", "relation": "relation", "tail": "tail entity"}}
  * hyperedge: {{"kind": "hyperedge", "entities": ["entity 1", "entity 2", "entity 3"], "description": "higher-order relation"}}
  * A hyperedge covers three or more entities taking part in one process. Always output
    it as a single assertion; never split it into entity pairs.
  * Output only the assertions your conclusion rests on, not every entity mentioned.
- End with one JSON line, not inside a code block:
  {"answer": "...", "confidence": 0.0-1.0, "entities": ["..."], "assertions": [{"kind": "binary", "head": "A", "relation": "inhibits", "tail": "B"}]}
"""


@dataclass
class WebAgentResult:
    query: str
    answer: str = ""
    final_json: Dict[str, Any] = field(default_factory=dict)
    entities: List[str] = field(default_factory=list)
    assertions: List[Dict[str, Any]] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    n_tool_calls: int = 0
    elapsed_seconds: float = 0.0
    error: Optional[str] = None
    raw_messages: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_final_json(text: str) -> Dict[str, Any]:
    """从最终回答里抽出末尾的 JSON 结论。

    依次尝试快速正则、嵌套 JSON 解析、从右往左 rfind 兜底。
    """
    if not text:
        return {}

    candidates = re.findall(r"\{[^{}]*\"answer\"[^{}]*\}", text, re.S)
    for cand in reversed(candidates):
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except Exception:
            continue

    try:
        from ..reasoning.json_utils import extract_json_object

        data = extract_json_object(text)
        if isinstance(data, dict) and data:
            return data
    except Exception:
        pass

    start = text.rfind("{")
    while start != -1:
        chunk = text[start:]
        try:
            data = json.loads(chunk[: chunk.rfind("}") + 1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        start = text.rfind("{", 0, start)
    return {}


class WebSearchAgent:
    def __init__(
        self,
        llm_factory: Optional[LLMFactory] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        # 20 = Qwen-Agent 的 MAX_LLM_CALL_PER_RUN（每轮最多 20 次 LLM 调用），联网基线按它对齐
        max_iterations: int = 20,
        endpoint: Optional[Any] = None,
    ):
        self.llm_factory = llm_factory or LLMFactory(endpoint=endpoint)
        self.model = model
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.tools = build_web_tools()
        self._graph = None
        self._tool_map = {t.name: t for t in self.tools}

    def _build_llm(self):
        return self.llm_factory.create(
            model=self.model,
            temperature=self.temperature,
            max_retries=1,
        )

    def _build_graph(self):
        if self._graph is not None:
            return self._graph
        try:
            from langgraph.prebuilt import create_react_agent

            self._graph = create_react_agent(
                self._build_llm(),
                self.tools,
                prompt=SYSTEM_PROMPT,
            )
        except Exception as exc:
            logger.warning("[WebAgent] LangGraph ReAct 构建失败，降级为手写循环: %s", exc)
            self._graph = False
        return self._graph

    async def answer(self, query: str) -> WebAgentResult:
        start = time.time()
        result = WebAgentResult(query=query)
        graph = self._build_graph()
        try:
            if graph:
                result = await self._answer_langgraph(query, result, graph)
            else:
                result = await self._answer_manual(query, result)
        except Exception as exc:
            logger.error("[WebAgent] 执行失败: %s", exc, exc_info=True)
            result.error = f"{type(exc).__name__}: {exc}"
            if not result.answer:
                result.answer = f"联网检索失败：{exc}"
        result.elapsed_seconds = round(time.time() - start, 2)
        return result

    async def _answer_langgraph(self, query: str, result: WebAgentResult, graph) -> WebAgentResult:
        state = await graph.ainvoke(
            {"messages": [HumanMessage(content=query)]},
            # 一次工具调用占两个超级步（agent 步 + 工具步），要给 20 轮留够
            config={"recursion_limit": max(64, self.max_iterations * 4)},
        )
        messages = state.get("messages", [])
        result.raw_messages = len(messages)

        steps: List[Dict[str, Any]] = []
        for msg in messages:
            if isinstance(msg, AIMessage):
                calls = getattr(msg, "tool_calls", None) or []
                if calls:
                    for c in calls:
                        steps.append(
                            {
                                "type": "tool_call",
                                "tool": c.get("name"),
                                "args": c.get("args"),
                            }
                        )
                        result.n_tool_calls += 1
                elif msg.content:
                    steps.append({"type": "thought", "content": str(msg.content)})
            elif isinstance(msg, ToolMessage):
                # 轨迹要喂给轨迹审计，字段按它读的形状给：tool / args / output。
                steps.append(
                    {
                        "type": "observation",
                        "tool": getattr(msg, "name", ""),
                        "args": {},
                        "output": str(msg.content or ""),
                        "content": str(msg.content or ""),
                    }
                )
        result.steps = steps

        final_text = ""
        for msg in reversed(messages):
            if (
                isinstance(msg, AIMessage)
                and msg.content
                and not (getattr(msg, "tool_calls", None))
            ):
                final_text = str(msg.content)
                break
        result.answer = final_text.strip()
        result.final_json = _extract_final_json(final_text)
        result.entities = list(result.final_json.get("entities") or [])
        result.assertions = [a.to_dict() for a in parse_assertions(result.final_json)]
        return result

    async def _answer_manual(self, query: str, result: WebAgentResult) -> WebAgentResult:
        llm = self._build_llm()
        tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in self.tools)
        scratchpad = ""
        steps: List[Dict[str, Any]] = []
        final_text = ""

        for _ in range(self.max_iterations):
            prompt = f"""{SYSTEM_PROMPT}

Available tools:
{tool_desc}

Reply with exactly one of these two formats:

Format A (call a tool):
Thought: your reasoning
Action: tool name
Action Input: {{"arg": "value"}}

Format B (ready to answer):
Thought: your reasoning
Final Answer: your full answer in Chinese, ending with the JSON conclusion

Question: {query}

{scratchpad}
"""
            msg = await llm.ainvoke([HumanMessage(content=prompt)])
            text = str(msg.content or "")
            steps.append({"type": "thought", "content": text})

            if "Final Answer:" in text:
                final_text = text.split("Final Answer:", 1)[1].strip()
                break

            action = re.search(r"Action\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", text)
            action_input = re.search(r"Action Input\s*:\s*(\{.*?\})", text, re.S)
            if not action:
                final_text = text.strip()
                break

            tool_name = action.group(1).strip()
            tool = self._tool_map.get(tool_name)
            args: Dict[str, Any] = {}
            if action_input:
                try:
                    args = json.loads(action_input.group(1))
                except Exception:
                    args = {}
            if tool is None:
                observation = f"Error: no such tool {tool_name}"
            else:
                try:
                    if hasattr(tool, "invoke"):
                        observation = tool.invoke(args)
                    else:
                        observation = tool(**args)
                except Exception as exc:
                    observation = f"Tool call failed: {exc}"

            result.n_tool_calls += 1
            steps.append({"type": "tool_call", "tool": tool_name, "args": args})
            steps.append(
                {
                    "type": "observation",
                    "tool": tool_name,
                    "args": args,
                    "output": str(observation),
                    "content": str(observation),
                }
            )
            scratchpad += f"\nObservation: {observation}\n"

        result.steps = steps
        result.answer = final_text.strip() or "未能得出结论（达到最大迭代次数）。"
        result.final_json = _extract_final_json(result.answer)
        result.entities = list(result.final_json.get("entities") or [])
        result.assertions = [a.to_dict() for a in parse_assertions(result.final_json)]
        return result


__all__ = ["WebSearchAgent", "WebAgentResult", "SYSTEM_PROMPT"]
