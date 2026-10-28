"""mechanism_retrieval.py — 假说生成前的「分子机制证据检索」。

自有知识图谱从论文抽取，宏观锚点足、分子层常为空，生成器因此没有分子信息来源。本模块
**把核验者用的那套外部工具公开给生成器**，让它在写假说前先检索：分子层变成查出来的。

公平性：生成器与外部核验者**用同一套工具**，所以"外部断言支持率"衡量的是断言本身站不站
得住，而不是生成器有没有资格查资料。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import AIMessage, HumanMessage

from ..validation.protocol import DEFAULT_ENABLE_WEB_SEARCH
from ..validation.tool_protocol import build_tool_hint

logger = logging.getLogger(__name__)

#: 预算用到这个比例时提示模型"开始收敛"，把剩余调用花在关键缺口上。
CONVERGE_AT = 2 / 3

CONVERGE_PROMPT = (
    "You have used most of the retrieval budget. Start converging: use the remaining calls "
    "only on the specific gaps that still block the answer, then write the synthesis. "
    "Do not open new lines of inquiry."
)

#: 检索提示词：只要求"查回证据"，不要求写假说（合成是下一步）。
#: 两条要求是实测逼出来的：必须点名 web_search / literature_search，否则模型一次都不调；
#: 要求"先在图谱里走、走不通再往外补"，因为图内关系可核对、比外部检索更可靠。
RETRIEVAL_PROMPT = """Collect mechanism evidence for a scientific question. The evidence is used
to write a hypothesis in the next step; do not write the hypothesis here.

Question: {query}

Entities involved: {observations}

Anchors in our knowledge graph (these relations exist and are valid starting points):
{anchors}

Relation names that actually occur in our knowledge graph (it has no enforced schema;
these are the observed ones, most frequent first -- prefer them over inventing new ones):
{relation_types}

{tool_scope}

How to search:
1. Walk our graph first. Start from the anchors above and follow paths with
   get_neighborhood and find_relation to see how far the chain reaches (organism to
   system to tissue to cell to molecule). Note where it breaks.
   Entity names and relation names in this graph are free text with no fixed vocabulary.
   Whenever a literal lookup returns nothing, do NOT conclude the knowledge is missing:
   call semantic_search with a paraphrase of what you are looking for, then follow the
   entity names it returns with get_neighborhood.
2. Fill the gaps with whatever else is available: literature and web search for molecular
   mechanisms (genes, proteins, modifying enzymes, modification sites, pathways),
   resolve_entity / check_relation to confirm entities and relations.
3. Keep evidence with every claim: which species or system, what time scale, and whether
   the support is direct experimental evidence or indirect.

Requirements:
- Call at least {min_tools} tools.{external_requirement}
- You have a budget of {max_tools} tool calls in total. When several lookups do
  not depend on each other (different entities, different sources), ask for them
  **in the same turn** - the framework runs them in parallel, so one turn can
  return several results. Do not spend the budget on one entity at a time.
- When a tool returns nothing or an error, change the keywords or switch tools and try
  again. Do not stop there. Two to four keywords per query works best.
- Report only what the tools returned. Do not answer from memory and do not invent
  references or identifiers.
- Write molecules with their full canonical names, never invented abbreviations.
- Mark the source of each item: the graph record it came from, or the external source.
- Finish with a synthesis over **everything the tools returned**, not a one-line
  paraphrase of the last result. Work through the material item by item and write one line
  per finding:
  `start --[relation]--> end | which tool returned it | confidence | the concrete detail`
  where the concrete detail is the number, molecule, enzyme, site, species, time scale or
  cell type that the returned material actually states, and `which tool returned it` is the
  tool name the material shows (`web_search`, `literature_search`, `get_neighborhood`, ...);
  keep any identifier the material carries (PMID, URL, entity id) next to the finding.
  Every returned item that bears on the question must appear; an item you judge irrelevant
  may be left out, but say so.
  Then list separately what you could not establish from the available material.
"""

SYNTHESIS_PROMPT = """You have finished searching. Below is everything the tools returned for
the question. Write the synthesis that the next step relies on.

Question: {query}

Material returned by the tools:
{material}

Write one line per finding, covering **every item in the material that bears on the
question** - not a one-line summary of the last search:
`start --[relation]--> end | which tool returned it | confidence | the concrete detail`

- `which tool returned it` is the tool name from the material (`web_search`,
  `literature_search`, `get_neighborhood`, ...). Also keep any identifier the material itself
  carries (a PMID, a URL, an entity id) next to the finding - that is how someone re-finds it.
- `the concrete detail` is the number, molecule, enzyme, modification site, species, time
  scale or cell type the material actually states. If the material states no detail, leave
  the field out rather than filling it in with adjectives.
- Keep the wording of the material. Do not merge two *different* items into one line, and
  do not smooth conflicting items into agreement - list both.
- Do merge items that state the same thing: one line, naming every source that states it.
  Repeating the same sentence for each source is noise; dropping the extra sources hides that
  several of them agree.
- After the list write `Not established:` and list what the material does not answer.

Do not call any tool and do not answer from your own knowledge.
"""


#: 两种工具范围的说法，随 `enable_external` 切换。
TOOL_SCOPE_EXTERNAL = """Two groups of tools, both required:
- Our knowledge hypergraph: semantic_search, get_entity, get_neighborhood, find_relation,
  find_path, find_hyperedge, get_source_chunk, search_corpus, context_window.
- Outside world: literature_search, web_search (snippets only), web_fetch (open one URL),
  resolve_entity, check_relation, check_hyperedge, external_graph_query and the per-database
  graph tools."""

TOOL_SCOPE_INTERNAL_ONLY = """Only our knowledge hypergraph is available in this run:
semantic_search, get_entity, get_neighborhood, find_relation, find_path,
find_hyperedge, get_source_chunk, search_corpus, context_window. External tools (literature, web search, external
databases) are deliberately switched off, so report only what the graph and its source
text can establish."""

EXTERNAL_REQUIREMENT = """
  At least one must be a graph query (find_relation, find_hyperedge, get_neighborhood
  or get_entity), and at least one an external search (web_search or literature_search)."""

INTERNAL_REQUIREMENT = """
  All of them are graph or source-text queries; no external tool is available."""


class MechanismEvidenceRetriever:
    """生成假说前的检索：同时拿**内部核验员**与**外部核验员**的全套工具。

    这样它一轮里既能在我们图谱里走，又能在断掉的地方去外面补。
    永不抛异常：检索失败就当没有检索结果（生成流程照常走，分子层退回纯推断）。
    """

    def __init__(
        self,
        llm_factory: Any,
        sources: Optional[Sequence[Any]] = None,
        entity_types: Optional[Dict[str, str]] = None,
        enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH,
        enable_external: bool = True,
        #: 检索预算**上限**：20 = Qwen-Agent 的 MAX_LLM_CALL_PER_RUN，与联网基线同数
        #: （两支方法预算相同才谈得上对比）。
        max_tool_calls: int = 20,
        #: 下限：提示词里"至少查几次"的要求，防模型一次都不查。
        min_tool_calls: int = 3,
        model: Optional[str] = None,
        temperature: float = 0.2,
        kg: Any = None,
        chunk_store: Any = None,
        observation_entities: Optional[Sequence[str]] = None,
    ) -> None:
        self.llm_factory = llm_factory
        self.sources = sources
        self.entity_types = entity_types
        self.enable_web_search = bool(enable_web_search)
        # 关掉后只给内部图谱工具：用于对照"外部知识对推理的影响"
        self.enable_external = bool(enable_external)
        self.max_tool_calls = max(1, int(max_tool_calls))
        self.min_tool_calls = max(1, int(min_tool_calls))
        self.model = model
        self.temperature = temperature
        self.kg = kg
        self.chunk_store = chunk_store
        self.observation_entities = list(observation_entities or [])
        self._relation_types_cache: Optional[str] = None
        self._tools_owner: Any = None
        self._internal_owner: Any = None
        self._tools: List[Any] = []
        self._graph: Any = None
        self._graph_failed = False

    # ------------------------------------------------------------------
    def _ensure_graph(self) -> Any:
        """惰性构建 ReAct 图：内部工具 + 外部工具合成一张表。"""
        if self._graph is not None or self._graph_failed:
            return self._graph
        try:
            from langgraph.prebuilt import create_react_agent

            tools: List[Any] = []
            if self.enable_external:
                from ..validation.external_tools import ExternalEvidenceTools

                self._tools_owner = ExternalEvidenceTools(
                    sources=self.sources,
                    entity_types=self.entity_types,
                )
                tools = self._tools_owner.build(enable_web_search=self.enable_web_search)

            if self.kg is not None:
                from .internal_tools import InternalEvidenceTools

                self._internal_owner = InternalEvidenceTools(
                    kg=self.kg,
                    chunk_store=self.chunk_store,
                    observation_entities=self.observation_entities,
                )
                tools = tools + self._internal_owner.build()

            llm = self.llm_factory.create(
                model=self.model, temperature=self.temperature, max_retries=1
            )
            self._graph = create_react_agent(llm, tools)
            self._tools = tools
        except Exception as exc:  # noqa: BLE001 - 检索是增强项，缺了就退回纯推断
            logger.warning("[MechanismRetrieval] ReAct 图构建失败，跳过检索: %s", exc)
            self._graph_failed = True
            self._graph = None
        return self._graph

    def _relation_types(self, limit: int = 60) -> str:
        """本图谱里实际出现过、且出现次数最多的关系名，供提示词约束用词。

        图谱没有强制 schema（关系名是抽取时自由写的），只能从数据里枚举；不给这份
        清单时模型会自造关系名去查，查不到又误判成"图谱里没有"。
        """
        if self._relation_types_cache is not None:
            return self._relation_types_cache
        text = "(unavailable)"
        try:
            names = [
                str(t).strip() for t in (self.kg.get_all_relation_types() or []) if str(t).strip()
            ]
            counts: Dict[str, int] = {}
            rels = getattr(self.kg, "_relations", None)
            if isinstance(rels, list):
                for r in rels:
                    rt = str((r or {}).get("relation") or "").strip()
                    if rt:
                        counts[rt] = counts.get(rt, 0) + 1
            if names and counts:
                names.sort(key=lambda t: -counts.get(t, 0))
            if names:
                text = ", ".join(names[:limit])
        except Exception as exc:  # noqa: BLE001
            logger.debug("[MechanismRetrieval] 关系词表枚举失败: %s", exc)
        self._relation_types_cache = text
        return text

    async def _synthesize(self, query: str, obs_text: str, probe_text: str) -> str:
        """工具阶段结束后单独做一次综合：**是流水线的一步，不是兜底**。

        放在循环外，因为收尾不该跟工具调用抢步数预算（循环被 ``recursion_limit``
        掐断时就只剩 "Sorry, need more steps…"）。这里不绑工具，看到的是全部工具返回。
        失败返回空串，绝不抛异常打断推理。
        """
        material = "\n\n".join(b for b in (probe_text, obs_text) if b).strip()
        if not material:
            return ""
        prompt = SYNTHESIS_PROMPT.format(query=query, material=material)
        try:
            llm = self.llm_factory.create(model=self.model, temperature=self.temperature)
            resp = await llm.ainvoke(prompt)
            text = str(getattr(resp, "content", resp) or "").strip()
        except Exception as exc:  # noqa: BLE001 - 综合失败不该毁掉整次检索
            logger.warning("[MechanismRetrieval] 综合阶段失败: %s", exc)
            return ""
        if text:
            logger.info(
                "[MechanismRetrieval] 综合完成：%d 字符（材料 %d 字符）", len(text), len(material)
            )
        return text

    async def _direct_web_probe(self, query: str, observations: Sequence[str]) -> str:
        """框架自己打的一枪联网检索（不经过模型的工具选择）。

        实测把工具选择完全交给模型时，它可能一次 web_search 都不调，而分子细节多来自
        联网检索。这里用同一套工具里的 ``web_search`` 直接查一次，成本一次调用，换来
        "证据里一定有分子实体"；用的还是核验者那套工具，公平性不受影响。

        永不抛异常：失败返回空串。
        """
        tool = next((t for t in self._tools if getattr(t, "name", "") == "web_search"), None)
        if tool is None:
            return ""
        blocks: List[str] = []
        for label, q in self._probe_queries(query, observations):
            try:
                out = await tool.ainvoke({"query": q})
            except Exception as exc:  # noqa: BLE001 - 增强项，失败就当没查
                logger.warning("[MechanismRetrieval] 直连联网检索失败(%s): %s", label, exc)
                continue
            text = str(out or "").strip()
            if text:
                blocks.append(f"[{label}] query: {q}\n{text}")
        return "\n\n".join(blocks)

    @staticmethod
    def _probe_queries(query: str, observations: Sequence[str]) -> List[tuple]:
        """直连检索用的检索式（最多两条）。

        第二条专门指向**分子机制**（酶/修饰/通路）：只问原始问题+观察实体时，搜索引擎会
        老实回答"哪个阶段变化最大"，证据里可能一个 DNMT/TET/5-methylcytosine 都没有，
        生成器就写不出分子层。所以把"回答层面"和"机制层面"分开问。
        """
        obs = [str(o) for o in (observations or [])[:3] if str(o).strip()]
        q_ctx = " ".join([query] + obs).strip()
        q_mech = " ".join(
            obs + ["molecular mechanism", "enzyme", "protein", "modification", "pathway"]
        ).strip()
        out: List[tuple] = []
        if q_ctx:
            out.append(("question level", q_ctx))
        if q_mech and q_mech != q_ctx:
            out.append(("molecular mechanism level", q_mech))
        return out

    async def retrieve(
        self,
        query: str,
        observations: Sequence[str],
        anchors: str = "",
    ) -> Dict[str, Any]:
        """跑一次有界的检索，返回可直接塞进生成提示词的证据文本（失败时 ``ok=False``）。"""
        graph = self._ensure_graph()
        if graph is None:
            return {
                "ok": False,
                "evidence_text": "",
                "tools_used": [],
                "n_tool_calls": 0,
                "error": "检索工具不可用",
            }

        prompt = RETRIEVAL_PROMPT.format(
            query=query,
            observations=", ".join(observations or []) or "(no explicit entity identified)",
            anchors=anchors or "(the graph holds no anchor directly related to this question)",
            relation_types=self._relation_types(),
            min_tools=self.min_tool_calls,
            max_tools=self.max_tool_calls,
            tool_scope=(TOOL_SCOPE_EXTERNAL if self.enable_external else TOOL_SCOPE_INTERNAL_ONLY),
            external_requirement=(
                EXTERNAL_REQUIREMENT if self.enable_external else INTERNAL_REQUIREMENT
            ),
        )
        # 工具清单自动附在提示里；先列内部图谱工具、再列外部：模型会照抄这个顺序，
        # 而图谱内的关系可核对、比外部检索更可靠，应该先走完。
        hint = build_tool_hint(
            self._tools,
            preferred=(
                "semantic_search",
                "get_neighborhood",
                "find_relation",
                "find_path",
                "web_search",
                "literature_search",
            ),
        )
        if hint:
            prompt = f"{prompt}\n{hint}"

        try:
            from langgraph.errors import GraphRecursionError

            # 先做一次**确定性**的联网检索再交给 ReAct 循环：把工具选择完全交给模型时
            # 它可能一次 web_search 都不调，而分子细节多来自联网检索。
            probe_text = (
                await self._direct_web_probe(query, observations) if self.enable_external else ""
            )

            # 检索预算由我们数工具调用，不交给 recursion_limit：它数的是超级步（一次
            # 工具调用占两步），是实现细节、也不该当"允许查几次"的口径。用到 2/3 时追加
            # 一句"开始收敛"，用完则停止检索、交给循环外的综合。
            def _count_calls(st) -> int:
                n = 0
                for m in (st or {}).get("messages", []):
                    n += len(getattr(m, "tool_calls", None) or [])
                return n

            def _turn_complete(st) -> bool:
                """当前是否停在一个**完整回合**的边界上。

                必须只在回合边界停：否则消息序列里留下"有 tool_call 没有 ToolMessage"，
                再拿它续跑会被 LangGraph 判非法（ValueError），整次检索材料全部丢失。
                """
                msgs = (st or {}).get("messages", [])
                if not msgs:
                    return False
                return not getattr(msgs[-1], "tool_calls", None)

            state: Optional[Dict[str, Any]] = None
            nudged = False
            budget_exhausted = False
            cfg = {"recursion_limit": max(64, self.max_tool_calls * 12)}
            try:
                async for chunk in graph.astream(
                    {"messages": [HumanMessage(content=prompt)]},
                    config=cfg,
                    stream_mode="values",
                ):
                    state = chunk
                    used = _count_calls(state)
                    if not _turn_complete(state):
                        continue
                    if used >= self.max_tool_calls:
                        budget_exhausted = True
                        logger.info(
                            "[MechanismRetrieval] 检索预算用满（%d 次工具调用），停止检索", used
                        )
                        break
                    if not nudged and used >= self.max_tool_calls * CONVERGE_AT:
                        nudged = True
                        logger.info(
                            "[MechanismRetrieval] 已用 %d/%d 次，提示开始收敛",
                            used,
                            self.max_tool_calls,
                        )
                        break
                if nudged and not budget_exhausted and state is not None:
                    before_resume = state
                    resume = list(state.get("messages", [])) + [
                        HumanMessage(content=CONVERGE_PROMPT)
                    ]
                    try:
                        async for chunk in graph.astream(
                            {"messages": resume},
                            config=cfg,
                            stream_mode="values",
                        ):
                            state = chunk
                            if _turn_complete(state) and _count_calls(state) >= self.max_tool_calls:
                                budget_exhausted = True
                                logger.info(
                                    "[MechanismRetrieval] 检索预算用满（%d 次工具调用）",
                                    _count_calls(state),
                                )
                                break
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("[MechanismRetrieval] 收敛后续跑失败，用之前的材料: %s", exc)
                        state = before_resume
            except GraphRecursionError:
                logger.warning("[MechanismRetrieval] 触达图步数上限，用已检索到的证据")
            if state is None:
                return {
                    "ok": False,
                    "evidence_text": "",
                    "tools_used": [],
                    "n_tool_calls": 0,
                    "error": "检索未返回任何状态",
                }

            messages = state.get("messages", [])
            tools_used: List[str] = []
            n_calls = 0
            # 结构化轨迹：审计智能体按它判断断言依据来自哪一侧，故必须保留
            # "哪个工具、什么参数、返回了什么"。
            steps: List[Dict[str, Any]] = []
            outputs_by_id: Dict[str, str] = {}
            for msg in messages:
                if msg.__class__.__name__ == "ToolMessage":
                    tid = getattr(msg, "tool_call_id", "") or ""
                    if tid:
                        outputs_by_id[tid] = str(msg.content or "")
            for msg in messages:
                if not isinstance(msg, AIMessage):
                    continue
                for c in getattr(msg, "tool_calls", None) or []:
                    n_calls += 1
                    nm = c.get("name")
                    if nm and nm not in tools_used:
                        tools_used.append(nm)
                    steps.append(
                        {
                            "tool": nm or "?",
                            "args": c.get("args") or {},
                            "output": outputs_by_id.get(c.get("id") or "", ""),
                        }
                    )
            # 收尾不计入循环预算（不绑工具、不进循环，不会被 recursion_limit 掐断）；
            # 循环里模型自己写的那段只是备选。
            loop_text = ""
            for msg in reversed(messages):
                if (
                    isinstance(msg, AIMessage)
                    and msg.content
                    and not getattr(msg, "tool_calls", None)
                ):
                    loop_text = str(msg.content)
                    break

            # 工具原始观测也要带上：模型那段总结可能漏掉合成假说最需要的数值/物种/时间尺度。
            obs_blocks: List[str] = []
            for msg in messages:
                if msg.__class__.__name__ == "ToolMessage":
                    nm = getattr(msg, "name", "") or "tool"
                    obs_blocks.append(f"[{nm}] {msg.content}")
            obs_text = "\n".join(obs_blocks)

            final_text = await self._synthesize(query, obs_text, probe_text) or loop_text

            if probe_text:
                tools_used = ["web_search"] + [t for t in tools_used if t != "web_search"]
                n_calls += 1
                steps.insert(
                    0,
                    {
                        "tool": "web_search",
                        "args": {"query": "(framework-initiated direct retrieval)"},
                        "output": probe_text,
                    },
                )

            evidence_text = "\n\n".join(
                b
                for b in (
                    "[direct web retrieval by the framework, independent of tool selection]\n"
                    + probe_text
                    if probe_text
                    else "",
                    "[mechanism evidence, model summary]\n" + final_text if final_text else "",
                    "[raw tool output, excerpt]\n" + obs_text if obs_text else "",
                )
                if b
            ).strip()

            ok = bool(evidence_text)
            logger.info(
                "[MechanismRetrieval] 检索完成：工具调用 %d 次（%s），证据 %d 字符",
                n_calls,
                ",".join(tools_used) or "无",
                len(evidence_text),
            )
            return {
                "ok": ok,
                "evidence_text": evidence_text,
                "steps": steps,
                "tools_used": tools_used,
                "n_tool_calls": n_calls,
                "error": None,
                "budget": self.max_tool_calls,
                "budget_exhausted": budget_exhausted,
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("[MechanismRetrieval] 检索失败，退回纯推断: %s", exc)
            return {
                "ok": False,
                "evidence_text": "",
                "steps": [],
                "tools_used": [],
                "n_tool_calls": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }


__all__ = ["MechanismEvidenceRetriever", "RETRIEVAL_PROMPT"]
