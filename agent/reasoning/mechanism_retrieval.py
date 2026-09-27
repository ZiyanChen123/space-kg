"""mechanism_retrieval.py — 假说生成前的「分子机制证据检索」。

为什么需要它（问题与结论都来自实测）：

自有知识图谱是从论文里抽出来的，**宏观锚点很足，分子层却常常是空的**。
实测「不同物种 DNA 甲基化在太空飞行各阶段」这个问题时：

    PROTEIN 1075 + GENE 522 ≈ 1597 个分子实体（``Runx2``、``p53``、``NF-κB``…）
    但甲基化机器一个都没有：DNMT 0 个、DNA methyltransferase 0 个、5mC 0 个、CpG 0 个

于是 9B 模型想说的分子在图谱里查无此物，又不敢直接写全名（写了会被框架标记"未核对"），
就缩成 ``DN``/``OB`` 两个字母，还凭空冒出 ``fluoride treatment`` 这种无关内容。
**收紧三轮提示词都治不了** —— 因为问题不在提示词，在于模型没有信息来源。

这个模块给的正是信息来源：**把核验者用的那套外部工具公开给生成器**，让它在写假说之前
先检索。这样分子层不再依赖模型记忆，而是查出来的；``evidence_state`` 也能诚实地标成
``literature``（有检索到的证据）而不是一律 ``inferred``。

公平性说明：生成器与外部核验者**用的是同一套工具**（同一个 ``ExternalEvidenceTools``）。
所以"外部断言支持率"衡量的是断言本身站不站得住，而不是生成器有没有资格查资料 ——
这与"联网检索基线"处于同一基准，不再是"闭卷生成 vs 开卷核验"的不公平对比。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import AIMessage, HumanMessage

from ..validation.protocol import DEFAULT_ENABLE_WEB_SEARCH
from ..validation.tool_protocol import build_tool_hint

logger = logging.getLogger(__name__)

#: 检索提示词。只要求"查回证据"，不要求它写假说——合成假说是下一步的事。
#:
#: 两条要求是实测逼出来的：
#: 1. "至少 4 次工具调用 + 必须用 web_search / literature_search"：早期只写"优先
#:    literature_search"，9B 就一次 web_search 都不调，文献空返回时直接放弃；
#: 2. "先在我们的图谱里走、走不通再去外面补"：内外两套工具都在手上时，
#:    图谱内可查的关系（真实存在、可核对）比外部检索更可靠，应该先走完。
RETRIEVAL_PROMPT = """Collect mechanism evidence for a scientific question. The evidence is used
to write a hypothesis in the next step; do not write the hypothesis here.

Question: {query}

Entities involved: {observations}

Anchors in our knowledge graph (these relations exist and are valid starting points):
{anchors}

Two groups of tools, both required:
- Our knowledge hypergraph: find_relation, find_hyperedge, get_entity, get_neighborhood,
  get_source_chunk, search_corpus, context_window.
- Outside world: literature_search, web_search, resolve_entity, check_relation,
  check_hyperedge, external_graph_query and the per-database graph tools.

How to search:
1. Walk our graph first. Start from the anchors above and follow paths with
   get_neighborhood and find_relation to see how far the chain reaches (organism to
   system to tissue to cell to molecule). Note where it breaks.
2. Fill the gaps externally. Use literature_search and web_search for molecular
   mechanisms (genes, proteins, modifying enzymes, modification sites, pathways), and
   resolve_entity / check_relation to confirm entities and relations.
3. Keep evidence with every claim: which species or system, what time scale, and whether
   the support is direct experimental evidence or indirect.

Requirements:
- Call at least 4 tools: at least one graph query (find_relation, find_hyperedge,
  get_neighborhood or get_entity) and at least one external search (web_search or
  literature_search).
- When a tool returns nothing or an error, change the keywords or switch tools and try
  again. Do not stop there. Two to four keywords per query works best.
- Report only what the tools returned. Do not answer from memory and do not invent
  references or identifiers.
- Write molecules with their full canonical names, never invented abbreviations.
- Mark the source of each item: found in our graph, or found externally.
- Finish with a bullet list, one item per line:
  `start --[relation]--> end | source | confidence`
  Then two separate sections: "Gaps in our graph" and "Not found externally either".
"""


class MechanismEvidenceRetriever:
    """生成假说前的检索：同时拿**内部核验员**与**外部核验员**的全套工具。

    工具合起来 16 个——内部 7 个（查关系/超边/实体/邻域、调原文、搜原文、看上下文）
    + 外部 9 个（译名、查关系/超边、文献、外部图谱、三个图谱专用口、联网）。
    这样它一轮里既能在我们图谱里走，又能在断掉的地方去外面补。

    永不抛异常：检索失败就当没有检索结果（生成流程照常走，只是分子层退回纯推断）。
    """

    def __init__(
        self,
        llm_factory: Any,
        sources: Optional[Sequence[Any]] = None,
        entity_types: Optional[Dict[str, str]] = None,
        enable_web_search: bool = DEFAULT_ENABLE_WEB_SEARCH,
        max_tool_calls: int = 8,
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
        self.max_tool_calls = max(1, int(max_tool_calls))
        self.model = model
        self.temperature = temperature
        self.kg = kg
        self.chunk_store = chunk_store
        self.observation_entities = list(observation_entities or [])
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

            from ..validation.external_tools import ExternalEvidenceTools

            self._tools_owner = ExternalEvidenceTools(
                sources=self.sources, entity_types=self.entity_types,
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
                model=self.model, temperature=self.temperature, max_retries=1)
            self._graph = create_react_agent(llm, tools)
            self._tools = tools
        except Exception as exc:  # noqa: BLE001 - 检索是增强项，缺了就退回纯推断
            logger.warning("[MechanismRetrieval] ReAct 图构建失败，跳过检索: %s", exc)
            self._graph_failed = True
            self._graph = None
        return self._graph

    async def _direct_web_probe(
        self, query: str, observations: Sequence[str]
    ) -> str:
        """框架自己打的一枪联网检索（不经过模型的工具选择）。

        为什么不让 ReAct 循环独家负责：实测 9B 会把工具清单里的"优先使用"
        当成硬约束，一路 literature_search / resolve_entity，
        **一次 web_search 都不调**，而文献侧恰好空返回时就交回一堆噪声
        （`combination therapy`、`Bacillus` 蛋白），假说里的分子名退化成 `DN`。
        这里用同一套工具里的 `web_search` 直接查一次，成本一次调用，
        换来"证据里一定有分子实体"。公平性不受影响 —— 用的还是核验者那套工具。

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
                blocks.append(f"[{label}] query: {q}\n{text[:2200]}")
        return "\n\n".join(blocks)

    @staticmethod
    def _probe_queries(
        query: str, observations: Sequence[str]
    ) -> List[tuple]:
        """直连检索用的检索式（最多两条）。

        为什么要**两条**（实测逼出来的）：第一次只用"原始问题 + 观察实体"，
        科学问题是"哪个阶段变化最大"，Tavily 就老老实实回答阶段（"长期飞行 >90 天"），
        整段证据里 **DNMT / TET / 5-methylcytosine 一个都没有**，生成器于是写不出
        分子层，链条退化成 `氧化应激 → 基因表达 → DNA 甲基化` 这种空话。
        所以第二条检索式专门指向**分子机制**（酶/修饰/通路），把"回答层面"和
        "机制层面"分开问。
        """
        obs = [str(o) for o in (observations or [])[:3] if str(o).strip()]
        q_ctx = " ".join([query] + obs).strip()[:300]
        q_mech = " ".join(
            obs + ["molecular mechanism", "enzyme", "protein", "modification", "pathway"]
        ).strip()[:300]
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
        """跑一次有界的检索，返回可直接塞进生成提示词的证据文本。

        Returns:
            ``{"ok": bool, "evidence_text": str, "tools_used": [...],
               "n_tool_calls": int, "error": str|None}``
        """
        graph = self._ensure_graph()
        if graph is None:
            return {"ok": False, "evidence_text": "", "tools_used": [],
                    "n_tool_calls": 0, "error": "检索工具不可用"}

        prompt = RETRIEVAL_PROMPT.format(
            query=query,
            observations=", ".join(observations or []) or "(no explicit entity identified)",
            anchors=anchors or "(the graph holds no anchor directly related to this question)",
        )
        # 工具清单自动附在提示里（工具表变则提示变）。先列内部图谱工具、
        # 再列外部工具：实测模型会照抄"优先使用"的顺序，而图谱内的关系可核对、
        # 比外部检索更可靠，应该先走完。
        hint = build_tool_hint(
            self._tools,
            preferred=("get_neighborhood", "find_relation", "web_search",
                       "literature_search"))
        if hint:
            prompt = f"{prompt}\n{hint}"

        try:
            from langgraph.errors import GraphRecursionError

            # 先做一次**确定性**的联网检索再交给 ReAct 循环：把工具选择完全交给 9B 时，
            # 它可能一次 web_search 都不调（实测），而分子细节多来自联网检索。
            # 这一枪由框架打，保证证据里一定有分子实体；用的是同一套外部工具。
            probe_text = await self._direct_web_probe(query, observations)

            state: Optional[Dict[str, Any]] = None
            try:
                async for chunk in graph.astream(
                    {"messages": [HumanMessage(content=prompt)]},
                    config={"recursion_limit": max(6, self.max_tool_calls * 3)},
                    stream_mode="values",
                ):
                    state = chunk
            except GraphRecursionError:
                logger.warning("[MechanismRetrieval] 触达工具调用上限，用已检索到的证据")
            if state is None:
                return {"ok": False, "evidence_text": "", "tools_used": [],
                        "n_tool_calls": 0, "error": "检索未返回任何状态"}

            messages = state.get("messages", [])
            tools_used: List[str] = []
            n_calls = 0
            for msg in messages:
                if isinstance(msg, AIMessage):
                    for c in (getattr(msg, "tool_calls", None) or []):
                        n_calls += 1
                        nm = c.get("name")
                        if nm and nm not in tools_used:
                            tools_used.append(nm)
            final_text = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content \
                        and not getattr(msg, "tool_calls", None):
                    final_text = str(msg.content)
                    break

            # 工具原始观测也要带上：模型最后那段总结可能漏掉关键细节，
            # 而合成假说时**具体数值/物种/时间尺度**恰恰最有用。
            obs_blocks: List[str] = []
            for msg in messages:
                if msg.__class__.__name__ == "ToolMessage":
                    nm = getattr(msg, "name", "") or "tool"
                    obs_blocks.append(f"[{nm}] {str(msg.content)[:1200]}")
            obs_text = "\n".join(obs_blocks[-12:])

            if probe_text:
                tools_used = ["web_search"] + [t for t in tools_used if t != "web_search"]
                n_calls += 1

            evidence_text = "\n\n".join(
                b for b in (
                    "[direct web retrieval by the framework, independent of tool selection]\n"
                    + probe_text if probe_text else "",
                    "[mechanism evidence, model summary]\n" + final_text if final_text else "",
                    "[raw tool output, excerpt]\n" + obs_text if obs_text else "",
                ) if b
            ).strip()

            ok = bool(evidence_text)
            logger.info(
                "[MechanismRetrieval] 检索完成：工具调用 %d 次（%s），证据 %d 字符",
                n_calls, ",".join(tools_used) or "无", len(evidence_text))
            return {"ok": ok, "evidence_text": evidence_text,
                    "tools_used": tools_used, "n_tool_calls": n_calls, "error": None}
        except Exception as exc:  # noqa: BLE001
            logger.warning("[MechanismRetrieval] 检索失败，退回纯推断: %s", exc)
            return {"ok": False, "evidence_text": "", "tools_used": [],
                    "n_tool_calls": 0, "error": f"{type(exc).__name__}: {exc}"}


__all__ = ["MechanismEvidenceRetriever", "RETRIEVAL_PROMPT"]
