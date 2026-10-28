"""空/残缺的假说必须被丢掉 —— 它会把断言支持率算错。

真实事故：单问题推理的结果里出现

    () --[CAUSATION]--> ()   推测   置信度 0.90

head/tail 都是空字符串。**修正提示词写成了字面量省略号**：

    "binary_relations": [...],      ← 模型根本不知道要哪些字段

而提示词又写着"输出JSON格式（同上一轮）"—— 上一轮的提示词并不在这轮对话里。
于是模型只吐了 relation 和 confidence，解析器 `b.get("head", "")` 填成空串。

危害不止是难看：`executor.py` 对每条二元关系无条件 `n_assertions += 1`，
这条空假说成了一根"必然不支持"的断言，把 **2/2=100% 压成 2/3=66.7%** ——
那是论文要用的指标。而 `assertions_from_hypothesis`（内部核验走的路径）本来
就有 `is_valid` 校验，两条路口径不一致才是根子。

这里锁三件事：
  1. 解析阶段丢掉 head/tail 为空的二元关系、成员不足 3 个或没描述的超边；
  2. 执行器计数与 `Assertion.is_valid` 同口径（漏网的也不许进指标）；
  3. 修正提示词必须给出完整字段表，不能再出现 `[...]` 这种字面量省略号。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402


class _FakeKG:
    """只实现解析器用到的方法。"""

    def resolve_name(self, name):
        return (name or "").strip()

    def resolve_names(self, names):
        seen, out = set(), []
        for n in names or []:
            s = str(n or "").strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out


def main() -> int:
    c = Checker("假说解析的合法性校验")

    import json

    from agent.reasoning.generator_agent import HypothesisGenerator

    gen = HypothesisGenerator.__new__(HypothesisGenerator)  # 不跑 __init__（不需要 LLM）
    gen.kg = _FakeKG()

    # ---- 事故原样复现：模型只给了 relation/confidence ----
    bad = {
        "binary_relations": [
            {"head": "", "relation": "CAUSATION", "tail": "", "confidence": 0.9},
            {"relation": "CAUSATION", "confidence": 0.9},  # 字段整个缺失
            {"head": "   ", "relation": "X", "tail": "microgravity"},  # 只有空白
            {
                "head": "microgravity",
                "relation": "CAUSATION",
                "tail": "bone loss",
                "confidence": 0.8,
            },  # 唯一合法的
        ],
        "hyperedges": [
            {"entities": ["a", "b"], "description": "只有两个成员"},  # 不足 3 个
            {"entities": ["a", "b", "c"], "description": ""},  # 没描述
            {"entities": ["a", "b", "c"], "description": "合法的超边"},  # 合法
        ],
    }
    hyp = gen._parse_response(json.dumps(bad), "q", ["microgravity"])

    c.check(
        "head/tail 为空的二元关系被丢弃（事故原样）",
        all(b.head and b.tail for b in hyp.binary_relations),
        [b.to_triple() for b in hyp.binary_relations],
    )
    c.check(
        "只剩那条合法的二元关系",
        len(hyp.binary_relations) == 1
        and hyp.binary_relations[0].head == "microgravity"
        and hyp.binary_relations[0].tail == "bone loss",
        [b.to_triple() for b in hyp.binary_relations],
    )
    c.check(
        "成员不足 3 个 / 没描述的超边被丢弃",
        len(hyp.hyperedges) == 1 and hyp.hyperedges[0].description == "合法的超边",
        [h.to_string() for h in hyp.hyperedges],
    )
    c.check(
        "丢弃不会把整个结果清空（合法的照样留下）",
        len(hyp.binary_relations) + len(hyp.hyperedges) == 2,
    )
    c.check("丢弃时不会抛异常（曾经写成 self.name，那个属性不存在）", True)

    # 全空也不该炸
    empty = gen._parse_response('{"binary_relations": [], "hyperedges": []}', "q", [])
    c.check("全空输出解析成空假说而不是报错", not empty.binary_relations and not empty.hyperedges)
    junk = gen._parse_response("不是 JSON", "q", [])
    c.check("乱码输出解析成空假说而不是报错", not junk.binary_relations and not junk.hyperedges)

    # ---- 执行器计数口径 ----
    # 口径本身定义在 agent/validation/protocol.py（唯一来源，见
    # tests/test_verify_protocol.py）；这里只锁"执行器是调用它、且在计数之前调用"。
    src = (ROOT / "agent" / "reasoning" / "executor.py").read_text(encoding="utf-8")
    c.check(
        "执行器调用统一口径判定（protocol.is_valid_assertion）",
        "is_valid_assertion(" in src and "invalid_reason(" in src,
    )
    i_guard = src.index("is_valid_assertion(")
    i_count = src.index("n_assertions += 1")
    c.check("校验在计数之前（顺序反了等于没校验）", i_guard < i_count, (i_guard, i_count))
    c.check(
        "超边走同一口径（不再内联成员数门槛）",
        'is_valid_assertion("hyperedge"' in src
        and "len([e for e in (h.entities or []) if str(e).strip()]) < 3" not in src,
    )
    c.check(
        "口径与 Assertion.is_valid 一致（二元要 head+tail，超边要 ≥3 成员，且门槛常量只有一份）",
        "MIN_HYPEREDGE_MEMBERS"
        in (ROOT / "agent" / "validation" / "assertion.py").read_text(encoding="utf-8"),
    )

    # ---- 提示词：不能再出现字面量省略号，且生成/修正必须共用同一份 schema ----
    prompts = (ROOT / "agent" / "reasoning" / "prompts.py").read_text(encoding="utf-8")
    refine = prompts[prompts.index("HYPOTHESIS_REFINEMENT_PROMPT") : prompts.index("RCA_PROMPT")]
    gen = prompts[
        prompts.index("HYPOTHESIS_GENERATION_PROMPT") : prompts.index(
            "HYPOTHESIS_REFINEMENT_PROMPT"
        )
    ]
    c.check(
        "修正提示词不再用 [... ] 糊弄字段表",
        '"binary_relations": [...]' not in refine and '"hyperedges": [...]' not in refine,
    )
    # 根因是"两份提示词各写一遍 schema、改一处漏一处"。改成共用一份之后，
    # 两边都只能通过 {schema} 引用，结构上不可能再漂移。
    from agent.reasoning.prompts import HYPOTHESIS_JSON_SCHEMA

    c.check(
        "生成与修正**共用同一份** schema（结构上杜绝两边漂移）",
        "{schema}" in gen and "{schema}" in refine,
    )
    c.check(
        "schema 里逐字段给出锚点结构",
        '"head"' in HYPOTHESIS_JSON_SCHEMA
        and '"relation"' in HYPOTHESIS_JSON_SCHEMA
        and '"tail"' in HYPOTHESIS_JSON_SCHEMA
        and '"entities"' in HYPOTHESIS_JSON_SCHEMA,
    )
    c.check(
        "schema 只有断言 + 结论 + 缺口 + 实验设计，没有链条/层级/证据状态这些自造字段",
        '"experiment_design"' in HYPOTHESIS_JSON_SCHEMA
        and '"evidence_gaps"' in HYPOTHESIS_JSON_SCHEMA
        and '"conclusion"' in HYPOTHESIS_JSON_SCHEMA
        and "mechanism_steps" not in HYPOTHESIS_JSON_SCHEMA
        and "evidence_state" not in HYPOTHESIS_JSON_SCHEMA
        and "source_layer" not in HYPOTHESIS_JSON_SCHEMA,
    )
    c.check("修正提示词明说 head/tail 不许为空", "Empty `head` or `tail` is invalid" in refine)
    c.check(
        "修正提示词给出'没有就输出空数组'的退路（免得模型凑数）", '"binary_relations": []' in refine
    )
    # 关键：修正**不许**把推断步骤删掉，否则多轮迭代会把深度剪没
    c.check(
        "修正提示词明确禁止因为材料没支持就把断言删掉（要写进 evidence_gaps）",
        "Do not delete an assertion just because" in refine and "evidence_gaps" in refine,
    )

    # 提示词里既有 {占位符} 又有 JSON 结构，写错会在**运行期**抛 KeyError/IndexError，
    # 把每一轮生成/修正都打断。必须真的 format 一遍。
    from agent.reasoning.prompts import HYPOTHESIS_GENERATION_PROMPT, HYPOTHESIS_REFINEMENT_PROMPT

    try:
        filled = HYPOTHESIS_REFINEMENT_PROMPT.format(
            query="q",
            observations="o",
            neighborhood_info="{}",
            constraints="{}",
            feedback="f",
            structured_corrections="c",
            schema=HYPOTHESIS_JSON_SCHEMA,
        )
        c.check(
            "修正提示词能正常 format，且注入后含实验设计字段",
            "experiment_design" in filled and "mechanism_steps" not in filled,
        )
    except Exception as exc:  # noqa: BLE001
        c.check(
            "修正提示词能正常 format，且注入后含实验设计字段", False, f"{type(exc).__name__}: {exc}"
        )
    try:
        g = HYPOTHESIS_GENERATION_PROMPT.format(
            query="q",
            observations="o",
            neighborhood_info="{}",
            constraints="{}",
            schema=HYPOTHESIS_JSON_SCHEMA,
            retrieved_evidence="（未启用外部检索）",
        )
        c.check(
            "初始生成提示词能正常 format，且要求断言用材料原词、禁止凑数",
            "verbatim from the material" in g
            and "as many assertions as the material supports" in g
            and "mechanism_steps" not in g,
        )
    except Exception as exc:  # noqa: BLE001
        c.check(
            "初始生成提示词能正常 format，且要求断言用材料原词、禁止凑数",
            False,
            f"{type(exc).__name__}: {exc}",
        )

    # ---- 迭代排序：门槛优先，再看支持率与置信度 ----
    from agent.reasoning.hypothesis import BinaryHypothesis, Hypothesis
    from agent.reasoning.orchestrator import _round_key
    from agent.reasoning.trajectory_audit import hypothesis_statements

    def hyp(n_assertions, name):
        h = Hypothesis(query="q", observations=[])
        h.binary_relations = [
            BinaryHypothesis(head=f"{name}{i}", relation="R", tail="t") for i in range(n_assertions)
        ]
        return h

    rich, thin = hyp(5, "a"), hyp(1, "b")
    sts = hypothesis_statements(rich)
    c.check(
        "断言列表只来自二元断言 + 超边（超边整体算一条）",
        len(sts) == 5 and sts[0].startswith("(a0)"),
        sts[:2],
    )
    c.check("断言条数与数据结构一致", rich.n_assertions == 5 and thin.n_assertions == 1)

    class R:
        def __init__(self, h, rate, conf=0.5):
            self.hypothesis, self.confidence, self.rate = h, conf, rate

        def key(self, threshold=0.6):
            return _round_key(self.rate, threshold)

    c.check("达标方胜出不达标方（门槛优先）", R(thin, 0.9).key() > R(rich, 0.2).key())
    c.check("都不达标时按支持率比较", R(rich, 0.5).key() > R(thin, 0.4).key())
    c.check(
        "排序只看断言支持率（置信度已删，不再参与）",
        R(rich, 0.8, 0.9).key() == R(rich, 0.8, 0.5).key(),
    )

    # 论证成立是第二个停止条件：支持率达标但结论推不出来，必须继续迭代
    orch_now = (ROOT / "agent" / "reasoning" / "orchestrator.py").read_text(encoding="utf-8")
    c.check(
        "支持率达标但论证不成立 → 不判成功，继续迭代",
        "if rate >= self.assertion_threshold and argument_ok:" in orch_now
        and "argument_ok = established is not False" in orch_now,
    )
    audit_now = (ROOT / "agent" / "reasoning" / "trajectory_audit.py").read_text(encoding="utf-8")
    c.check(
        "论证缺什么交给 RCA（argument_gap 诊断）",
        '"argument_gap"' in audit_now and "conclusion_not_established" in audit_now,
    )
    c.check(
        "离题断言从支持率分母剔除，但仍作为诊断交给 RCA",
        "n_in_answer" in audit_now and "not_part_of_answer" in audit_now,
    )
    c.check(
        "结果里如实记录论证是否成立",
        '"argument_established"' in orch_now and '"argument_missing"' in orch_now,
    )

    orch_src = (ROOT / "agent" / "reasoning" / "orchestrator.py").read_text(encoding="utf-8")
    c.check(
        "迭代终止判据用 is_complete（有断言才算产出）",
        "if not refined.is_complete:" in orch_src
        and "if not refined.binary_relations and not refined.hyperedges:" not in orch_src,
    )
    c.check(
        "排序时把达标阈值传进去（门槛优先于深度）", "threshold=self.assertion_threshold" in orch_src
    )

    # ---- A：把外部工具公开给生成器，分子层不再靠模型记忆 ----
    # 实测：图谱里甲基化机器（DNMT/TET/5mC/CpG）是 0 个，9B 于是缩写成 DN/OB、
    # 甚至编出 fluoride treatment。收紧三轮提示词都治不了 —— 问题不在措辞，
    # 在于模型没有信息来源。所以生成前先检索，且**与核验者用同一套工具**。
    gen_src = (ROOT / "agent" / "reasoning" / "generator_agent.py").read_text(encoding="utf-8")
    retr = (ROOT / "agent" / "reasoning" / "mechanism_retrieval.py").read_text(encoding="utf-8")
    c.check(
        "生成器支持注入检索到的证据",
        'retrieved_evidence: str = ""' in gen_src
        and "retrieved_evidence=retrieved_evidence" in gen_src,
    )
    # 生成侧的工具是**内外两套的并集**：既能在图谱里走，也能去外部补；
    # 外部那一组由 enable_external 总开关控制（对照"外部知识对推理的影响"）。
    c.check(
        "检索器把内部工具与外部工具合成一张表，且外部整组可关",
        "ExternalEvidenceTools" in retr
        and "InternalEvidenceTools" in retr
        and "tools + self._internal_owner.build()" in retr
        and "if self.enable_external:" in retr,
    )
    c.check(
        "检索提示词按工具范围切换，并要求只写工具返回的内容",
        "TOOL_SCOPE_EXTERNAL" in retr
        and "TOOL_SCOPE_INTERNAL_ONLY" in retr
        and "Call at least {min_tools} tools" in retr
        and "Report only what the tools returned" in retr,
    )
    # 检索预算：上限与联网基线用同一个数（20 = Qwen-Agent 的 MAX_LLM_CALL_PER_RUN），
    # 并明说"互不依赖的查询同一个回合一起发"（框架会把同回合的工具调用并行执行）。
    c.check(
        "检索有调用预算，且要求互不依赖的查询同回合并发",
        "{max_tools} tool calls in total" in retr
        and "in the same turn" in retr
        and "max_tool_calls: int = 20" in retr,
    )
    c.check("预算用到 2/3 时提示收敛", "CONVERGE_AT" in retr and "CONVERGE_PROMPT" in retr)
    # 教训：只写"优先 literature_search"时，9B 全程不碰 web_search，
    # 而分子细节几乎只能从联网检索拿到 —— 所以外部检索是**硬要求**，不是"优先"。
    c.check(
        "外部工具打开时，图谱内查询与外部检索都是硬要求",
        "At least one must be a graph query" in retr
        and "at least one an external search" in retr
        and re.search(r'"get_neighborhood",\s*"find_relation"', retr)
        and re.search(r'"web_search",\s*"literature_search"', retr),
    )

    # 图谱没有统一关系 schema：字面查不到时必须能走语义（嵌入）检索，否则
    # "换个说法就查不到"会被误读成"图谱里没有"，链条就退化成模型自由发挥。
    tools_src = (ROOT / "agent" / "reasoning" / "internal_tools.py").read_text(encoding="utf-8")
    c.check(
        "内部工具表里有语义检索工具（嵌入检索实体与超边）",
        "def semantic_search" in tools_src
        and 'name="semantic_search"' in tools_src
        and "search_entity(" in tools_src
        and "search_hyperedges(" in tools_src,
    )
    c.check(
        "检索提示词：图谱内工具优先语义检索，并明确「字面查不到不等于没有」",
        "semantic_search" in retr
        and "no fixed vocabulary" in retr
        and "do NOT conclude the knowledge is missing" in retr,
    )
    c.check(
        "检索提示词带上图谱**实际存在**的关系名清单",
        "{relation_types}" in retr
        and "def _relation_types" in retr
        and "get_all_relation_types" in retr,
    )

    # 真实事故：neutrophils --[IDENTIFIED_BY]--> MPO 在图谱里、锚点列表显示"已知"，
    # 轨迹审计却判"无依据" —— 因为执行器匹配到的锚点没进审计材料。同页两块信息
    # 互相矛盾。
    audit_src = (ROOT / "agent" / "reasoning" / "trajectory_audit.py").read_text(encoding="utf-8")
    orch_src = (ROOT / "agent" / "reasoning" / "orchestrator.py").read_text(encoding="utf-8")
    c.check(
        "执行器匹配到的图谱锚点也交给审计（否则与「已知」标记自相矛盾）",
        "graph_matches" in audit_src
        and "matched in OUR knowledge graph" in audit_src
        and "graph_matches=(result.supported_assertions or None)" in orch_src,
    )

    # 审计模型没吐出合法 JSON 时**不能默认全判无依据**：那会把"这次没审出来"
    # 渲染成"断言支持率 0%"，看起来像"一条证据都没有"。必须返回 error + rate=None，
    # 由编排器按"本轮无审计结果"处理（不覆盖历史最优、提前结束迭代）。
    import asyncio as _asyncio

    from agent.reasoning.trajectory_audit import TrajectoryAuditor as _Auditor

    class _BadLLM:
        async def ainvoke(self, _p):
            return type("M", (), {"content": "sorry, I cannot do that"})()

    class _BadFactory:
        def create(self, **_k):
            return _BadLLM()

    bad = _asyncio.run(_Auditor(_BadFactory()).audit("q", ["a --> b"], "material"))
    c.check(
        "审计解析失败时返回 rate=None + error，而不是静默判成 0%",
        bad.get("support_rate") is None and bad.get("error") and bad.get("items") == [],
        (bad.get("support_rate"), bad.get("error")),
    )
    c.check(
        "编排器区分「审计失败」与「支持率 0」",
        'audit_failed = audit.get("support_rate") is None' in orch_src
        and "if audit_failed:" in orch_src,
    )
    c.check("外部工具关闭时，提示词改成只用图谱与原文", "no external tool is available" in retr)
    c.check(
        "检索提示词要求空返回必须换词/换工具重试", "change the keywords or switch tools" in retr
    )
    c.check(
        "框架自己打一枪联网检索（不把工具选择全交给 9B）",
        "_direct_web_probe" in retr and "direct web retrieval by the framework" in retr,
    )
    # 教训：只问"哪个阶段变化最大"，联网检索就只回阶段性结论，
    # 整段证据里一个分子名都没有 —— 所以直连检索要分"问题层面/分子机制层面"两问。
    c.check(
        "直连检索分两条检索式（问题层面 + 分子机制层面）",
        "_probe_queries" in retr
        and "molecular mechanism level" in retr
        and '"molecular mechanism"' in retr,
    )
    # 证据不截断：检索回来的东西原样进提示词。以前有几道闸（每条工具输出 1200 字符、
    # 只留最后 12 条、总量 10000 字符、审计材料 24000 字符），一次 36 次调用的检索
    # 会被砍掉大半，而且把带编号的可引用块切碎 —— 外部证据因此永远进不了断言。
    gen_src2 = (ROOT / "agent" / "reasoning" / "generator_agent.py").read_text(encoding="utf-8")
    audit_src2 = (ROOT / "agent" / "reasoning" / "trajectory_audit.py").read_text(encoding="utf-8")
    tools_src2 = (ROOT / "agent" / "reasoning" / "internal_tools.py").read_text(encoding="utf-8")
    web_src2 = (ROOT / "agent" / "baselines" / "web_tools.py").read_text(encoding="utf-8")
    c.check(
        "证据链路上没有任何截断闸",
        "MAX_EVIDENCE_CHARS" not in gen_src2
        and "_bounded_evidence" not in gen_src2
        and "limit: int = 24000" not in audit_src2
        and "_clip" not in tools_src2
        and "_truncate" not in web_src2,
    )
    # 工具层实测：Europe PMC 会间歇性无返回，get_json 之前只发一次请求，
    # 于是工具报"文献检索失败（无返回）"，智能体就此放弃。
    cli_client = (ROOT / "agent" / "validation" / "client.py").read_text(encoding="utf-8")
    tools_src = (ROOT / "agent" / "validation" / "external_tools.py").read_text(encoding="utf-8")
    c.check(
        "HTTP 客户端对瞬时故障做有界重试",
        "RETRY_ATTEMPTS = 3" in cli_client and "RETRY_STATUS" in cli_client,
    )
    c.check(
        "重试耗尽时抬到 warning（不再静默成 None→查不到证据）",
        re.search(r'logger\.warning\(\s*"\[%s\] 请求失败（已重试 %d 次）', cli_client) is not None,
    )
    c.check(
        "文献检索空返回时用最简检索式重试，并提示改用 web_search",
        "_simplify_query" in tools_src and "Consider retrying with web_search" in tools_src,
    )
    c.check(
        "检索失败不影响生成（永不抛异常）",
        "except Exception as exc:  # noqa: BLE001" in retr and '"ok": False' in retr,
    )
    c.check(
        "生成器不再自申报证据状态（已知/文献/推断），一律由轨迹审计判定",
        "EVIDENCE_LITERATURE" not in gen_src
        and "evidence_state" not in gen_src
        and "_ground_step" not in gen_src,
    )

    # 检索确实会写进提示词
    from agent.reasoning.prompts import HYPOTHESIS_GENERATION_PROMPT as _GP

    filled = _GP.format(
        query="q",
        observations="o",
        neighborhood_info="{}",
        constraints="{}",
        schema=HYPOTHESIS_JSON_SCHEMA,
        retrieved_evidence="【检索到的机制证据】DNMT1 被招募至损伤位点",
    )
    c.check(
        "检索到的证据真的注入到生成提示词里",
        "DNMT1" in filled and "retrieved_evidence" not in filled,
    )
    c.check(
        "检索总结要求逐条综合全部材料，而不是一句转述",
        "not a one-line" in retr and "Every returned item that bears on the question" in retr,
    )

    # ---- A 的接线完整性：光有检索器不算数，得真的接到生成/精炼两条通路上 ----
    # 精炼（refine）曾经只转发 feedback/constraints/corrections，
    # 检索到的证据在第二轮迭代就断了 —— 迭代越多、分子层越回退到纯推断。
    refine_body = gen_src.split("async def refine(", 1)[-1]
    c.check(
        "refine 把检索证据继续转发给 generate（第二轮迭代不丢证据）",
        "retrieved_evidence=retrieved_evidence" in refine_body,
    )
    c.check(
        "orchestrator 的生成与精炼两条调用都带上检索证据",
        orch_src.count("retrieved_evidence=retrieved_evidence") >= 2,
    )
    c.check(
        "检索发生在生成之前，且结果回传给前端",
        'retrieved_evidence = self.last_retrieval.get("evidence_text")' in orch_src
        and '"mechanism_retrieval": self._retrieval_brief()' in orch_src,
    )
    c.check(
        "检索材料完整回传（不节选：界面要能逐条看模型读到了什么）",
        "def _retrieval_brief(" in orch_src
        and "evidence_text" in orch_src
        and "evidence_chars" in orch_src
        and "evidence_excerpt" not in orch_src,
    )

    # ---- 命令行 json 收口：supported_assertions 里是断言 dataclass ----
    # 实测 `json.dump(result)` 直接 TypeError: Object of type BinaryHypothesis
    # is not JSON serializable —— Web 那条通路有 jsonable_encoder 兜着，命令行没有。
    cli_src = (ROOT / "reasoning_cli.py").read_text(encoding="utf-8")
    c.check(
        "命令行输出统一走 jsonable 收口（dataclass 转 dict）",
        "def jsonable(" in cli_src and "return jsonable(" in cli_src,
    )
    c.check(
        "推理结果落盘带 default=str 兜底",
        "json.dump(result, f, ensure_ascii=False, indent=2, default=str)" in cli_src,
    )
    from reasoning_cli import jsonable as _jsonable

    class _FakeAssertion:
        def to_dict(self):
            return {"kind": "binary", "head": "A"}

    c.check(
        "jsonable 能把带 to_dict 的对象转成可序列化结构",
        _jsonable({"a": [_FakeAssertion()]}) == {"a": [{"kind": "binary", "head": "A"}]},
    )
    c.check(
        "jsonable 对普通标量/字典无副作用",
        _jsonable({"x": 1, "y": {"z": [True, None]}}) == {"x": 1, "y": {"z": [True, None]}},
    )

    # ---- 嵌入侧的两个真 bug：缓存键与文本不同步 / 过期索引被接受 ----
    # 实测（SiliconFlow BAAI/bge-m3）：cos('dna methylation','DNA methylation')=0.39，
    # 这个端点对大小写异常敏感；而索引里的名字来自 KG 键（全小写）。
    # 原实现把缓存键写成小写、却把原始大小写文本送去嵌入，两个大小写变体共用一个
    # 缓存槽却对应不同向量 —— 于是 'DNA methylation' 召不回自己（排名 9206/10659），
    # 意图识别的候选池因此全变成噪声，链条里长出 fluoride treatment → TOS。
    import numpy as _np

    from agent.reasoning.entity_index import INDEX_VERSION, EntityVectorIndex, normalize_text
    from agent.reasoning.intent_agent import IntentAgent

    c.check(
        "索引/查询共用同一个文本规范化（小写 + 压空白）",
        normalize_text("  DNA   Methylation ") == "dna methylation",
    )
    c.check("索引版本已提升（旧向量一律失效重建）", INDEX_VERSION >= 2)

    class _FakeEmbClient:
        def __init__(self):
            self.calls = []
            self.vectors = {}

        def _vec(self, text):
            # 每个不同文本给一个确定但互不相同的向量；大小写不同 => 不同向量
            seed = abs(hash(text)) % 97 + 1
            v = _np.array([seed, seed + 1, seed + 2], dtype=_np.float32)
            return (v / _np.linalg.norm(v)).tolist()

        def embed_query(self, text):
            self.calls.append(text)
            v = _np.asarray(self._vec(text), dtype=_np.float32)
            v = v / _np.linalg.norm(v)
            self.vectors[text] = v
            return v.tolist()

    class _FakeFactory:
        embedding_model = "fake-embed"

        def __init__(self):
            self.client = _FakeEmbClient()

        def create_embedding(self):
            return self.client

    class _FakeCache:
        def __init__(self):
            self.store = {}

        def get(self, key):
            return self.store.get(key)

        def set(self, key, value):
            self.store[key] = value

    agent = IntentAgent.__new__(IntentAgent)
    agent.llm_factory = _FakeFactory()
    agent._embedding_cache = _FakeCache()
    agent._vector_cache = {}
    agent._embedding_failures = 0
    agent._embedding_disabled = False

    v_upper = agent._get_embedding("DNA Methylation")
    calls_after_first = list(agent.llm_factory.client.calls)
    v_lower = agent._get_embedding("dna methylation")
    c.check(
        "大小写变体只嵌入一次（缓存键与嵌入文本同步）",
        len(agent.llm_factory.client.calls) == len(calls_after_first)
        and calls_after_first == ["dna methylation"],
        f"实际调用: {agent.llm_factory.client.calls}",
    )
    c.check("大小写变体拿到同一个向量（不再串号）", _np.allclose(v_upper, v_lower))

    # 概念拆分召回：相对阈值 + 词元重叠两条截断规则
    from agent.reasoning.intent_agent import CONCEPT_PROMPT  # noqa: E402

    c.check(
        "概念抽取提示词要求英文规范术语、2-4 个、输出 JSON",
        "canonical English term" in CONCEPT_PROMPT
        and "2-4 core concepts" in CONCEPT_PROMPT
        and '"concepts"' in CONCEPT_PROMPT,
    )
    intent_src = (ROOT / "agent" / "reasoning" / "intent_agent.py").read_text(encoding="utf-8")
    c.check(
        "候选召回先拆概念再按概念召回（不再拿整句当查询）",
        "_extract_concepts(query)" in intent_src
        and "concepts=concepts" in intent_src
        and "self._recall_by_concepts(concepts)" in intent_src,
    )
    c.check(
        "概念召回用相对阈值截断（top1 − margin），不用绝对阈值",
        "float(hits[0][1]) - margin" in intent_src and "margin: float = 0.10" in intent_src,
    )
    c.check(
        "概念召回要求与实体名有词元重叠（挡掉 species→ros/sm/eyes 这种退化噪声）",
        "_lexically_related" in intent_src
        and "tc & tn" not in intent_src
        and "IntentAgent._token_set(c) & IntentAgent._token_set(n)" in intent_src,
    )
    c.check(
        "未能命中的概念记成 gap，而不是硬塞实体",
        "gaps.append(concept)" in intent_src and '"concept_gaps"' in intent_src,
    )

    _lex = IntentAgent._lexically_related

    class _LexProbe:
        pass

    _LexProbe._lexically_related = staticmethod(_lex)
    c.check(
        "词元重叠判定：大小写/连字符归一后匹配",
        _lex("DNA methylation", "dna methylation") is True
        and _lex("5-methylcytosine", "5 methylcytosine") is True,
    )
    c.check(
        "词元重叠判定：毫无关系的概念被挡掉（species vs ros）",
        _lex("species", "ros") is False
        and _lex("species", "navigation") is False
        and _lex("bone loss", "fragmentation") is False,
    )

    # 过期索引：存盘模型为空或与当前模型不符时，必须拒绝加载。
    # 每个用例用独立目录 —— 进程内缓存按「目录|key|模型」缓存，同目录会被缓存命中，
    # 那正是生产环境想要的行为（运行中的进程不会有人偷改索引文件）。
    import json as _json
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        idx = EntityVectorIndex(index_dir=root / "case_ok")
        names = ["dna methylation", "spaceflight"]
        idx.names, idx.types = list(names), ["", ""]
        idx.matrix = _np.array([[1.0, 0.0], [0.0, 1.0]], dtype=_np.float32)
        idx.save("modelprobe", "fake-embed")
        c.check(
            "索引存成 npy + meta（不再写 242MB 的 JSON）",
            (root / "case_ok" / "modelprobe.npy").exists()
            and (root / "case_ok" / "modelprobe.meta.json").exists()
            and not (root / "case_ok" / "modelprobe.json").exists(),
        )
        fresh0 = EntityVectorIndex(index_dir=root / "case_ok")
        c.check(
            "npy 索引可正常加载", fresh0.load("modelprobe", "fake-embed") and fresh0.names == names
        )

        for i, (stored_model, expect) in enumerate(
            (("", False), ("other-model", False), ("fake-embed", True))
        ):
            case = root / f"case_{i}"
            case.mkdir(parents=True, exist_ok=True)
            _np.save(
                case / "modelprobe.npy", _np.array([[1.0, 0.0], [0.0, 1.0]], dtype=_np.float32)
            )
            (case / "modelprobe.meta.json").write_text(
                _json.dumps(
                    {
                        "version": INDEX_VERSION,
                        "model": stored_model,
                        "names": names,
                        "types": ["", ""],
                    }
                ),
                encoding="utf-8",
            )
            fresh = EntityVectorIndex(index_dir=case)
            got = fresh.load("modelprobe", "fake-embed")
            c.check(
                f"磁盘索引模型={stored_model!r} 时{'接受' if expect else '拒绝'}加载", got is expect
            )

    # 进程内缓存：同一份索引不该反复读盘（Web 长驻进程每个任务都会新建 IntentAgent）
    idx_src = (ROOT / "agent" / "reasoning" / "entity_index.py").read_text(encoding="utf-8")
    c.check(
        "索引有进程内缓存（避免每个推理任务重复读盘）",
        "_LOADED_INDEX_CACHE" in idx_src and "cached = _LOADED_INDEX_CACHE.get(ck)" in idx_src,
    )

    # 自然语言描述与总结互不依赖：必须并发发起，不能串行等两次完整生成
    c.check(
        "NL 与总结并发发起（原先串行两次散文生成，实测白等上百秒）",
        "asyncio.gather(" in orch_src
        and "NL与总结（并发）" in orch_src
        and "rule_summary" in orch_src,
    )

    # ---- 外部图谱 schema：以前是无向匹配 + 自造置信度，等于瞎蒙关系 ----
    # 实测证据：Hetionet 有 24 种带方向的 metaedge（UPREGULATES_CuG 等），
    # SPOKE /types 列了 88 种边类型；而适配器当时写成 `MATCH (a)-[e]-(b)`（无向），
    # 并在证据上盖 0.75 / 0.8 这种自己编的分数。
    from agent.validation.kg_schemas import (
        DGIDB,
        HETIONET,  # noqa: E402
        METAEDGE_ENDPOINTS,
        SPOKE,
        endpoints_of,
        parse_metaedge,
    )
    from agent.validation import sources as _src

    src_text = (ROOT / "agent" / "validation" / "sources.py").read_text(encoding="utf-8")
    schema_text = (ROOT / "agent" / "validation" / "kg_schemas.py").read_text(encoding="utf-8")

    c.check(
        "schema 落成数据并记录来源与枚举方式（可复核）",
        HETIONET.source
        and HETIONET.enumerated_by
        and SPOKE.enumerated_by
        and len(HETIONET.edge_types) == 24
        and HETIONET.exhaustive is True,
    )
    c.check(
        "metaedge 方向语义来自实测（44 个编码）、未实测的返回 None 而不是猜",
        len(METAEDGE_ENDPOINTS) == 44
        and parse_metaedge("UPREGULATES_CuG")[2] == ("Compound", "Gene")
        and endpoints_of("PARTOF_PDpP") is None,
    )
    c.check(
        "动词含下划线时编码取最后一段（RESISTANT_TO_mGrC）",
        parse_metaedge("RESISTANT_TO_mGrC")[1] == "mGrC",
    )
    c.check(
        "DGIdb 的方向字段来自 introspect 到的 Directionality 枚举",
        DGIDB.edge_types == ("ACTIVATING", "INHIBITORY", "DIRECTIONALITY_UNCLEAR")
        and "Directionality" in DGIDB.enumerated_by,
    )

    c.check(
        "Hetionet 查询改成正反两次有向匹配（不再 `-[e]-` 无向）",
        '"(a)-[e]->(b)"' in src_text
        and '"(a)<-[e]-(b)"' in src_text
        and "MATCH (a)-[e]-(b) " not in src_text,
    )
    c.check(
        "返回的边类型按 schema 校验，未知类型丢弃并记日志",
        "不在 schema 清单内，丢弃该条证据" in src_text
        and "schema.exhaustive and not schema.has_edge_type" in src_text,
    )
    c.check(
        "删除所有自造置信度（0.75 / 0.8 / 0.9 / 0.85 / 分档映射）",
        '"confidence": 0.75' not in src_text
        and '"confidence": 0.8' not in src_text
        and '"confidence": 0.9' not in src_text
        and '"confidence": 0.85' not in src_text
        and "OT_ASSOC_CONFIDENCE" not in src_text
        and "COOCCURRENCE_BANDS" not in src_text,
    )
    c.check(
        "自造方向关键词表已整表删除（tuning.py 不再存在）",
        not (ROOT / "agent" / "validation" / "tuning.py").exists()
        and "INHIBIT_KEYWORDS" not in src_text
        and "ACTIVATE_KEYWORDS" not in src_text,
    )
    c.check(
        "Open Targets 按实体类型路由（不再用关系关键词决定查哪条路径）",
        "按**实体类型**路由" in src_text
        and "treats_like" not in src_text
        and "causes_like" not in src_text
        and "assoc_like" not in src_text,
    )
    c.check(
        "DGIdb 取用对方自带的 directionality/definition 字段",
        "directionality { type directionality definition }" in src_text
        or "interactionTypes { type directionality definition }" in src_text,
    )
    c.check(
        "证据文本写成显式箭头（方向不能只隐含在类型名里）",
        '"-->"' in src_text and '"<--"' in src_text,
    )
    c.check(
        "工具描述里带 schema 摘要（智能体按图谱能力提问，不瞎问路径）",
        "schema_hint(name"
        in (ROOT / "agent" / "validation" / "external_tools.py").read_text(encoding="utf-8")
        and "schema_hint" in schema_text,
    )
    # 运行时枚举：Hetionet Cypher 实时枚举，结果落盘；SPOKE 走自带的 /types 快照
    c.check(
        "Hetionet 支持运行时枚举 schema 并落盘缓存",
        "def load_hetionet_schema" in schema_text
        and "cache" in schema_text
        and "_write_cache" in schema_text,
    )

    # 无分数时不得凭空生成 confidence 字段的数字
    class _FakeClient:
        def get_json(self, *_a, **_k):
            return None

        def post_json(self, *_a, **_k):
            return None

    c.check(
        "适配器不再给证据硬塞 confidence（无可信来源时保持 None）",
        all(
            h.get("confidence") is None
            for h in _src.EuropePMCSource(client=_FakeClient(), enabled=False).relation_evidence(
                "a", "b", "c"
            )
        ),
    )

    # 表 5 抽样池与表 6 断言集合同口径这件事，已由专门模块锁死：
    #   tests/test_verify_protocol.py（协议唯一来源）
    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
