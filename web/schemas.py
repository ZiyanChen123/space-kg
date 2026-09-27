"""
web/schemas.py — Web API 的请求/响应模型（Pydantic）

说明：所有可能影响结果的数值参数都在这里显式声明并给出默认值，
不使用隐藏的硬编码常量。
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

# 核验相关的默认值取自 agent.validation.protocol（唯一来源），
# 避免"表 5/表 6/前端"各写一份而各自漂移。
from agent.validation.protocol import (
    DEFAULT_ENABLE_WEB_SEARCH,
    DEFAULT_VERIFY_ITERATIONS,
)


# ======================================================================
# 通用
# ======================================================================

class JobAccepted(BaseModel):
    job_id: str
    kind: str
    status: str
    message: str = "任务已提交，请轮询 /api/jobs/{job_id} 获取结果"


# ======================================================================
# 推理 / 假说生成
# ======================================================================

class ReasoningRequest(BaseModel):
    query: str = Field(..., description="自然语言科学问题")
    kg: str = Field("", description="知识图谱名称（data/final 下的文件名，不含扩展名）")
    max_iterations: int = Field(3, ge=1, le=10, description="最大迭代轮次")
    assertion_threshold: float = Field(
        0.6, ge=0.0, le=1.0, description="内部断言支持率达标阈值（达到即终止迭代）"
    )
    cross_validate: bool = Field(False, description="是否做外部断言核验（ReAct 智能体 + 外部知识库）")
    internal_verify: bool = Field(
        False,
        description="是否用内部核验智能体复核断言（知识超图 + 原文分块）；"
                    "精确命中的二元关系直接算支持，超边与其余断言逐条由智能体判定并给出诊断",
    )
    surprise: bool = Field(
        False,
        description="是否计算贝叶斯惊奇度（内部/外部证据各一个）。"
                    "需要先启用内部核验或外部核验以提供证据；成本为每断言 2n 次 LLM 采样",
    )
    surprise_samples: int = Field(
        30, ge=1, le=30,
        description="惊奇度先验/后验**各**采样次数 n（默认 30，对齐 AutoDiscovery 主实验）。"
                    "每个断言实际产生 2n 次 LLM 调用",
    )
    provider: Optional[str] = Field(None, description="LLM 提供商: local/icompify/siliconflow")
    max_validate_items: int = Field(
        60, ge=1, le=500,
        description="外部核验最多处理的断言条数（控制外部 API 调用量）",
    )
    mechanism_retrieval: bool = Field(
        True,
        description="生成假说前先做一轮机制证据检索（ReAct 智能体 + 与核验**同一套**工具："
                    "知识超图检索 / 文献检索 / 联网检索），把检索到的分子机制材料注入生成提示词。"
                    "关闭后生成只依赖图谱与模型自身知识",
    )
    mechanism_retrieval_tool_calls: int = Field(
        8, ge=3, le=20, description="机制证据检索最少工具调用次数（低于 3 会退化为空检索）",
    )
    mechanism_retrieval_web_search: bool = Field(
        True, description="机制证据检索是否启用通用联网检索（web_search）"
    )


class ReasoningBatchRequest(BaseModel):
    """批量推理：一次提交多个问题。"""

    queries: List[str] = Field(..., min_length=1)
    kg: str = ""
    max_iterations: int = Field(3, ge=1, le=10)
    assertion_threshold: float = Field(0.6, ge=0.0, le=1.0)
    cross_validate: bool = False
    internal_verify: bool = Field(
        False, description="是否用内部核验智能体复核断言（知识超图 + 原文分块）"
    )
    mechanism_retrieval: Optional[bool] = Field(
        None,
        description="是否在生成假说前做机制证据检索。不传时取 config/pipeline.yaml 的 "
                    "reasoning.mechanism_retrieval.enabled",
    )
    mechanism_retrieval_tool_calls: Optional[int] = Field(None, ge=3, le=20)
    mechanism_retrieval_web_search: Optional[bool] = Field(None)
    provider: Optional[str] = None
    use_hyperedge: bool = Field(True, description="False 时屏蔽超边（纯二元关系基线）")
    compare_hyperedge: bool = Field(
        False, description="对每个问题同时跑『含超边』与『不含超边』两种配置"
    )


class ValidationRequest(BaseModel):
    kind: str = Field("binary", description="断言类型：binary / hyperedge")
    head: str = ""
    relation: str = ""
    tail: str = ""
    entities: Optional[List[str]] = Field(
        None, description="超边实体列表；提供后按超边整体核验（忽略 head/tail）"
    )
    description: str = ""
    max_iterations: int = Field(
        20, ge=1, le=40, description="核验 ReAct 最大轮次（默认 20）"
    )
    enable_web_search: bool = Field(
        True, description="是否启用通用联网检索（web_search）"
    )


# ======================================================================
# 批量假说
# ======================================================================

class BatchHypothesisRequest(BaseModel):
    kg: str = ""
    count: int = Field(100, ge=1, le=2000, description="目标假说条数")
    keywords: List[str] = Field(default_factory=list, description="主题关键词")
    scope_text: str = Field("", description="自由文本范围描述")
    quotas: Dict[str, int] = Field(default_factory=dict, description="实体类型配额")
    include_llm: bool = Field(False, description="是否追加 LLM 生成的开放式假说")
    llm_count: int = Field(20, ge=0, le=200)
    provider: Optional[str] = Field(None, description="LLM 提供商（仅 include_llm 时使用）")
    validate_external: bool = Field(True, description="是否做外部断言核验")
    max_validate: int = Field(150, ge=0, le=2000, description="最多验证条数")
    prefix: str = "web_batch"
    title: str = "批量假说清单"


# ======================================================================
# 联网检索基线
# ======================================================================

class WebBaselineRequest(BaseModel):
    queries: List[str] = Field(..., min_length=1)
    provider: Optional[str] = None
    model: Optional[str] = None
    max_iterations: int = Field(8, ge=1, le=20, description="ReAct 最大迭代轮次")


# ======================================================================
# 四方法对比（论文表 6）
# ======================================================================

class ComparisonRequest(BaseModel):
    queries: List[str] = Field(..., min_length=1)
    kg: str = ""
    methods: List[str] = Field(
        default_factory=lambda: ["web", "rag", "binary", "hyper"],
        description="要评测的方法：web / rag / binary / hyper",
    )
    provider: Optional[str] = None
    iterations: int = Field(3, ge=1, le=10, description="KG 推理最大迭代轮次")
    threshold: float = Field(0.6, ge=0.0, le=1.0, description="内部断言支持率达标阈值")
    top_k: int = Field(5, ge=1, le=50, description="RAG 检索条数")
    rag_source: str = Field("auto", description="RAG 语料来源：auto/summary/chunk")
    web_iterations: int = Field(8, ge=1, le=20)
    concurrency: int = Field(3, ge=1, le=10, description="外部断言核验并发")
    verify_iterations: int = Field(
        20, ge=1, le=40,
        description="外部断言核验 ReAct 最大轮次（默认 20，轮次越多检索越充分）",
    )
    verify_web: bool = Field(
        True, description="外部核验是否启用通用联网检索（web_search）"
    )
    internal_verify: bool = Field(
        True, description="是否用内部核验智能体复核断言（知识超图 + 原文分块）"
    )
    mechanism_retrieval: bool = Field(
        True,
        description="KG 推理（binary/hyper）生成假说前先做一轮机制证据检索，"
                    "用的是与外部核验**同一套**工具。开启后 KG 方法也是开卷的，"
                    "与联网检索基线处于同一基准",
    )
    mechanism_retrieval_tool_calls: int = Field(8, ge=3, le=20)
    mechanism_retrieval_web_search: bool = Field(True)
    surprise: bool = Field(
        False, description="是否额外计算贝叶斯惊奇度（内部/外部证据各一个）"
    )
    surprise_samples: int = Field(
        30, ge=1, le=30,
        description="惊奇度先验/后验**各**采样次数 n（默认 30，对齐 AutoDiscovery 主实验）。"
                    "每个断言实际产生 2n 次 LLM 调用；采样逐轮发起，不可合并成一次调用",
    )
    bootstrap: int = Field(2000, ge=100, le=20000,
                           description="bootstrap 置信区间重采样次数")
    figures: bool = Field(True, description="是否生成论文级图（SVG/PDF/PNG）")
    baseline: str = Field("hyper", description="两两对照的基线方法（hyper/binary/rag/web）")


# ======================================================================
# 统计与质检（质量分布 / 冲突与重复 / LLM 抽样验证）
# ======================================================================

class QualityStatsRequest(BaseModel):
    """置信度/清晰度/相关性的分布统计 + 小提琴图。"""

    kg: str = ""
    bins: int = Field(10, ge=5, le=20, description="质量分直方图分箱数")
    figures: bool = Field(True, description="是否生成小提琴图（SVG/PDF/PNG）")


class ConflictDedupRequest(BaseModel):
    """事后冲突检测 + 重复性检测（同一份 KG 上一起跑）。"""

    kg: str = ""
    hyperedge_threshold: float = Field(
        0.5, ge=0.0, le=1.0,
        description="超边进入候选分组的实体重合度阈值",
    )
    use_llm: bool = Field(
        True, description="是否用 LLM 对候选组做等价/冲突判定（关掉则只做规则扫描）"
    )
    provider: Optional[str] = None


class LlmVerifyRequest(BaseModel):
    """LLM 抽样验证抽取准确性（论文表 5）。"""

    kg: str = ""
    sample: int = Field(10, ge=1, le=200, description="每类抽多少条（entity/binary/hyperedge）")
    seed: int = Field(42, ge=0)
    types: List[str] = Field(
        default_factory=lambda: ["entity", "binary", "hyperedge"],
        description="要抽验的条目类型",
    )
    provider: Optional[str] = None
    concurrency: int = Field(3, ge=1, le=10)
    max_iterations: int = Field(DEFAULT_VERIFY_ITERATIONS, ge=1, le=40)
    web_search: bool = Field(DEFAULT_ENABLE_WEB_SEARCH,
                             description="外部核验是否启用通用联网检索")


class BaselineCompareRequest(BaseModel):
    """基线对比表（单智能体基线 / KARMA / 本系统）。"""

    single_agent: str = Field(
        "", description="单智能体基线的 KG json 路径（相对仓库根，"
                        "如 output/baseline_single_agent/kg_global.json）"
    )
    karma: str = Field(
        "", description="KARMA 的 KG json 路径（如 data/final/kg_global_KARMA.json）"
    )
    ours: str = Field(
        "", description="本系统的全局 KG：填 KG 名（如 kg_global_Q8）或 json 路径"
    )
    verify: bool = Field(
        False, description="是否额外跑 LLM 抽样验证来填「加权准确率」"
                            "（慢：每个方法各跑一次抽样核验）"
    )
    sample: int = Field(100, ge=1, le=2000, description="每类抽样条数")
    seed: int = Field(42, ge=0)
    provider: Optional[str] = None
    concurrency: int = Field(3, ge=1, le=10)
    max_iterations: int = Field(DEFAULT_VERIFY_ITERATIONS, ge=1, le=40)
    web_search: bool = Field(DEFAULT_ENABLE_WEB_SEARCH,
                             description="抽样验证是否启用通用联网检索")


# ======================================================================
# 系统工具
# ======================================================================

class QuerySetRequest(BaseModel):
    """生成候选问题集（用于构造评测查询）。"""

    kg: str = ""
    count: int = Field(30, ge=1, le=200)
    seed: int = 42
    min_degree: int = Field(2, ge=0, le=100)
