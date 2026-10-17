"""
web/schemas.py — Web API 的请求/响应模型（Pydantic）

说明：所有可能影响结果的数值参数都在这里显式声明并给出默认值，
不使用隐藏的硬编码常量。
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

# 核验相关的默认值取自 agent.validation.protocol（唯一来源），
# 避免"表 5/表 6/前端"各写一份而各自漂移。
from agent.validation.protocol import (
    DEFAULT_ENABLE_WEB_SEARCH,
    DEFAULT_VERIFY_ITERATIONS,
)

#: 对比评测默认勾选的方法：保持原有四种，不改变默认运行成本。
#: 可选集合以 scripts/evaluate_comparison.py 的 METHOD_ORDER 为准（校验时惰性导入）。
COMPARISON_DEFAULT_METHODS = ["web", "rag", "binary", "hyper"]


class JobAccepted(BaseModel):
    job_id: str
    kind: str
    status: str
    message: str = "任务已提交，请轮询 /api/jobs/{job_id} 获取结果"


class LLMSettings(BaseModel):
    """LLM 接入点（OpenAI 兼容）。三项都留空就用服务器 config/.env 的值。

    不预设厂商渠道：换后端只改这里，不用动服务器文件，也不用维护渠道清单。
    """

    llm_base_url: Optional[str] = Field(
        None, description="OpenAI 兼容接口的 Base URL，如 http://gpu01:11434/v1"
    )
    llm_api_key: Optional[str] = Field(
        None, description="接口密钥；本地 Ollama 可留空"
    )
    llm_model: Optional[str] = Field(
        None, description="模型名，如 qwen3.5:9b / deepseek-ai/DeepSeek-V4-Flash"
    )

    def endpoint(self):
        from agent.llm_factory import LLMEndpoint

        base = (self.llm_base_url or "").strip() or None
        model = (self.llm_model or "").strip() or None
        key = self.llm_api_key if self.llm_api_key is not None else None
        if key is not None:
            key = key.strip()
        return LLMEndpoint(base_url=base, api_key=key, model=model)



class ReasoningRequest(LLMSettings):
    query: str = Field(..., description="自然语言科学问题")
    kg: str = Field("", description="知识图谱名称（data/final 下的文件名，不含扩展名）")
    max_iterations: int = Field(3, ge=1, le=10, description="最大迭代轮次")
    assertion_threshold: float = Field(
        0.6, ge=0.0, le=1.0, description="断言支持率达标阈值（达到即终止迭代）"
    )
    surprise: bool = Field(
        False,
        description="是否计算贝叶斯惊奇度：对比「只看最终断言」与「看完整生成上下文」两种信念。"
                    "成本为每断言 2n 次 LLM 采样",
    )
    surprise_samples: int = Field(
        30, ge=1, le=30,
        description="惊奇度先验/后验**各**采样次数 n（默认 30，对齐 AutoDiscovery 主实验）。"
                    "每个断言实际产生 2n 次 LLM 调用",
    )
    mechanism_retrieval: bool = Field(
        True,
        description="回答之前先做一轮机制证据检索（ReAct 智能体：知识超图检索 / 文献检索 / "
                    "联网检索），把检索到的材料注入生成提示词，同时留下可审计的工具轨迹。"
                    "关闭后生成只依赖图谱邻域与模型自身知识",
    )
    mechanism_retrieval_tool_calls: int = Field(
        8, ge=3, le=20, description="机制证据检索最少工具调用次数（低于 3 会退化为空检索）",
    )
    mechanism_retrieval_web_search: bool = Field(
        True, description="机制证据检索是否启用通用联网检索（web_search）"
    )
    mechanism_retrieval_external: bool = Field(
        True,
        description="机制证据检索是否允许使用外部工具（文献 / 联网 / 外部图谱）。"
                    "关掉后只用本研究图谱的工具，用于对照外部知识对推理的影响",
    )


class ReasoningBatchRequest(LLMSettings):
    """批量推理：一次提交多个问题。"""

    queries: List[str] = Field(..., min_length=1)
    kg: str = ""
    max_iterations: int = Field(3, ge=1, le=10)
    assertion_threshold: float = Field(0.6, ge=0.0, le=1.0)
    surprise: bool = Field(
        False, description="是否计算贝叶斯惊奇度（只看断言 vs 看完整上下文）"
    )
    surprise_samples: int = Field(
        30, ge=1, le=30, description="惊奇度先验/后验**各**采样次数 n"
    )
    mechanism_retrieval: Optional[bool] = Field(
        None,
        description="是否在生成假说前做机制证据检索。不传时取 config/pipeline.yaml 的 "
                    "reasoning.mechanism_retrieval.enabled",
    )
    mechanism_retrieval_tool_calls: Optional[int] = Field(None, ge=3, le=20)
    mechanism_retrieval_web_search: Optional[bool] = Field(None)
    mechanism_retrieval_external: Optional[bool] = Field(None)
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
        20, ge=1, le=40, description="最大迭代轮次（默认 20）"
    )
    enable_web_search: bool = Field(
        True, description="是否启用通用联网检索（web_search）"
    )


class WebBaselineRequest(LLMSettings):
    queries: List[str] = Field(..., min_length=1)
    max_iterations: int = Field(20, ge=1, le=20,
                                description="最大迭代轮次（20 = Qwen-Agent 的每次运行 LLM 调用上限）")


class ComparisonRequest(LLMSettings):
    queries: List[str] = Field(..., min_length=1)
    kg: str = ""
    methods: List[str] = Field(
        default_factory=lambda: list(COMPARISON_DEFAULT_METHODS),
        description="要评测的方法名，取值须在 scripts/evaluate_comparison.py 的 "
                    "METHOD_ORDER 中（none/web/rag/hybrid/lightrag/binary/hyper）",
    )
    iterations: int = Field(3, ge=1, le=10, description="KG 推理最大迭代轮次")
    threshold: float = Field(0.6, ge=0.0, le=1.0, description="断言支持率达标阈值")
    top_k: int = Field(5, ge=1, le=50, description="向量检索条数")
    rag_source: str = Field("auto", description="向量检索语料来源：auto/summary/chunk")
    web_iterations: int = Field(8, ge=1, le=20)
    concurrency: int = Field(3, ge=1, le=10, description="逐问题并发数")
    mechanism_retrieval: bool = Field(
        True,
        description="KG 推理（binary/hyper）作答前先做一轮机制证据检索，用的是核验者那套工具。"
                    "开启后 KG 方法与联网基线同为开卷；关闭则退回闭合口径对照臂",
    )
    mechanism_retrieval_tool_calls: int = Field(8, ge=3, le=20)
    mechanism_retrieval_web_search: bool = Field(True)
    mechanism_retrieval_external: bool = Field(
        True, description="KG 方法作答前是否允许机制检索使用外部工具（文献/联网/外部图谱）"
    )
    surprise: bool = Field(
        False, description="是否额外计算贝叶斯惊奇度（只看断言 vs 看完整上下文）"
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

    @field_validator("methods")
    @classmethod
    def _validate_methods(cls, value: List[str]) -> List[str]:
        # 惰性导入：可选方法名的唯一来源是脚本，web 导入期不拉起 scripts/agent 依赖。
        from scripts.evaluate_comparison import METHOD_ORDER  # type: ignore

        unknown = [m for m in value if m not in METHOD_ORDER]
        if unknown:
            raise ValueError(f"未知的评测方法 {unknown}，可选：{list(METHOD_ORDER)}")
        return value


class QualityStatsRequest(BaseModel):
    """置信度/清晰度/相关性的分布统计 + 小提琴图。"""

    kg: str = ""
    kgs: List[str] = Field(
        default_factory=list,
        description="要**一起对比**的本地图谱（可多选）。给一个就是原来的单图模式；"
                    "给多个则按图谱分组作图：每个 指标 × 条目类型 一张图，"
                    "组标签就是图谱名（如 Q1…Q8）。留空则退回 kg。",
    )
    bins: int = Field(10, ge=5, le=20, description="质量分直方图分箱数")
    figures: bool = Field(True, description="是否生成小提琴图（SVG/PDF/PNG）")


class ConflictDedupRequest(LLMSettings):
    """事后冲突检测 + 重复性检测（同一份 KG 上一起跑）。"""

    kg: str = ""
    hyperedge_threshold: float = Field(
        0.5, ge=0.0, le=1.0,
        description="超边进入候选分组的实体重合度阈值",
    )
    use_llm: bool = Field(
        True, description="是否用 LLM 对候选组做等价/冲突判定（关掉则只做规则扫描）"
    )


class LlmVerifyRequest(LLMSettings):
    """LLM 抽样验证抽取准确性（论文表 5）。"""

    kg: str = ""
    sample: int = Field(10, ge=1, le=200, description="每类抽多少条（entity/binary/hyperedge）")
    seed: int = Field(42, ge=0)
    types: List[str] = Field(
        default_factory=lambda: ["entity", "binary", "hyperedge"],
        description="要抽验的条目类型",
    )
    concurrency: int = Field(3, ge=1, le=10)
    max_iterations: int = Field(DEFAULT_VERIFY_ITERATIONS, ge=1, le=40)
    web_search: bool = Field(DEFAULT_ENABLE_WEB_SEARCH,
                             description="外部核验是否启用通用联网检索")


class BaselineCompareRequest(LLMSettings):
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
    concurrency: int = Field(3, ge=1, le=10)
    max_iterations: int = Field(DEFAULT_VERIFY_ITERATIONS, ge=1, le=40)
    web_search: bool = Field(DEFAULT_ENABLE_WEB_SEARCH,
                             description="抽样验证是否启用通用联网检索")
