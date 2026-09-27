"""
agent.validation — 外部知识库断言核验

对外暴露：

- :class:`Assertion` / :func:`assertions_from_hypothesis` —— 断言的统一表示
- :class:`ExternalAssertionVerifier` —— ReAct 外部核验智能体（逐条断言判定是否获得外部支持）
- :class:`ExternalEvidenceTools` —— 外部知识库工具集
- :mod:`agent.validation.sources` —— 各外部数据源适配器

设计原则见 ``external_verifier.py`` 顶部说明：不改动原始 KG、结果可复现、
核验结论建立在可追溯的外部证据上。超边整体作为一条断言核验，不拆对。
"""

from .assertion import (
    Assertion,
    KIND_BINARY,
    KIND_HYPEREDGE,
    assertions_from_hypothesis,
    normalize_sequence,
    parse_assertions,
)
from .bayesian_surprise import (
    BayesianSurpriseScorer,
    BetaBelief,
    SurpriseResult,
    belief_from_samples,
    beta_kl,
    delta_max,
    novelty_quadrant,
)
from .client import ExternalKGClient, get_shared_client
from .external_tools import ExternalEvidenceTools, build_external_tools, infer_kind
from .external_verifier import (
    AssertionVerification,
    ExternalAssertionVerifier,
    EXTRACTION_SYSTEM_PROMPT,
    JUDGMENT_SUPPORTED,
    JUDGMENT_UNSUPPORTED,
    MODE_EXTRACTION,
    MODE_SUPPORT,
    SUPPORT_SYSTEM_PROMPT,
)
from .sources import (
    BaseSource,
    BioPortalSource,
    DGIdbSource,
    EuropePMCSource,
    HetionetSource,
    MonarchSource,
    OpenTargetsSource,
    ResolvedEntity,
    SPOKESource,
    STRINGSource,
    build_default_sources,
)

__all__ = [
    "Assertion",
    "KIND_BINARY",
    "KIND_HYPEREDGE",
    "assertions_from_hypothesis",
    "parse_assertions",
    "normalize_sequence",
    "BayesianSurpriseScorer",
    "BetaBelief",
    "SurpriseResult",
    "belief_from_samples",
    "beta_kl",
    "delta_max",
    "novelty_quadrant",
    "ExternalAssertionVerifier",
    "AssertionVerification",
    "SUPPORT_SYSTEM_PROMPT",
    "EXTRACTION_SYSTEM_PROMPT",
    "MODE_SUPPORT",
    "MODE_EXTRACTION",
    "JUDGMENT_SUPPORTED",
    "JUDGMENT_UNSUPPORTED",
    "ExternalEvidenceTools",
    "build_external_tools",
    "infer_kind",
    "ExternalKGClient",
    "get_shared_client",
    "BaseSource",
    "BioPortalSource",
    "OpenTargetsSource",
    "DGIdbSource",
    "STRINGSource",
    "EuropePMCSource",
    "HetionetSource",
    "SPOKESource",
    "MonarchSource",
    "ResolvedEntity",
    "build_default_sources",
]
