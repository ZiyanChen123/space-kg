"""lightrag_adapter.py — LightRAG 强基线的接入层。

LightRAG **不装进本项目的依赖**（requirements 里没有它，pip install 会连带拉一堆
版本敏感的包）。因此本模块模块级只 import 标准库：所有 lightrag 相关的 import 都
推迟到 :func:`import_lightrag`，缺依赖时抛出带安装说明的错误，测试用 stub 即可覆盖。

本模块只负责四处与评测口径相关的机械工作：

1. 把 ``config/.env`` 的接入点映射成 LightRAG 认识的环境变量，并构造实例
   （LLM 走 OpenAI 兼容口，嵌入走 ``EMBEDDING_*`` 那一套）；
2. 声明生成收尾的输出契约（与 ``scripts/evaluation/evaluate_comparison.py`` 其余方法同构）；
3. 把检索回来的分块按**图谱通路 / 向量通路**分类，喂表 6 的「依据来源」行；
4. 把 ``raw_data`` 渲染成轨迹审计要看的材料。

关于 ``source_type``（重要，与调研结论有出入）
------------------------------------------------
**下面的行号是 v1.5.8 的** —— 1.5.7 的行号不同，但两个版本的结论一致。

``operate.py`` 确实给分块打了 ``source_type ∈ {entity, relationship, vector}``
（1.5.8: :6514 / :6811 / :6963 / :5269），但它在到达调用方之前就被丢掉了：

- ``_merge_all_chunks``（1.5.8 operate.py:5824-5858）重建分块字典时只保留
  ``content`` / ``file_path`` / ``chunk_id``；
- ``convert_to_user_format``（1.5.8 utils.py:7700-7707）同样只保留
  ``reference_id`` / ``content`` / ``file_path`` / ``chunk_id``。

而 ``aquery_data`` / ``aquery_llm`` 返回的正是 ``convert_to_user_format`` 的产物，
所以 **raw_data 里没有 ``source_type``**。``chunk_tracking``（E/R/C）
只在 ``operate.py`` 打了一行日志，也没有进 raw_data。

这里按**可观测的等价信号**重建：某个分块的 id 出现在检索到的实体或关系的
``source_id`` 里 → 该分块由图谱通路背回来（internal）；否则只可能来自向量通路
（external）。上游哪天把 ``source_type`` 传出来，本模块优先用它
（:func:`classify_chunks`），重建逻辑自动退居备用 —— 所以**换 lightrag 版本不需要
改这里**，两条路都在。

重建口径的已知偏差：既被向量通路召回、又恰好是某条检索实体的出处的分块，
真实 ``source_type`` 是 ``vector``（``_merge_all_chunks`` 先把向量分块放进
去重集合），重建会判成 ``entity``。也就是说 **internal 是上界**。要精确区分
需要额外跑一次 ``naive`` 模式的 ``aquery_data`` 做差集，本适配层暂不做。
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# ----------------------------------------------------------------------
# 惰性导入
# ----------------------------------------------------------------------

#: 适配层**核对过**的 LightRAG 版本（``aquery_llm`` / ``aquery_data`` /
#: ``finalize_storages`` 都在这条线上）。
#:
#: ⚠️ **这不是硬门槛，删掉它也不影响运行。** 集群上实测 **lightrag-hku 1.5.7**
#: 就能跑通完整建索引流程（12 个 storage 正常初始化 / 落盘 / finalize），
#: 不需要为了跑起来去装 1.5.8 或换源码。两个版本 ``raw_data`` 的形状差异由
#: :func:`classify_chunks` 同时兼容（有 ``source_type`` 就用它，没有就按
#: ``source_id`` 重建）。
#:
#: 所以这个常量只做两件事：拼安装提示、给 :func:`version_warning` 当比对基准。
#: 之前它带头写着 "MIN"、"按这个版本编写"，读起来像硬要求 —— 实测并非如此，
#: 已在 :func:`version_warning` 里把不一致降级成一条提示。
MIN_LIGHTRAG_VERSION = "1.5.7"

LIGHTRAG_INSTALL_HINT = (
    "LightRAG 未安装（本项目的评测环境**故意**不装它，避免污染依赖）。\n"
    f"本适配层核对过的版本是 LightRAG v{MIN_LIGHTRAG_VERSION}。请用评测环境解释器单独装：\n"
    f"    <python> -m pip install lightrag-hku=={MIN_LIGHTRAG_VERSION}\n"
    "    # 从源码装也可以（把 <LightRAG 源码目录> 换成本地路径）\n"
    "    <python> -m pip install -e <LightRAG 源码目录>\n"
    '装完用 `python -c "import lightrag; print(lightrag.__version__)"` 自检。\n'
    "注意：1.5.x 线上其它版本一般也能跑（适配层对两种 raw_data 形状都兼容），"
    "版本不一致只会打一条提示，不会中断。"
)

#: 触发「缺 lightrag」判断的顶层包名。
LIGHTRAG_PACKAGE = "lightrag"


def _import_module(name: str):
    """``importlib.import_module`` 的间接层，测试里替换它就能模拟缺依赖。"""
    import importlib

    return importlib.import_module(name)


@dataclass
class LightRAGRuntime:
    """LightRAG 运行时需要的四个对象（集中在一处，缺失时才能报同一条错）。"""

    LightRAG: Any
    QueryParam: Any
    openai_complete_if_cache: Any
    openai_embed: Any
    EmbeddingFunc: Any


def import_lightrag() -> LightRAGRuntime:
    """惰性导入 LightRAG 运行时对象；缺依赖时抛出带安装说明的错误。

    调用前必须先把环境变量设好（见 :func:`configure_env`）：LightRAG 的
    ``LightRAG`` / ``QueryParam`` 都是 dataclass，像 ``MAX_ASYNC_LLM``、
    ``ENTITY_EXTRACTION_USE_JSON`` 这样的字段默认值是在**模块导入时**求值的，
    导入之后再改 ``os.environ`` 不会生效。
    """
    try:
        return LightRAGRuntime(
            LightRAG=_import_module(LIGHTRAG_PACKAGE).LightRAG,
            QueryParam=_import_module(LIGHTRAG_PACKAGE).QueryParam,
            openai_complete_if_cache=_import_module(
                f"{LIGHTRAG_PACKAGE}.llm.openai"
            ).openai_complete_if_cache,
            openai_embed=_import_module(f"{LIGHTRAG_PACKAGE}.llm.openai").openai_embed,
            EmbeddingFunc=_import_module(f"{LIGHTRAG_PACKAGE}.utils").EmbeddingFunc,
        )
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != LIGHTRAG_PACKAGE:
            raise
        raise ModuleNotFoundError(f"{LIGHTRAG_INSTALL_HINT}\n（原始错误: {exc}）") from exc


def lightrag_available() -> bool:
    """探测 lightrag 能不能导入（供 --dry-run 之类的检查用，不抛异常）。"""
    try:
        import_lightrag()
        return True
    except ModuleNotFoundError:
        return False


def installed_lightrag_version() -> Optional[str]:
    """装上来的 lightrag 版本；拿不到就返回 ``None``（不抛异常）。"""
    try:
        module = _import_module(LIGHTRAG_PACKAGE)
    except ModuleNotFoundError:
        return None
    version = getattr(module, "__version__", None)
    if version:
        return str(version)
    try:
        from importlib.metadata import version as _pkg_version

        return str(_pkg_version("lightrag-hku"))
    except Exception:  # noqa: BLE001 - 只是取版本号，取不到就拉倒
        return None


def version_warning() -> Optional[str]:
    """版本与核对过的版本不一致时给一条**非阻断**提示；一致或取不到时返回 ``None``。

    刻意不抛错：集群实测 1.5.7 就能把建索引流程跑完（12 个 storage 正常
    initialize / finalize），把版本差异升级成异常只会凭空挡住能跑的配置。
    真正会受影响的只有表 6 的「依据来源」列 —— 分块上有没有 ``source_type``
    会让 :func:`classify_chunks` 走不同分支。
    """
    installed = installed_lightrag_version()
    if not installed:
        return None
    if installed.split("+")[0] == MIN_LIGHTRAG_VERSION.split("+")[0]:
        return None
    return (
        f"LightRAG 版本为 {installed}，适配层核对过的是 {MIN_LIGHTRAG_VERSION}。"
        "两者 raw_data 的形状可能略有差异（主要是分块上带不带 source_type），"
        "classify_chunks() 对两种都兼容；若表 6 的「依据来源」列看起来反常，"
        "优先怀疑这里。"
    )


# ----------------------------------------------------------------------
# 配置：config/.env → LightRAG 的环境变量
# ----------------------------------------------------------------------

DEFAULT_WORKING_DIR = "data/processed/lightrag_index"
DEFAULT_EMBEDDING_DIM = 1024  # BAAI/bge-m3
DEFAULT_EMBEDDING_MAX_TOKENS = 8192
DEFAULT_LLM_MAX_ASYNC = 2  # 本地 Ollama 的保守默认，别打爆

#: LightRAG 给每次 LLM 调用套的**函数级**超时（``LLM_TIMEOUT``）。它自己的默认是
#: 240s，而实际生效的 worker 超时是它的 2 倍 —— 集群上就是 480s，于是
#: ``extract LLM func: Worker execution timeout after 480s`` 把块判失败
#: （实测 5 篇校准里就栽了 1 个块）。
#:
#: 240s 对本地 9B + P100 完全不够：本项目自己的流水线把 ``chunk_timeout`` 定到
#: 2400s 就是这个原因（关掉思考模式后单块通常几百秒，长的上千秒）。
#: 这里取 1800s（→ worker 3600s），既留足余量又不至于让真卡死的调用挂到天亮。
DEFAULT_LLM_TIMEOUT = 1800

#: 没配密钥时的占位串：OpenAI 客户端拒绝空 api_key，本地 Ollama/LM Studio 不校验。
#: 与 ``agent.llm_factory.LOCAL_PLACEHOLDER_KEY`` 同值，这里自带一份以免
#: 本模块在缺 dotenv 的环境里 import 失败。
_PLACEHOLDER_KEY = "local-no-key"


def _local_reasoning_effort(base_url: str) -> Optional[str]:
    """本地接入点才下发 ``reasoning_effort``，云端一律 None。

    与 :meth:`agent.llm_factory.LLMFactory._reasoning_effort` **同一套判定**，不另起口径：

    - ``base_url`` 必须和 ``LOCAL_BASE_URL`` 完全一致（换成云端/SiliconFlow 就返回 None，
      因为 ``reasoning_effort`` 是 Ollama 的扩展字段，云端服务端会拒收）；
    - 取值来自 ``agent.llm.local_reasoning_effort``，没配就按 ``"none"``。

    **为什么必须有这一手**：``qwen3.5:9b`` 是 thinking 模型，而 LightRAG 的
    ``openai_complete_if_cache`` 从不下发 ``reasoning_effort``，于是每次抽取都跑完整
    思考链 —— 与 kg-gen 当初慢 25× 是**同一个根因**，也正是 5 篇校准全部撞
    ``Worker execution timeout after 480s`` 的真因。建索引约 1731 次调用，不关会爬。
    """
    if not base_url:
        return None
    local = (os.getenv("LOCAL_BASE_URL") or "").rstrip("/")
    if not local or base_url.rstrip("/") != local:
        return None
    effort = None
    try:
        from .config import PipelineConfig

        effort = PipelineConfig().get_nested("agent.llm.local_reasoning_effort")
    except Exception:  # noqa: BLE001
        effort = None
    effort = "none" if effort is None else str(effort).strip()
    if not effort or effort.lower() == "default":
        return None
    return effort


@dataclass
class LightRAGConfig:
    """构造 LightRAG 实例所需的全部接入点。"""

    working_dir: str = DEFAULT_WORKING_DIR
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = ""
    llm_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_key: str = ""
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    embedding_max_tokens: int = DEFAULT_EMBEDDING_MAX_TOKENS
    llm_max_async: int = DEFAULT_LLM_MAX_ASYNC
    #: 每次 LLM 调用的函数级超时（秒）。LightRAG 实际生效的 worker 超时是它的 2 倍。
    llm_timeout: int = DEFAULT_LLM_TIMEOUT
    #: 本地 thinking 模型要关掉的推理强度（``extra_body={"reasoning_effort": ...}``）；
    #: 云端接入点为 ``None``（不下发，避免被服务端拒收）。见 :func:`_local_reasoning_effort`。
    llm_reasoning_effort: Optional[str] = None
    #: 生成时注入的「额外说明」槽（``rag_response`` 的第 6 条指令）。
    user_prompt: Optional[str] = None
    extra: Dict[str, str] = field(default_factory=dict)

    def resolved(self) -> Dict[str, Any]:
        """可打印的形态：密钥打码，供两个脚本在启动时对齐配置。

        ``user_prompt`` 是几百字的提示词，不属于「接入点」，日志里打出来只会淹没
        真正要看的两行，所以不在这里出现。
        """
        d = asdict(self)
        d.pop("extra", None)
        d.pop("user_prompt", None)
        for key in ("llm_api_key", "embedding_api_key"):
            value = d.get(key) or ""
            d[key] = f"{value[:6]}…{value[-4:]}" if len(value) > 12 else ("***" if value else "")
        return d

    @classmethod
    def from_env(
        cls,
        working_dir: str = DEFAULT_WORKING_DIR,
        endpoint: Optional[Any] = None,
        llm_max_async: int = DEFAULT_LLM_MAX_ASYNC,
        llm_timeout: Optional[int] = None,
        embedding_dim: Optional[int] = None,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_api_key: Optional[str] = None,
    ) -> "LightRAGConfig":
        """读 ``config/.env``；``endpoint``（界面上填的那三项）优先于 .env。

        ``endpoint`` 是 ``agent.llm_factory.LLMEndpoint``，允许整体为 None。
        导入 ``agent.llm_factory`` 同时会把 ``config/.env`` 载入 os.environ。
        """
        import agent.llm_factory as llm_factory  # noqa: F401 - 导入即 load_dotenv

        def pick(override: Optional[str], *env_names: str, default: str = "") -> str:
            if override:
                return override
            for name in env_names:
                value = os.getenv(name)
                if value:
                    return value
            return default

        _llm_base = pick(
            getattr(endpoint, "base_url", None),
            "LLM_BASE_URL",
            "LOCAL_BASE_URL",
            default=cls.llm_base_url,
        )

        return cls(
            working_dir=str(working_dir),
            llm_base_url=_llm_base,
            # 关掉本地 thinking 模型的隐藏推理（仅本地接入点下发）。
            llm_reasoning_effort=_local_reasoning_effort(_llm_base),
            # LOCAL_* 兜底：与 agent/llm_factory.py「LLM_* 优先、LOCAL_* 兜底」的口径一致。
            # 只写 LLM_MODEL 会踩坑：config/.env 里配的是 LOCAL_MODEL=qwen3.5:9b，
            # 于是 llm_model 拿到空串，LightRAG 建索引时拿空模型名去打本地 Ollama
            # （--dry-run 里 llm_model 显示为 ''，就是这个漏掉的兜底）。
            llm_model=pick(getattr(endpoint, "model", None), "LLM_MODEL", "LOCAL_MODEL"),
            llm_api_key=pick(
                getattr(endpoint, "api_key", None),
                "LLM_API_KEY",
                "LOCAL_API_KEY",
                default=_PLACEHOLDER_KEY,
            )
            or _PLACEHOLDER_KEY,
            embedding_base_url=pick(
                embedding_base_url, "EMBEDDING_BASE_URL", "SILICONFLOW_BASE_URL"
            ),
            embedding_model=pick(embedding_model, "EMBEDDING_MODEL", default=cls.embedding_model),
            embedding_api_key=pick(
                embedding_api_key,
                "EMBEDDING_API_KEY",
                "SILICONFLOW_API_KEY",
                default=_PLACEHOLDER_KEY,
            )
            or _PLACEHOLDER_KEY,
            embedding_dim=int(embedding_dim or os.getenv("EMBEDDING_DIM") or DEFAULT_EMBEDDING_DIM),
            llm_max_async=int(llm_max_async),
            llm_timeout=int(llm_timeout or os.getenv("LLM_TIMEOUT") or DEFAULT_LLM_TIMEOUT),
        )


def configure_env(cfg: LightRAGConfig) -> Dict[str, str]:
    """把 cfg 写进 ``os.environ``（LightRAG 只认这套名字）。

    必须在 :func:`import_lightrag` **之前**调用：dataclass 字段默认值是导入时求值的。
    显式传给构造函数的参数（``llm_model_max_async`` / ``entity_extraction_use_json``）
    是第二道保险，两边都设，先导入后构造也能拿到正确值。
    """
    env = {
        # LLM：OpenAI 兼容口。LLM_BINDING 决定用哪个适配器，openai 也能指本地 Ollama。
        "LLM_BINDING": "openai",
        "LLM_BINDING_HOST": cfg.llm_base_url,
        "LLM_BINDING_API_KEY": cfg.llm_api_key,
        "LLM_MODEL": cfg.llm_model,
        # 嵌入：与 .env 的 EMBEDDING_* 一致（bge-m3，dim=1024）。
        "EMBEDDING_BINDING": "openai",
        "EMBEDDING_BINDING_HOST": cfg.embedding_base_url,
        "EMBEDDING_BINDING_API_KEY": cfg.embedding_api_key,
        "EMBEDDING_MODEL": cfg.embedding_model,
        "EMBEDDING_DIM": str(cfg.embedding_dim),
        # 并发：默认 2，别把本地 Ollama 打爆。抽取/关键词/查询三个角色一起压。
        "MAX_ASYNC_LLM": str(cfg.llm_max_async),
        "EXTRACT_MAX_ASYNC_LLM": str(cfg.llm_max_async),
        "KEYWORD_MAX_ASYNC_LLM": str(cfg.llm_max_async),
        "QUERY_MAX_ASYNC_LLM": str(cfg.llm_max_async),
        # 超时：LightRAG 默认 240s（→ worker 480s），本地 9B 抽一个块经常要几百秒，
        # 实测会直接判 `Worker execution timeout after 480s` 把块丢掉。
        # 这里按项目自己的 chunk_timeout 量级抬到 1800s，四个角色都设。
        "LLM_TIMEOUT": str(cfg.llm_timeout),
        "EXTRACT_LLM_TIMEOUT": str(cfg.llm_timeout),
        "KEYWORD_LLM_TIMEOUT": str(cfg.llm_timeout),
        "QUERY_LLM_TIMEOUT": str(cfg.llm_timeout),
        # 嵌入是本地/云端的小模型，30s 够用，不动。
        # Qwen3 系的思考模式会吃光输出预算，抽取/关键词一律关掉
        # （binding_options.py:632-653 的警告）。
        "OLLAMA_LLM_THINK": "false",
        "EXTRACT_OLLAMA_LLM_THINK": "false",
        "KEYWORD_OLLAMA_LLM_THINK": "false",
        # JSON 抽取：解析链是「去 think 标签 + 去 code fence + json_repair」。
        "ENTITY_EXTRACTION_USE_JSON": "true",
        # 没配 rerank 模型时别让默认值把它打开（只会多一条告警）。
        "RERANK_BY_DEFAULT": "false",
    }
    os.environ.update(env)
    return env


def create_lightrag(cfg: LightRAGConfig, runtime: Optional[LightRAGRuntime] = None) -> Any:
    """构造 LightRAG 实例（**不**初始化存储）。

    调用方负责 ``await rag.initialize_storages()`` 和 —— 无论成败 ——
    ``await rag.finalize_storages()``：少了后者 KV/向量库不落盘
    （``JsonKVStorage.finalize`` 才 flush，见 lightrag.py:2163-2217）。
    """
    if runtime is None:
        configure_env(cfg)  # 必须在 import 之前
        runtime = import_lightrag()

    async def llm_model_func(
        prompt: str, system_prompt: Any = None, history_messages: Any = None, **kwargs: Any
    ) -> str:
        """LightRAG 以 (prompt, system_prompt, history_messages, **kwargs) 调用本函数。

        不能用 ``partial`` 预先绑定 ``model``：``openai_complete_if_cache`` 的第一个
        位置参数就是 ``model``，LightRAG 再按位置传 ``prompt`` 会让同一参数被传两次。
        """
        # 关掉本地 thinking 模型的隐藏推理：reasoning_effort 走 OpenAI SDK 的 extra_body
        # 透传给 Ollama。只在本地接入点下发（云端会拒收），判定见 _local_reasoning_effort。
        call_kwargs = dict(kwargs)
        if cfg.llm_reasoning_effort and "extra_body" not in call_kwargs:
            call_kwargs["extra_body"] = {"reasoning_effort": cfg.llm_reasoning_effort}
        return await runtime.openai_complete_if_cache(
            model=cfg.llm_model,
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            **call_kwargs,
        )

    embedding_func = runtime.EmbeddingFunc(
        embedding_dim=cfg.embedding_dim,
        max_token_size=cfg.embedding_max_tokens,
        model_name=cfg.embedding_model,
        # 用 .func 取回未被 EmbeddingFunc 包装的协程，避免二次包装
        # （openai_embed 自带 @wrap_embedding_func_with_attrs）。
        func=partial(
            runtime.openai_embed.func,
            model=cfg.embedding_model,
            base_url=cfg.embedding_base_url,
            api_key=cfg.embedding_api_key,
        ),
    )
    return runtime.LightRAG(
        working_dir=cfg.working_dir,
        llm_model_func=llm_model_func,
        llm_model_name=cfg.llm_model,
        llm_model_max_async=cfg.llm_max_async,
        embedding_func=embedding_func,
        # 显式传一遍：环境变量是导入时求值的，这里不依赖它。
        entity_extraction_use_json=True,
    )


# ----------------------------------------------------------------------
# 输出契约
# ----------------------------------------------------------------------

#: 追加到 ``_ANSWER_REQUIREMENTS`` 之后，作为 ``QueryParam.user_prompt``。
#: 它会被 rag_response 的第 6 条指令原样插入（prompt.py:380），因此优先级最高。
LIGHTRAG_ANSWER_SUFFIX = """Additional output rules for THIS run. They override instruction 4 and 5 above:

- The **very last line** of your reply must be exactly one JSON object on its own line,
  not inside a code block, with nothing after it.
- Put that JSON object AFTER the references section: the references section is no
  longer the last thing in your reply, the JSON line is.
- The JSON object must have exactly these three keys:
    "answer":     the same answer text you produced (string, Chinese),
    "entities":   the key entities you named (array of strings),
    "assertions": the structured assertions (array). Each element is either
        {"kind": "binary", "head": "head entity", "relation": "relation", "tail": "tail entity"}
      or
        {"kind": "hyperedge", "entities": ["e1", "e2", "e3"], "description": "higher-order relation"}
      A hyperedge covers three or more entities taking part in one process and is always one
      assertion, never a set of entity pairs.
- Emit no assertion you cannot read off the Context.
"""


def build_user_prompt(answer_requirements: str) -> str:
    """把评测脚本的输出要求与 LightRAG 特有的收尾规则拼成 ``user_prompt``。"""
    return f"{answer_requirements.strip()}\n\n{LIGHTRAG_ANSWER_SUFFIX.strip()}\n"


# ----------------------------------------------------------------------
# 依据来源：分块通路 → internal / external
# ----------------------------------------------------------------------

SOURCE_ENTITY = "entity"
SOURCE_RELATIONSHIP = "relationship"
SOURCE_VECTOR = "vector"
#: 图谱通路（本研究图谱侧）。
GRAPH_SOURCE_TYPES = (SOURCE_ENTITY, SOURCE_RELATIONSHIP)
#: 纯向量检索通路（外部文献侧）。
VECTOR_SOURCE_TYPES = (SOURCE_VECTOR,)

SIDE_INTERNAL = "internal"
SIDE_EXTERNAL = "external"
SIDE_NONE = "none"

#: 上游不同版本/别名写法。
_SOURCE_TYPE_ALIASES = {
    "relation": SOURCE_RELATIONSHIP,
    "relationship": SOURCE_RELATIONSHIP,
    "entity": SOURCE_ENTITY,
    "vector": SOURCE_VECTOR,
    "naive": SOURCE_VECTOR,
    "chunk": SOURCE_VECTOR,
}

#: LightRAG 把一串分块引用拼成一个字符串，分隔符是 constants.GRAPH_FIELD_SEP。
_SOURCE_ID_SEP = re.compile(r"<SEP>|[,;]")


def normalize_source_type(value: Any) -> str:
    """通路名归一化；认不出来就原样小写返回（由 :func:`chunk_source_side` 判 none）。"""
    text = str(value or "").strip().lower()
    return _SOURCE_TYPE_ALIASES.get(text, text)


def chunk_source_side(source_type: Any) -> str:
    """分块通路 → 表 6 的依据来源分类。

    - ``entity`` / ``relationship`` → ``internal``（图谱通路）
    - ``vector``                    → ``external``（纯向量通路）
    - 其它 / 空                     → ``none``
    """
    kind = normalize_source_type(source_type)
    if kind in GRAPH_SOURCE_TYPES:
        return SIDE_INTERNAL
    if kind in VECTOR_SOURCE_TYPES:
        return SIDE_EXTERNAL
    return SIDE_NONE


def split_source_ids(value: Any) -> List[str]:
    """拆开 LightRAG 的 ``source_id``（实体/关系背的书 = 分块 id 列表）。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        parts: Sequence[Any] = list(value)
    else:
        parts = _SOURCE_ID_SEP.split(str(value))
    return [str(p).strip() for p in parts if str(p).strip()]


def data_section(raw_data: Any) -> Dict[str, Any]:
    """取 ``aquery_data`` / ``aquery_llm`` 返回体里的 ``data`` 段。"""
    if not isinstance(raw_data, dict):
        return {}
    data = raw_data.get("data")
    return data if isinstance(data, dict) else {}


def graph_chunk_index(raw_data: Any) -> Dict[str, str]:
    """分块 id → 图谱通路名；来源是检索到的实体/关系的 ``source_id``。

    同一个分块既是实体出处又是关系出处时取 ``entity``：``_merge_all_chunks``
    的轮转顺序是 vector → entity → relation，先到先得，与它一致。
    """
    data = data_section(raw_data)
    out: Dict[str, str] = {}
    for entity in data.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        for chunk_id in split_source_ids(entity.get("source_id")):
            out.setdefault(chunk_id, SOURCE_ENTITY)
    for relation in data.get("relationships") or []:
        if not isinstance(relation, dict):
            continue
        for chunk_id in split_source_ids(relation.get("source_id")):
            out.setdefault(chunk_id, SOURCE_RELATIONSHIP)
    return out


def classify_chunks(raw_data: Any) -> List[Dict[str, Any]]:
    """检索到的每个分块 → ``{chunk_id, file_path, source_type, source}``。

    ``source`` 是表 6 的依据来源分类（internal / external / none）。
    上游若保留 ``source_type`` 就优先用它，否则按 ``source_id`` 重建（见模块文档）。
    """
    data = data_section(raw_data)
    graph = graph_chunk_index(raw_data)
    out: List[Dict[str, Any]] = []
    for chunk in data.get("chunks") or []:
        if not isinstance(chunk, dict):
            continue
        chunk_id = str(chunk.get("chunk_id") or "")
        declared = chunk.get("source_type")
        source_type = (
            normalize_source_type(declared) if declared else (graph.get(chunk_id) or SOURCE_VECTOR)
        )
        out.append(
            {
                "chunk_id": chunk_id,
                "file_path": str(chunk.get("file_path") or ""),
                "source_type": source_type,
                "source": chunk_source_side(source_type),
            }
        )
    return out


def source_counts_from_chunks(chunks: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """分块通路分类 → ``structural_stats`` 认的 source_counts。

    单位与其它方法**不同**：其它方法是「每条断言一个来源」，这里是
    「每个检索到的分块一个来源」。表 6 的百分比因此读作「检索回来的依据里
    有多少走图谱通路」，而不是断言级来源。
    """
    counts = {SIDE_INTERNAL: 0, SIDE_EXTERNAL: 0, SIDE_NONE: 0}
    for chunk in chunks:
        side = str(chunk.get("source") or SIDE_NONE)
        counts[side] = counts.get(side, 0) + 1
    return counts


# ----------------------------------------------------------------------
# raw_data → 审计材料
# ----------------------------------------------------------------------

MATERIAL_MAX_ENTITIES = 20
MATERIAL_MAX_RELATIONS = 12
MATERIAL_MAX_CHUNKS = 8
MATERIAL_CHUNK_CHARS = 1200


def to_graph_matches(raw_data: Any, limit: int = MATERIAL_MAX_RELATIONS) -> List[Dict[str, Any]]:
    """关系 → ``format_material(graph_matches=...)`` 的条目（图谱通路命中）。"""
    data = data_section(raw_data)
    out: List[Dict[str, Any]] = []
    for relation in (data.get("relationships") or [])[: max(0, int(limit))]:
        if not isinstance(relation, dict):
            continue
        out.append(
            {
                "head": str(relation.get("src_id") or ""),
                "relation": str(relation.get("keywords") or ""),
                "tail": str(relation.get("tgt_id") or ""),
                "evidence": str(relation.get("description") or "")[:160],
            }
        )
    return out


def to_entity_text(raw_data: Any, limit: int = MATERIAL_MAX_ENTITIES) -> str:
    """实体 → 审计材料里的 ``retrieved_text`` 段。"""
    data = data_section(raw_data)
    lines: List[str] = []
    for entity in (data.get("entities") or [])[: max(0, int(limit))]:
        if not isinstance(entity, dict):
            continue
        lines.append(
            f"- {entity.get('entity_name', '')} ({entity.get('entity_type', '')}): "
            f"{str(entity.get('description') or '')[:200]}"
            f"  | source: {entity.get('file_path', '')}"
        )
    return "\n".join(lines)


def to_passages(
    raw_data: Any, limit: int = MATERIAL_MAX_CHUNKS, chars: int = MATERIAL_CHUNK_CHARS
) -> str:
    """分块 → 审计材料里的 ``passages`` 段（与 collect_rag 同形：``[文件] 正文``）。"""
    data = data_section(raw_data)
    out: List[str] = []
    for chunk in (data.get("chunks") or [])[: max(0, int(limit))]:
        if not isinstance(chunk, dict):
            continue
        out.append(f"[{chunk.get('file_path', '')}] {str(chunk.get('content') or '')[:chars]}")
    return "\n\n".join(out)


def raw_data_summary(raw_data: Any) -> Dict[str, Any]:
    """给日志/记录留一份轻量计数，避免把整份 raw_data 塞进评测产物。"""
    data = data_section(raw_data)
    metadata = raw_data.get("metadata") if isinstance(raw_data, dict) else None
    return {
        "status": (raw_data or {}).get("status") if isinstance(raw_data, dict) else None,
        "n_entities": len(data.get("entities") or []),
        "n_relationships": len(data.get("relationships") or []),
        "n_chunks": len(data.get("chunks") or []),
        "n_references": len(data.get("references") or []),
        "query_mode": (metadata or {}).get("query_mode") if isinstance(metadata, dict) else None,
    }


# ----------------------------------------------------------------------
# 索引产物检查
# ----------------------------------------------------------------------

#: 索引落盘的标志物（NanoVectorDB + JsonKVStorage + NetworkX 的默认组合）。
INDEX_MARKERS = (
    "graph_chunk_entity_relation.graphml",
    "kv_store_text_chunks.json",
    "vdb_chunks.json",
)


def index_status(working_dir: str) -> Dict[str, Any]:
    """报告 working_dir 里能不能看出已建好的索引。

    只做**宽松**判断：不满足时给警告而不是硬报错 —— 换存储后端后文件名会变，
    真把查询挡在门外比漏判更糟。
    """
    path = Path(working_dir)
    if not path.is_dir():
        return {"ok": False, "reason": "目录不存在", "n_files": 0, "found": []}
    files = [p.name for p in path.iterdir() if p.is_file()]
    found = [m for m in INDEX_MARKERS if m in files]
    if not files:
        return {"ok": False, "reason": "目录为空", "n_files": 0, "found": []}
    if not found:
        return {
            "ok": True,
            "reason": f"未见标志文件（{len(files)} 个文件），按非默认后端处理",
            "n_files": len(files),
            "found": [],
        }
    return {"ok": True, "reason": "已找到标志文件", "n_files": len(files), "found": found}


__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_LLM_MAX_ASYNC",
    "DEFAULT_LLM_TIMEOUT",
    "DEFAULT_WORKING_DIR",
    "GRAPH_SOURCE_TYPES",
    "INDEX_MARKERS",
    "LIGHTRAG_ANSWER_SUFFIX",
    "LIGHTRAG_INSTALL_HINT",
    "LIGHTRAG_PACKAGE",
    "MIN_LIGHTRAG_VERSION",
    "installed_lightrag_version",
    "version_warning",
    "SIDE_EXTERNAL",
    "SIDE_INTERNAL",
    "SIDE_NONE",
    "SOURCE_ENTITY",
    "SOURCE_RELATIONSHIP",
    "SOURCE_VECTOR",
    "VECTOR_SOURCE_TYPES",
    "LightRAGConfig",
    "LightRAGRuntime",
    "build_user_prompt",
    "chunk_source_side",
    "classify_chunks",
    "configure_env",
    "create_lightrag",
    "data_section",
    "graph_chunk_index",
    "import_lightrag",
    "index_status",
    "lightrag_available",
    "normalize_source_type",
    "raw_data_summary",
    "source_counts_from_chunks",
    "split_source_ids",
    "to_entity_text",
    "to_graph_matches",
    "to_passages",
]
