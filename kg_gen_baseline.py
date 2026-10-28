#!/usr/bin/env python
"""kg-gen 基线适配脚本（论文 Table 7 的第三个对照方法）。

``kg-gen``（KGGen, arXiv:2502.09956）是一个"任意文本 → 知识图谱"的开源工具：
用 DSPy 做结构化输出、LiteLLM 做模型路由，产出 ``entities`` / ``edges`` /
``relations`` 三件套，并可选做语义聚类去重。

**它必须跑在单独的评测环境里**（依赖 dspy-ai / sentence-transformers，与本项目
的 langgraph_env 有版本冲突），所以本脚本与 :mod:`karma_baseline` 一样只依赖标准库
+ 本项目的 ``agent.data_types``，把 KGGen 的产物机械地翻译成项目统一的 KG 格式。

三处已知缺口，与 KARMA 一样在适配层显式标注、不伪装成实测值：

1. **没有实体类型体系** —— kg-gen 只给实体名，不给类型。全部实体落到兜底类别
   ``Other``，原始信息留在 ``properties.kggen_type = None``。所以它在 Table 7 的
   「本体标识符覆盖率」一列天然是 0%。
2. **没有节点级质量分** —— 不产出 confidence/clarity/relevance。三维分统一置
   占位值 0.5 且 ``has_* = False``，让 Table 7 记为 ``N/A（占位）`` 而不是把它
   当成"中等质量"算进均值。
3. **不支持超边** —— 只有二元三元组，``hyperedges`` 恒为空。

用法::

    # 单篇冒烟
    python kg_gen_baseline.py -i data/raw/md/10.1002_jcb.20229.md -l 1

    # 100 篇子集（与其他方法同一清单、同一 LLM 骨干）
    python kg_gen_baseline.py \\
        -i data/raw/md/ --file-list config/subset100.txt \\
        -o output/kggen_baseline/ \\
        --kg-global-path data/final/kg_global_KGGEN.json
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: 段落/分块原文缓存目录：与项目主流水线共用，ChunkStore 从这里回溯原文。
CHUNK_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

from agent.data_types import (  # noqa: E402
    get_source_entries,
    merge_into,
    set_source_entries,
    source_file_names,
)

try:
    from dotenv import load_dotenv

    ENV_PATH = PROJECT_ROOT / "config" / ".env"
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)
except ImportError:
    pass

#: kg-gen 的**源码目录**（不在本仓库里，评测机上单独放）。
DEFAULT_KG_GEN_SRC = Path(os.getenv("KG_GEN_SRC", str(Path.home() / "kg-gen-src" / "kg-gen-main")))

#: 每次 LLM 调用的超时（秒），透传给 dspy 的 ``LM(timeout=...)``。
#: dspy 自带的 read 超时只有 600s，本地 9B 抽一个块经常要十几分钟 → 整篇报
#: ``read timed out waiting for headers``。取 1800s，与 LightRAG / 本项目流水线
#: 的 chunk_timeout 一个量级。
DEFAULT_LLM_TIMEOUT = 1800.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("KGGen-Baseline")
for noisy in ["openai", "httpx", "httpcore", "urllib3", "litellm", "dspy", "sentence_transformers"]:
    logging.getLogger(noisy).setLevel(logging.WARNING)


def _import_kggen():
    """惰性导入 KGGen。路径没写进 sys.path 时给出可执行的提示。"""
    src = DEFAULT_KG_GEN_SRC
    if src.exists():
        pkg = src / "src"
        if pkg.exists() and str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
    try:
        # 先把 openai 完整导入再碰 kg_gen。kg-gen 0.4.0 的模块级 import 链
        # （kg_gen → steps → dspy/litellm → openai）踩到 openai 2.x 的已知问题：
        # openai/__init__ 执行到 `from . import types` 时，openai.types.batch 会回头
        # `from .._models import BaseModel`，而 openai._models 此刻只加载了一半，
        # 于是抛 "partially initialized module ... circular import"。
        # 这与 kg-gen 的逻辑无关，纯粹是导入顺序，先预热 openai 即可绕开。
        try:
            import openai  # noqa: F401
        except ImportError:
            pass
        from kg_gen import KGGen
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"导入 kg-gen 失败：{exc}\n"
            f"  期望源码目录: {src}\n"
            f"  这是一个**独立评测环境**的依赖（需要 dspy-ai / sentence-transformers），\n"
            f"  不要装进 langgraph_env。建环境：\n"
            f"      <python3.12> -m venv ~/kggen_env2\n"
            f"      ~/kggen_env2/bin/pip install --prefer-binary dspy-ai sentence-transformers ...\n"
            f"      ~/kggen_env2/bin/pip install --no-deps -e {src}\n"
        ) from exc
    return KGGen


def _raise_dspy_read_timeout(seconds: float) -> None:
    """让 kg-gen 内部构造的 ``dspy.LM`` 用我们指定的超时。

    **为什么需要这一手**：kg-gen 的 ``KGGen.init_model`` 自己 new ``dspy.LM(...)``，
    且没有把超时透出来；而 dspy 的 lm15 客户端默认 **read 超时只有 600s**
    （``dspy/_vendor/lm15/transports/_limits.py: DEFAULT_READ_TIMEOUT = 600.0``，
    硬编码、不走环境变量）。本地 9B + P100 抽一个块经常要十几分钟，首个字节之前
    就可能超 600s，于是整篇报
    ``LMTransportError: read timed out waiting for headers: no bytes for 600s``。
    实测这么跑 12 小时 5 篇全挂、0 成功。

    dspy 本身支持 ``dspy.LM(timeout=<秒>)``（lm15 的 ``timeouts_for()`` 会把它
    摊成 connect/read/write/pool），所以这里只包一层 ``__init__``：调用方没给
    ``timeout`` 时补上。**不改 kg-gen 源码** —— 它是我们要对照的第三方实现，
    改了就说不清比的是谁；补丁只在本进程内生效。
    """
    import dspy

    if getattr(dspy.LM, "_kg_timeout_patched", False):
        return
    original_init = dspy.LM.__init__

    def patched_init(self, *args, **kwargs):
        kwargs.setdefault("timeout", seconds)
        return original_init(self, *args, **kwargs)

    patched_init.__wrapped__ = original_init
    dspy.LM.__init__ = patched_init
    dspy.LM._kg_timeout_patched = True


def _disable_reasoning(effort: str = "none") -> None:
    """关掉 kg-gen 内部 dspy→Ollama 调用的 thinking，与主流水线（``agent/llm_factory.py``
    的 ``reasoning_effort: none``）对齐。

    **为什么必须做这步**：``qwen3.5:9b`` 是个 thinking 模型。主流水线调本地 Ollama 时下发
    ``extra_body={"reasoning_effort": "none"}`` 关掉隐藏推理；kg-gen 走 ``dspy→litellm→Ollama``，
    从不带这个参数，于是**每一次**实体/关系抽取调用都跑完整思考链。实测同一个简单问题，
    thinking 开 vs 关：``19.6s`` vs ``0.8s``，慢约 **25 倍**——kg-gen 每篇要发几十条调用，
    累积起来正是它比预想慢一个数量级的真正原因（paper 1 跑了 2h21m）。

    为什么这么 patch（踩过的坑都记在这里，免得下次又试错）：
      1. dspy 3.4.0 默认 ``engine='auto'`` → 走新 ``lm15`` 引擎，它有自己的 provider/HTTP 层，
         **不经过 litellm**，且 lm15 不会主动给 Ollama 模型下发 ``reasoning_effort`` → 思考照跑。
      2. 直接在 ``dspy.LM.__init__`` 里塞 ``reasoning_effort`` 也不行：lm15 的 reasoning 适配器
         （``adapters/types/reasoning.py``）只在签名带 Reasoning 字段且 ``lm.supports_reasoning``
         时才下发，而 Ollama 兼容口的 ``supports_reasoning=False``，直接被门控丢掉。
      3. 强制 ``engine='litellm'`` 绕过默认 auto→lm15，再在**真实 litellm 模块**上 patch
         ``completion``/``responses``（含异步）。关键：kg-gen 对 ``openai/`` 模型强制
         ``model_type="responses"``，litellm 引擎最终调的是 ``litellm.responses``
         （dspy litellm_engine.py:198），**不是** dspy.clients.lm 的 wrapper——之前在
         dspy.clients.lm 层 patch 收不到这条路径，所以 thinking 照跑。在 litellm 模块层 patch，
         chat 与 responses 两条路径都 100% 覆盖：
           - completion（chat）：同时给 ``allowed_openai_params`` 放行（否则 openai provider 拒收）；
           - responses：直接塞 ``reasoning={effort:none, summary:auto}``（Responses API 规范参数）。
         生产用 kg-gen 的 dspy.Predict(responses) 实测 ~1.9s（thinking 开 ~20s）。

    做法（全部在 wrapper 内 monkey-patch，不改 kg-gen 源码、不改 Ollama 模型定义）：
      (a) 给 ``dspy.LM.__init__`` 强制 ``engine='litellm'``（否则走 lm15，litellm 模块补丁够不到）；
      (b) 在真实 litellm 模块上 patch ``completion``/``responses``（含异步），注入
          ``reasoning_effort``（chat 路径配 ``allowed_openai_params`` 放行）或
          ``reasoning={effort:none}``（responses 路径）。
    """
    import dspy

    if getattr(dspy.LM, "_kg_reasoning_patched", False):
        return

    # (a) 强制经典 litellm 引擎（绕过默认 auto→lm15，lm15 不会给 Ollama 下发 reasoning_effort）
    original_init = dspy.LM.__init__

    def patched_init(self, *args, **kwargs):
        kwargs.setdefault("engine", "litellm")
        return original_init(self, *args, **kwargs)

    patched_init.__wrapped__ = original_init
    dspy.LM.__init__ = patched_init

    # (b) 最底层兜底：直接在真实 litellm 模块上 patch completion / responses（含异步）。
    #     关键：kg-gen 对 openai/ 模型强制 model_type="responses"，litellm 引擎最终调的是
    #     litellm.responses（dspy litellm_engine.py:198），而不是 dspy.clients.lm 的 wrapper；
    #     在 dspy.clients.lm 层 patch 收不到这条路径。在 litellm 模块层 patch，chat 与 responses
    #     两条路径都 100% 覆盖。
    #       - completion（chat）：同时给 allowed_openai_params 放行，否则 openai provider 拒收；
    #       - responses：直接塞 reasoning={effort:none, summary:auto}（Responses API 规范参数）。
    #     生产用 kg-gen 的 dspy.Predict(responses) 实测 ~1.9s（thinking 开 ~20s）。
    try:
        import litellm as _litellm_mod  # 生产里已被 kg_gen 加载；先 import openai 可避开循环依赖
    except Exception:  # noqa: BLE001
        from dspy.clients._litellm import get_litellm as _get_llm

        _litellm_mod = _get_llm(feature="LiteLLM engine")  # lazy proxy，setattr 会转发到真实模块

    import inspect as _inspect

    def _mk_litellm(orig, is_responses):
        if _inspect.iscoroutinefunction(orig):

            async def _w(*args, **kwargs):
                kwargs["reasoning_effort"] = effort
                if is_responses:
                    # 覆盖（不用 setdefault）：kg-gen 会把 reasoning=None 透传，setdefault 对 None 无效
                    kwargs["reasoning"] = {"effort": effort, "summary": "auto"}
                else:
                    kwargs.setdefault("allowed_openai_params", ["reasoning_effort"])
                return await orig(*args, **kwargs)
        else:

            def _w(*args, **kwargs):
                kwargs["reasoning_effort"] = effort
                if is_responses:
                    kwargs["reasoning"] = {"effort": effort, "summary": "auto"}
                else:
                    kwargs.setdefault("allowed_openai_params", ["reasoning_effort"])
                return orig(*args, **kwargs)

        _w.__wrapped__ = orig
        return _w

    for _name, _is_resp in (
        ("completion", False),
        ("responses", True),
        ("acompletion", False),
        ("aresponses", True),
    ):
        try:
            _orig = getattr(_litellm_mod, _name)
            setattr(_litellm_mod, _name, _mk_litellm(_orig, _is_resp))
        except Exception as _e:  # noqa: BLE001
            logger.warning("litellm.%s 补丁失败（已忽略）: %s", _name, _e)

    dspy.LM._kg_reasoning_patched = True


def get_llm_config() -> Dict[str, str]:
    """与 agent/llm_factory.py 同一套回落顺序：LLM_* 优先、LOCAL_* 兜底。"""
    from agent.llm_factory import LOCAL_PLACEHOLDER_KEY

    return {
        "api_key": (
            os.getenv("LLM_API_KEY") or os.getenv("LOCAL_API_KEY") or LOCAL_PLACEHOLDER_KEY
        ),
        # OpenAI 兼容口带 /v1 后缀；LiteLLM 的 ollama_chat 要的是裸 host:port。
        "base_url": (
            os.getenv("LLM_BASE_URL") or os.getenv("LOCAL_BASE_URL") or "http://localhost:11434/v1"
        ),
        "model": (os.getenv("LLM_MODEL") or os.getenv("LOCAL_MODEL") or "qwen3.5:9b"),
    }


def litellm_model_string(provider: str, model: str) -> str:
    """拼 LiteLLM 认的模型串（``{provider}/{model}``）。provider 已带前缀时不重复拼。"""
    if "/" in model:
        return model
    return f"{provider}/{model}"


def litellm_api_base(base_url: str, provider: str) -> str:
    """LiteLLM 的 api_base。

    ``ollama_chat`` 走的是 Ollama 原生 ``/api/chat``，base 必须是不带 ``/v1`` 的
    ``http://host:port``；OpenAI 兼容 provider 则要保留 ``/v1``。
    """
    base = (base_url or "").rstrip("/")
    if provider.startswith("ollama"):
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return base
    return base


def _source(source_file_name: Optional[str], chunk_ids=None) -> list:
    """来源标注：文档 + 分块下标（忠实度核验要用它回溯原文）。"""
    if not source_file_name:
        return []
    ids = sorted({int(i) for i in (chunk_ids or []) if isinstance(i, int) and i >= 0})
    return [{"file": source_file_name, "chunk_ids": ids}]


def write_text_chunks(stem: str, chunks: List[str], chunk_dir: Path, cache_suffix: str) -> Path:
    """把切好的分块原文写成项目约定的缓存（供 ChunkStore 读取）。

    文件名 ``{stem}_{suffix}_chunks.json``，suffix 用基线输出目录名；
    核验时显式传 ``--chunk-suffix`` 精确命中，别让 ChunkStore 去猜。
    """
    chunk_dir.mkdir(parents=True, exist_ok=True)
    path = chunk_dir / f"{stem}_{cache_suffix}_chunks.json"
    payload = {
        "source_file": f"{stem}.md",
        "cache_suffix": cache_suffix,
        "chunk_count": len(chunks),
        "chunks": [
            {"chunk_index": i, "text": t, "char_count": len(t), "origin": "kggen_chunk"}
            for i, t in enumerate(chunks)
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def generate_chunked(kg, text: str, chunk_size: Optional[int], **gen_kwargs):
    """逐块调用 ``kg.generate`` 并保留「实体/关系出自哪一块」。

    **为什么必须自己切块**：kg-gen 的 ``generate`` 内部先 ``chunk_text`` 再多线程
    ``_process``，最后把各块结果 ``update`` 进两个 set —— **块归属在返回前就丢了**，
    忠实度核验拿不到原文。

    **为什么这样改不改变产出**：切块用的是 kg-gen **自己的** ``chunk_text``（同一份
    实现），逐块调用时传 ``chunk_size=None``，内部就只跑一次 ``_process(chunk)``，
    与原来每个块的调用**逐字等价**；去重档位沿用调用方的（本实验为 none）。
    所以 prompt、块文本、温度都与原跑一致，产出应当可复现。

    返回 ``(Graph, chunks, 实体小写名 → [块号], 关系三元组小写 → [块号])``。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from kg_gen.models import Graph
    from kg_gen.utils.chunk_text import chunk_text

    chunks = chunk_text(text, chunk_size) if chunk_size else [text]
    todo = [(i, c) for i, c in enumerate(chunks) if str(c or "").strip()]

    entities: set = set()
    relations: set = set()
    ent_src: Dict[str, set] = {}
    rel_src: Dict[tuple, set] = {}

    def _one(idx: int, chunk: str):
        return idx, kg.generate(input_data=chunk, chunk_size=None, **gen_kwargs)

    with ThreadPoolExecutor() as ex:
        futures = [ex.submit(_one, i, c) for i, c in todo]
        for fut in as_completed(futures):
            idx, g = fut.result()
            for name in getattr(g, "entities", None) or set():
                name = str(name).strip()
                if not name:
                    continue
                entities.add(name)
                ent_src.setdefault(name.lower(), set()).add(idx)
            for rel in getattr(g, "relations", None) or set():
                if len(rel) < 3:
                    continue
                key = (str(rel[0]).strip(), str(rel[1]).strip(), str(rel[2]).strip())
                if not all(key):
                    continue
                relations.add(key)
                rel_src.setdefault(tuple(x.lower() for x in key), set()).add(idx)

    graph = Graph(entities=entities, relations=relations, edges={r[1] for r in relations})
    return graph, chunks, ent_src, rel_src


#: kg-gen 没有类型体系：只给实体名。全部落到兜底类别，原始信息另存。
KG_GEN_ENTITY_TYPE = "Other"


def _placeholder_quality(source: str) -> Dict[str, Any]:
    """kg-gen 不产出三维质量分 —— 用占位值 + ``has_* = False`` 明示「未测」。

    Table 7 的 ``_placeholder_mask`` 正是靠 ``has_*`` 把这类值判为 ``N/A（占位）``；
    若这里写 ``True``，0.5 会被当成真实的"中等"分算进均值。
    """
    return {
        "confidence": 0.5,
        "clarity": 0.5,
        "relevance": 0.5,
        "source": source,
        "has_confidence": False,
        "has_clarity": False,
        "has_relevance": False,
        "is_complete": False,
    }


def _node_id(name: str) -> str:
    return hashlib.md5(name.strip().lower().encode("utf-8")).hexdigest()[:12]


def _rel_id(head: str, relation: str, tail: str) -> str:
    key = f"{head.strip().lower()}|{relation.strip().lower()}|{tail.strip().lower()}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:16]


def kggen_to_kg(
    graph,
    source_file: str,
    ent_src: Optional[Dict[str, set]] = None,
    rel_src: Optional[Dict[tuple, set]] = None,
    chunks: Optional[List[str]] = None,
    chunk_dir: Optional[Path] = None,
    cache_suffix: str = "kggen_baseline",
) -> Dict[str, Any]:
    """把 KGGen 的 ``Graph`` 翻译成项目统一的 KG 结构（含分块溯源）。"""
    source_file_name = Path(source_file).name
    ent_src = ent_src or {}
    rel_src = rel_src or {}

    if chunk_dir is not None and chunks:
        try:
            write_text_chunks(Path(source_file).stem, chunks, chunk_dir, cache_suffix)
        except Exception as e:  # 溯源失败不阻断建图，但必须喊出来
            logger.warning(f"  分块缓存写入失败（该篇无法做忠实度核验）: {e}")

    relations = list(getattr(graph, "relations", set()) or [])
    entities = set(getattr(graph, "entities", set()) or [])
    # 关系端点必须也是实体（KGGen 自己也做这步兜底，这里再保一次）
    for rel in relations:
        if len(rel) >= 3:
            entities.add(rel[0])
            entities.add(rel[2])

    # 只保留能构成合法实体的名字
    entities = {str(e).strip() for e in entities if str(e or "").strip()}

    # 端点大小写不一时以图中出现的形式为准（排序保证可复现）
    by_lower: Dict[str, str] = {}
    for name in sorted(entities):
        by_lower.setdefault(name.lower(), name)

    knowledge_nodes: List[Dict[str, Any]] = []
    seen_ids = set()
    for name in sorted(entities):
        node_id = _node_id(name)
        if node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        knowledge_nodes.append(
            {
                "id": node_id,
                "name": name,
                "type": KG_GEN_ENTITY_TYPE,
                "description": "",
                # kg-gen 不做本体映射 —— Table 7 的「本体标识符覆盖率」因此是 0%
                "normalized_id": "N/A",
                "normalized_name": "",
                "quality": _placeholder_quality("KGGen"),
                "evidence_sentence": "",
                "source_files": _source(source_file_name, ent_src.get(name.lower(), set())),
                "original_names": [],
                "properties": {
                    "baseline": "KGGen",
                    # 保留原样：kg-gen 根本没有类型字段，写 None 比编一个更诚实
                    "kggen_type": None,
                },
                "corrected": False,
                "correction_attempts": 0,
            }
        )

    binary_relations: List[Dict[str, Any]] = []
    seen_rel_keys = set()
    for rel in relations:
        if len(rel) < 3:
            continue
        head, relation, tail = (str(rel[0]).strip(), str(rel[1]).strip(), str(rel[2]).strip())
        if not (head and relation and tail):
            continue
        key = (head.lower(), relation.lower(), tail.lower())
        if key in seen_rel_keys:
            continue
        seen_rel_keys.add(key)
        rel_chunks = rel_src.get(key, set())

        binary_relations.append(
            {
                "id": _rel_id(head, relation, tail),
                "head": by_lower.get(head.lower(), head),
                "relation": relation,
                "tail": by_lower.get(tail.lower(), tail),
                "confidence": 0.5,
                "clarity": 0.5,
                "relevance": 0.5,
                "source": "KGGen",
                "evidence_sentence": "",
                "head_type": KG_GEN_ENTITY_TYPE,
                "tail_type": KG_GEN_ENTITY_TYPE,
                "properties": {"baseline": "KGGen"},
                "type": "binary",
                "has_confidence": False,
                "has_clarity": False,
                "has_relevance": False,
                "is_complete": False,
                "source_files": _source(source_file_name, rel_chunks),
                "corrected": False,
                "correction_attempts": 0,
                "deleted": False,
            }
        )

    entity_clusters = getattr(graph, "entity_clusters", None) or {}
    edge_clusters = getattr(graph, "edge_clusters", None) or {}

    return {
        "source_file": source_file_name,
        "metadata": {
            "baseline": "KGGen",
            "mode": "kggen",
            "original_input": str(source_file),
            "n_entity_clusters": len(entity_clusters),
            "n_edge_clusters": len(edge_clusters),
            "edge_labels": len(getattr(graph, "edges", set()) or []),
            # 分块缓存后缀：核验忠实度时要用它精确挑分块文件，不写就得靠猜。
            "cache_suffix": cache_suffix,
        },
        "knowledge_nodes": knowledge_nodes,
        "binary_relations": binary_relations,
        "hyperedges": [],
        "statistics": {
            "total_entities": len(knowledge_nodes),
            "total_binary_relations": len(binary_relations),
            "total_hyperedges": 0,
            "processing_time_seconds": 0.0,
            "mode": "kggen_baseline",
            "iteration_count": 1,
        },
        "agent_log": [],
    }


def merge_to_global(global_kg: Dict, paper_result: Dict) -> Dict:
    """与 karma_baseline.merge_to_global 同一套：按 id 并入实体、按三元组去重关系。"""
    existing_ids = {e.get("id"): i for i, e in enumerate(global_kg.get("knowledge_nodes", []))}
    for e in paper_result.get("knowledge_nodes", []):
        eid = e.get("id")
        if eid and eid in existing_ids:
            idx = existing_ids[eid]
            merge_into(global_kg["knowledge_nodes"][idx], e)
        else:
            set_source_entries(e, get_source_entries(e))
            global_kg["knowledge_nodes"].append(e)
            if eid:
                existing_ids[eid] = len(global_kg["knowledge_nodes"]) - 1

    binary_keys = {
        (b.get("head", "").lower(), b.get("relation", "").lower(), b.get("tail", "").lower())
        for b in global_kg.get("binary_relations", [])
    }
    for b in paper_result.get("binary_relations", []):
        key = (b.get("head", "").lower(), b.get("relation", "").lower(), b.get("tail", "").lower())
        if key not in binary_keys:
            global_kg["binary_relations"].append(b)
            binary_keys.add(key)
    return global_kg


def _resolve_files(
    input_path: Path, pattern: str, file_list: Optional[str], limit: int
) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    available = {p.name: p for p in input_path.glob(pattern)}
    if file_list:
        # 显式清单优先：基线必须跑在与其他方法同一个子集上才可比。
        requested = [
            line.strip()
            for line in Path(file_list).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        files = [available[name] for name in requested if name in available]
        missing = [name for name in requested if name not in available]
        if missing:
            logger.warning(f"清单里有 {len(missing)} 篇在 {input_path} 找不到（例：{missing[:3]}）")
        logger.info(f"按清单 {file_list} 取 {len(files)} 篇")
    else:
        files = sorted(available.values())
    return files[:limit] if limit > 0 else files


def run_baseline(
    input_path: Path,
    output_dir: Path,
    kg_global_path: Path,
    limit: int = 0,
    pattern: str = "*.md",
    force: bool = False,
    file_list: Optional[str] = None,
    chunk_size: Optional[int] = None,
    provider: str = "openai",
    dedup: str = "none",
    model_override: Optional[str] = None,
    api_base_override: Optional[str] = None,
    max_tokens: int = 16000,
    llm_timeout: float = DEFAULT_LLM_TIMEOUT,
) -> int:
    try:
        KGGen = _import_kggen()
    except ImportError as exc:
        logger.error(str(exc))
        return 1

    # 必须在 KGGen(...) 之前打补丁：它会在这个构造函数里 new dspy.LM。
    _raise_dspy_read_timeout(llm_timeout)
    # 关掉 qwen3.5 的 thinking（否则每个抽取调用都跑完整推理链，慢约 25 倍）。
    _disable_reasoning()

    llm = get_llm_config()
    model = litellm_model_string(provider, model_override or llm["model"])
    api_base = api_base_override or litellm_api_base(llm["base_url"], provider)

    logger.info("=" * 60)
    logger.info("kg-gen Baseline Runner (KGGen-Aligned)")
    logger.info("=" * 60)
    logger.info(f"  kg-gen src  : {DEFAULT_KG_GEN_SRC}")
    logger.info(f"  LLM model   : {model}")
    logger.info(f"  LLM api_base: {api_base}")
    logger.info(f"  chunk_size  : {chunk_size or '(kg-gen 默认，不切块)'}")
    logger.info(f"  dedup       : {dedup}")
    logger.info(f"  LLM 超时    : {llm_timeout:g}s（dspy 默认只有 600s，本地模型不够）")
    logger.info(f"  Input       : {input_path}")
    logger.info(f"  Output      : {output_dir}")
    logger.info(f"  Global KG   : {kg_global_path}")
    logger.info("=" * 60)

    from kg_gen.steps._3_deduplicate import DeduplicateMethod  # noqa: E402

    dedup_map = {
        "none": None,
        "semhash": DeduplicateMethod.SEMHASH,
        "lm_based": DeduplicateMethod.LM_BASED,
        "full": DeduplicateMethod.FULL,
    }
    dedup_method = dedup_map[dedup]

    try:
        kg = KGGen(
            model=model,
            temperature=0.0,
            api_key=llm["api_key"],
            api_base=api_base,
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(f"KGGen 初始化失败: {exc}")
        return 1

    files = _resolve_files(input_path, pattern, file_list, limit)
    if not files:
        logger.error(f"没有找到匹配的文件: {input_path} / {pattern}")
        return 1
    logger.info(f"找到 {len(files)} 篇文献")

    output_dir.mkdir(parents=True, exist_ok=True)
    kg_global_path.parent.mkdir(parents=True, exist_ok=True)

    if kg_global_path.exists() and not force:
        try:
            with open(kg_global_path, "r", encoding="utf-8") as f:
                global_kg = json.load(f)
            logger.info(f"加载已有全局 KG: {len(global_kg.get('knowledge_nodes', []))} 个实体")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"加载全局 KG 失败: {exc}, 重新开始")
            global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}
    else:
        global_kg = {"knowledge_nodes": [], "binary_relations": [], "hyperedges": []}

    # 与 karma_baseline 对齐：单篇结果写成 data/final/<篇名>_<后缀>_kg.json，
    # 断点也以它为准（而不是只看全局图里登记过的篇目）。
    cache_dir = kg_global_path.parent
    cache_suffix = output_dir.name  # 例如 kggen_baseline
    cache_dir.mkdir(parents=True, exist_ok=True)
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)

    processed = set()
    for node in global_kg.get("knowledge_nodes", []):
        for sf in source_file_names(node):
            if sf:
                processed.add(sf)
    processed |= {
        p.name[: -len(f"_{cache_suffix}_kg.json")]
        for p in cache_dir.glob(f"*_{cache_suffix}_kg.json")
    }
    logger.info(f"已处理 {len(processed)} 篇文献")

    global_kg.setdefault("metadata", {})["cache_suffix"] = cache_suffix

    success = failed = 0
    t_batch = time.time()

    for i, fp in enumerate(files, 1):
        if not force and (fp.stem in processed or fp.name in processed):
            logger.info(f"[{i}/{len(files)}] {fp.name} 已处理，跳过")
            continue

        logger.info(f"[{i}/{len(files)}] 处理: {fp.name}")
        t0 = time.time()
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
            gen_kwargs: Dict[str, Any] = {
                "context": "space biology knowledge extraction",
                "deduplication_method": dedup_method,
            }
            # 逐块生成（内部复用 kg-gen 自己的 chunk_text）：
            # 与原来「generate(整篇, chunk_size=3000)」对每个块的 LLM 调用逐字等价，
            # 但能拿到实体/关系的分块归属，忠实度核验才有原文可回溯。
            graph, chunks, ent_src, rel_src = generate_chunked(kg, text, chunk_size, **gen_kwargs)

            paper_result = kggen_to_kg(
                graph,
                str(fp),
                ent_src=ent_src,
                rel_src=rel_src,
                chunks=chunks,
                chunk_dir=CHUNK_DIR,
                cache_suffix=cache_suffix,
            )
            elapsed = time.time() - t0
            paper_result["statistics"]["processing_time_seconds"] = round(elapsed, 1)

            out_file = cache_dir / f"{fp.stem}_{cache_suffix}_kg.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(paper_result, f, ensure_ascii=False, indent=2)

            global_kg = merge_to_global(global_kg, paper_result)
            tmp = kg_global_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(global_kg, f, ensure_ascii=False, indent=2)
            os.replace(tmp, kg_global_path)

            s = paper_result["statistics"]
            logger.info(
                f"  OK entities={s['total_entities']}, "
                f"binary={s['total_binary_relations']}, hyper=0 (kg-gen N/A), "
                f"time={elapsed:.1f}s"
            )
            success += 1
        except Exception as exc:  # noqa: BLE001
            elapsed = time.time() - t0
            logger.error(f"  失败: {type(exc).__name__}: {exc}（耗时 {elapsed:.1f}s）")
            import traceback

            traceback.print_exc()
            failed += 1
            continue

    logger.info("=" * 60)
    logger.info(f"完成: 成功={success}, 失败={failed}, 耗时={time.time() - t_batch:.1f}s")
    logger.info(f"全局 KG: {kg_global_path}")
    logger.info(f"  - 实体: {len(global_kg['knowledge_nodes'])}")
    logger.info(f"  - 二元关系: {len(global_kg['binary_relations'])}")
    logger.info("  - 超边: 0 (kg-gen 不支持)")
    logger.info("=" * 60)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="kg-gen baseline runner")
    p.add_argument("--input", "-i", default="data/raw/md/")
    p.add_argument("--output", "-o", default="output/kggen_baseline/")
    p.add_argument(
        "--kg-global-path", dest="kg_global_path", default="data/final/kg_global_KGGEN.json"
    )
    p.add_argument("--limit", "-l", type=int, default=0)
    p.add_argument("--pattern", "-p", default="*.md")
    p.add_argument(
        "--file-list",
        default=None,
        help="显式文件清单（每行一个文件名），例如 config/subset100.txt",
    )
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="kg-gen 的切块长度（字符）。不传则整篇一次性提交 —— "
        "整篇可能超出上下文，100 篇实验建议给 3000，与其他方法的分块一致",
    )
    p.add_argument(
        "--provider",
        default="openai",
        help="LiteLLM provider 前缀。默认 openai —— 我们的 Ollama 实例本身就"
        "暴露 OpenAI 兼容口（/v1/chat/completions），主流水线走的也是这条路；"
        "实测 ollama_chat 前缀在本集群上会被 dspy 的客户端打成 404",
    )
    p.add_argument("--model", default=None, help="覆盖模型名（默认取 .env 的 LLM_/LOCAL_MODEL）")
    p.add_argument("--api-base", default=None, help="覆盖 api_base（默认由 .env 推导）")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=16000,
        help="kg-gen 自己的默认值；它要求 gpt-5 家族 >=16000",
    )
    p.add_argument(
        "--llm-timeout",
        type=float,
        default=DEFAULT_LLM_TIMEOUT,
        help=f"每次 LLM 调用的超时秒数（默认 {DEFAULT_LLM_TIMEOUT:g}）。"
        f"dspy 自带的 read 超时只有 600s，本地 9B 抽一个块常要十几分钟，"
        f"不改就会整篇报 `read timed out waiting for headers`",
    )
    p.add_argument(
        "--dedup",
        choices=["none", "semhash", "lm_based", "full"],
        default="none",
        help="kg-gen 的原生去重档位。semhash/lm_based/full 需要 "
        "sentence-transformers 能拉到嵌入模型，离线环境会失败",
    )
    args = p.parse_args()

    input_path = (PROJECT_ROOT / args.input).resolve()
    output_dir = (PROJECT_ROOT / args.output).resolve()
    kg_global_path = (PROJECT_ROOT / args.kg_global_path).resolve()

    if not input_path.exists():
        logger.error(f"输入路径不存在: {input_path}")
        return 1

    return run_baseline(
        input_path=input_path,
        output_dir=output_dir,
        kg_global_path=kg_global_path,
        limit=args.limit,
        pattern=args.pattern,
        force=args.force,
        file_list=args.file_list,
        chunk_size=args.chunk_size,
        provider=args.provider,
        dedup=args.dedup,
        model_override=args.model,
        api_base_override=args.api_base,
        max_tokens=args.max_tokens,
        llm_timeout=args.llm_timeout,
    )


if __name__ == "__main__":
    sys.exit(main())
