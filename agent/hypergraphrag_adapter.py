"""hypergraphrag_adapter.py — HyperGraphRAG（NeurIPS 2025）基线的接入层。

上游仓库：https://github.com/LHRLAB/HyperGraphRAG（本地克隆在集群 ``~/HyperGraphRAG``）。

与 LightRAG 适配层（``agent/lightrag_adapter.py``）的分工完全一致：本模块只做
「接入点映射 + 检索结果解析 + 审计材料渲染」三件事，生成与审计沿用本项目统一的
``_generate`` / ``TrajectoryAuditor``，以保证表 6 各方法在同一口径下比较。

上游的一处本地改动（见 ``cluster_ops/patch_hgrag_lazy_imports.py``）：把
``torch`` / ``transformers`` / ``ollama`` / ``aioboto3`` 四个模块级导入降级为
惰性导入 —— 我们只用自定义 ``llm_model_func`` + ``embedding_func``，不需要本地
推理栈；不降级则整个包在没装 torch 的环境里无法 import。

检索口径：``mode='hybrid'``（实体关键词 + 超边关键词两路，均为图谱通路），
``only_need_context=True`` 只取上下文、不取上游的生成结果 —— 生成由本项目统一
完成，避免"上游 prompt 不同"成为方法差异的一部分。
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: 索引默认目录（与 LightRAG 的 data/processed/lightrag_index 并列）
DEFAULT_WORKING_DIR = "data/processed/hypergraphrag_index"

INSTALL_HINT = (
    "HyperGraphRAG 不在本项目依赖里。集群上已克隆到 ~/HyperGraphRAG，并用独立环境 "
    "~/miniconda3/envs/hgrag_env 安装最小依赖（numpy/networkx/tiktoken/openai/tenacity/"
    "aiohttp/tqdm/xxhash/jsonlines/nano-vectordb）。需要时把它加入 PYTHONPATH：\n"
    "  export PYTHONPATH=$HOME/HyperGraphRAG:$PYTHONPATH\n"
    "  conda activate hgrag_env"
)

#: 上下文分节的正则（上游 operate._build_query_context 的返回格式是固定的）
SECTION_RE = re.compile(r"-----(\w+)-----\s*```csv\n(.*?)```", re.S)


class HyperGraphRAGUnavailable(RuntimeError):
    pass


def import_hypergraphrag():
    """惰性导入上游包，缺依赖时给出可执行的安装提示。"""
    try:
        from hypergraphrag import HyperGraphRAG as _RAG  # type: ignore
        from hypergraphrag import QueryParam as _QueryParam  # type: ignore
    except Exception as e:  # pragma: no cover - 取决于运行环境
        raise HyperGraphRAGUnavailable(
            f"无法导入 hypergraphrag：{type(e).__name__}: {e}\n{INSTALL_HINT}"
        ) from e
    return _RAG, _QueryParam


def _embedding_func_cls():
    from hypergraphrag.utils import EmbeddingFunc  # type: ignore

    return EmbeddingFunc


@dataclass
class HyperGraphRAGConfig:
    working_dir: str = DEFAULT_WORKING_DIR
    mode: str = "hybrid"
    #: 检索预算沿用上游默认（top_k=60），不套用本项目的 --top-k
    top_k: int = 60
    # LLM（OpenAI 兼容）
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_max_async: int = 2
    llm_temperature: float = 0.0
    #: 单次生成上限。上游提取提示没有长度约束，9B 在 P100 上会退化成"一路生成到
    #: 上下文上限"（实测单个 chunk 生成 2000+ token 仍不停止），必须封顶。
    llm_max_tokens: int = 6000
    #: 上游用 <|COMPLETE|> 标记一条记录结束；作为 stop 序列可以提前截断。
    llm_stop: tuple = ("<|COMPLETE|>",)
    # embedding（OpenAI 兼容，BGE-M3 = 1024 维）
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_max_async: int = 8
    # 分块（上游默认 1200/100，与 LightRAG 一致，便于两基线对齐）
    chunk_token_size: int = 1200
    chunk_overlap_token_size: int = 100
    enable_llm_cache: bool = True
    #: gleaning 轮数：上游默认 2。本地 9B 每轮都可能跑到输出上限，
    #: 评测里降到 0（在论文中注明），换取可接受的建索引时间。
    gleaning: int = 0
    #: 实体类型体系。上游默认是通用类型（organization/person/geo/...），
    #: 与本项目 12 类生物医学类型不可比，因此显式传入同一套类型。
    entity_types: tuple = (
        "DISEASE", "PHENOTYPE", "ANATOMY", "CELL", "ORGANISM", "GENE", "PROTEIN",
        "CHEMICAL_OR_DRUG", "BIOLOGICAL_PROCESS", "METHOD", "ENVIRONMENTAL_FACTOR",
        "ORGANIZATION", "Other",
    )

    @classmethod
    def from_env(
        cls,
        working_dir: Optional[str] = None,
        endpoint: Any = None,
        mode: str = "hybrid",
        top_k: int = 60,
    ) -> "HyperGraphRAGConfig":
        """从 ``config/.env``（或已加载的环境变量）构造配置。

        ``endpoint`` 是本项目 ``LLMEndpoint``（可空）；留空则落到 ``LLM_*`` 环境变量。
        """
        def pick(value, key: str, default: str = "") -> str:
            if value:
                return str(value)
            return os.getenv(key, default) or default

        def first(keys, default: str = "") -> str:
            for k in keys:
                v = os.getenv(k, "")
                if v:
                    return v
            return default

        ep = endpoint
        llm_base = pick(getattr(ep, "base_url", None), "LLM_BASE_URL",
                        first(("LOCAL_BASE_URL",), "http://localhost:11434/v1"))
        llm_key = pick(getattr(ep, "api_key", None), "LLM_API_KEY", "")
        llm_model = pick(getattr(ep, "model", None), "LLM_MODEL", first(("LOCAL_MODEL",), "qwen3.5:9b"))
        return cls(
            working_dir=working_dir or DEFAULT_WORKING_DIR,
            mode=mode,
            top_k=top_k,
            llm_base_url=llm_base,
            llm_api_key=llm_key or "local-no-key",
            llm_model=llm_model,
            embedding_base_url=first(
                ("EMBEDDING_BASE_URL", "SILICONFLOW_BASE_URL"), "https://api.siliconflow.cn/v1"
            ),
            embedding_api_key=first(("EMBEDDING_API_KEY", "SILICONFLOW_API_KEY")),
            embedding_model=first(("EMBEDDING_MODEL",), "BAAI/bge-m3"),
        )

    def resolved(self) -> Dict[str, Any]:
        return {
            "working_dir": self.working_dir,
            "mode": self.mode,
            "llm": f"{self.llm_model} @ {self.llm_base_url}",
            "embedding": f"{self.embedding_model} @ {self.embedding_base_url}",
            "chunk": (self.chunk_token_size, self.chunk_overlap_token_size),
        }


def _log_usage(resp, cfg, elapsed_ms: float = 0.0) -> None:
    """按 ``agent.llm_factory`` 的同一格式把这次调用的 token/时延记到 LLM_USAGE_LOG。

    HyperGraphRAG 的建索引走自己的 OpenAI 客户端，不经过 llm_factory，
    因此要单独记一份，才能把它并进同一张成本表。
    """
    path = os.getenv("LLM_USAGE_LOG", "").strip()
    if not path:
        return
    try:
        import json
        import threading
        import time

        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "prompt_tokens", None) if usage else None
        ct = getattr(usage, "completion_tokens", None) if usage else None
        tt = getattr(usage, "total_tokens", None) if usage else None
        line = json.dumps({
            "ts": time.time(),
            "model": cfg.llm_model,
            "base_url": cfg.llm_base_url,
            "elapsed_ms": round(elapsed_ms, 1),
            "ok": True,
            "error": "",
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
        }, ensure_ascii=False)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:  # noqa: BLE001 - 采集失败不影响主流程
        pass


def make_llm_func(cfg: HyperGraphRAGConfig):
    """构造上游要求的 ``llm_model_func(prompt, system_prompt=None, **kwargs)``。

    上游会用 ``partial(func, hashing_kv=...)`` 再包一层，所以必须吞掉多余 kwargs。
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=cfg.llm_base_url, api_key=cfg.llm_api_key)
    # 本地 Ollama 上的 Qwen 是"思考型"模型：不关思考时，可见答案经常是空串
    # （thinking 吃掉全部输出预算）。reasoning_effort=none 是 Ollama 的扩展字段，
    # 只对本地接入点下发，云端接口收到会报错。
    _local = any(h in cfg.llm_base_url for h in ("localhost", "127.0.0.1", "gpu01", "gpu02"))
    _extra = {"reasoning_effort": "none"} if _local else None

    async def _complete(
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> str:
        kwargs.pop("hashing_kv", None)
        kwargs.pop("keyword_extraction", None)
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages or [])
        messages.append({"role": "user", "content": prompt})
        started = time.monotonic()
        resp = await client.chat.completions.create(
            model=cfg.llm_model,
            messages=messages,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
            stop=list(cfg.llm_stop),
            extra_body=_extra,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        content = resp.choices[0].message.content or ""
        _log_usage(resp, cfg, elapsed_ms)
        dump = os.getenv("HGRAG_DUMP", "").strip()
        if dump:
            try:
                with open(dump, "a", encoding="utf-8") as f:
                    f.write("\n===== PROMPT =====\n" + prompt[-2000:])
                    f.write("\n===== REPLY =====\n" + content + "\n")
            except Exception:  # noqa: BLE001 - 调试输出失败不影响主流程
                pass
        return content

    return _complete


def make_embedding_func(cfg: HyperGraphRAGConfig):
    """构造上游 ``EmbeddingFunc``（OpenAI 兼容接口，默认 BGE-M3）。"""
    import numpy as np
    from openai import AsyncOpenAI

    EmbeddingFunc = _embedding_func_cls()
    client = AsyncOpenAI(base_url=cfg.embedding_base_url, api_key=cfg.embedding_api_key)

    async def _embed(texts: List[str]) -> "np.ndarray":
        payload = [t[:6000] if t else " " for t in texts]
        resp = await client.embeddings.create(model=cfg.embedding_model, input=payload)
        arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
        return arr

    return EmbeddingFunc(
        embedding_dim=cfg.embedding_dim,
        max_token_size=8192,
        func=_embed,
        concurrent_limit=max(1, cfg.embedding_max_async),
    )


def create_hypergraphrag(cfg: HyperGraphRAGConfig):
    RAG, _ = import_hypergraphrag()
    return RAG(
        working_dir=cfg.working_dir,
        llm_model_func=make_llm_func(cfg),
        embedding_func=make_embedding_func(cfg),
        llm_model_max_async=cfg.llm_max_async,
        embedding_func_max_async=cfg.embedding_max_async,
        chunk_token_size=cfg.chunk_token_size,
        chunk_overlap_token_size=cfg.chunk_overlap_token_size,
        enable_llm_cache=cfg.enable_llm_cache,
        entity_extract_max_gleaning=cfg.gleaning,
        addon_params={"entity_types": list(cfg.entity_types)},
    )


# ----------------------------------------------------------------------
# 检索结果解析
# ----------------------------------------------------------------------


def parse_context(context: Any) -> Dict[str, str]:
    """把 ``only_need_context=True`` 返回的文本拆成三节。

    上游格式固定为 ``-----Entities-----`` / ``-----Relationships-----`` /
    ``-----Sources-----`` 三段 csv 代码块；解析不到就整段当作 Sources。
    """
    text = context if isinstance(context, str) else str(context or "")
    out = {"Entities": "", "Relationships": "", "Sources": ""}
    for name, body in SECTION_RE.findall(text):
        if name in out:
            out[name] = body.strip()
    if not any(out.values()) and text.strip():
        out["Sources"] = text.strip()
    return out


def count_rows(section: str) -> int:
    return len([ln for ln in (section or "").splitlines() if ln.strip()])


def source_counts_from_sections(sections: Dict[str, str]) -> Dict[str, int]:
    """依据来源统计（表 6 的「内部/外部」行，单位与 LightRAG 臂一致：检索分块）。

    上游 hybrid 模式的两条通路（实体关键词 / 超边关键词）都是**图谱通路**，
    Sources 也是由图谱节点反查出来的原文分块，因此全部计为 internal；
    external 恒为 0 —— 它没有 LightRAG 那种"独立向量分块通路"。
    """
    internal = count_rows(sections.get("Sources") or "")
    return {"internal": internal, "external": 0, "unsupported": 0}


def to_material(sections: Dict[str, str]) -> str:
    """渲染成轨迹审计要看的材料（与其他方法同构）。"""
    from agent.reasoning.trajectory_audit import format_material

    graph_text = ""
    if sections.get("Entities"):
        graph_text += "[entities retrieved by HyperGraphRAG]\n" + sections["Entities"] + "\n"
    if sections.get("Relationships"):
        graph_text += ("[relations/hyperedges retrieved by HyperGraphRAG]\n"
                       + sections["Relationships"] + "\n")
    return format_material(
        retrieved_text=graph_text.strip(),
        passages=sections.get("Sources") or "",
    )


def index_status(working_dir: str) -> Dict[str, Any]:
    """判断索引是否可用（上游把 KV/向量/图分别落盘在 working_dir 下）。"""
    p = Path(working_dir)
    if not p.exists():
        return {"ok": False, "found": False, "reason": f"索引目录不存在：{working_dir}"}
    kv = p / "kv_store_full_docs.json"
    graph = p / "graph_chunk_entity_relation.graphml"
    docs = 0
    if kv.exists():
        try:
            import json

            docs = len(json.loads(kv.read_text(encoding="utf-8")))
        except Exception:
            docs = -1
    return {
        "ok": kv.exists() and graph.exists(),
        "found": True,
        "documents": docs,
        "reason": "ok" if (kv.exists() and graph.exists()) else "缺少 full_docs 或 graphml",
    }
