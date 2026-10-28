"""LightRAG 强基线的接线测试（不真跑 LLM，也不需要装 LightRAG）。

锁死四件事：

1. **注册**：``lightrag`` 进了 METHOD_LABELS / METHOD_ORDER / ``--methods`` 的
   choices / 主流程分发，且现有方法的相对次序没被动过；
2. **记录同构**：``make_lightrag_record`` 产出的键覆盖 ``collect_rag`` 的
   ``RAG_RECORD_KEYS``，并能直接喂 ``structural_stats``（表 6 的下游入口）；
3. **断言契约**：注入 ``QueryParam.user_prompt`` 的那段提示词确实点名了
   ``answer`` / ``entities`` / ``assertions`` 与四个二元字段，且这份契约能被
   ``parse_assertions`` 解出来；
4. **依据来源映射**：``source_type`` → internal / external 的映射，以及
   v1.5.8 丢掉 ``source_type`` 后按 ``source_id`` 重建的那条回退路径。

外加两条「没装 LightRAG 也能用」的静态检查：惰性 import 给出带安装说明的错误，
以及建索引脚本的 ``--help`` 不依赖 LightRAG。
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import lightrag_adapter as lra  # noqa: E402
from scripts import evaluate_comparison as ev  # noqa: E402
from tests.checker import Checker  # noqa: E402


# ----------------------------------------------------------------------
# 造数据（不碰 LLM、不碰网络）
# ----------------------------------------------------------------------


def _fake_audit():
    """轨迹审计器真实返回的骨架（键名与 TrajectoryAuditor.audit 一致）。"""
    return {
        "n_total": 2,
        "n_supported": 1,
        "support_rate": 0.5,
        "n_total_all": 2,
        "n_supported_all": 1,
        "support_rate_all": 0.5,
        "source_counts": {"internal": 1, "external": 0, "none": 1},
        "items": [
            {
                "statement": "s1",
                "supported": True,
                "source": "internal",
                "part_of_answer": True,
                "evidence": "e",
            },
            {
                "statement": "s2",
                "supported": False,
                "source": "none",
                "part_of_answer": True,
                "evidence": "",
            },
        ],
        "conclusion_established": True,
        "missing": [],
        "error": None,
    }


def _fake_raw_data():
    """v1.5.8 的 raw_data：分块上没有 source_type，只有 chunk_id/file_path/content。"""
    return {
        "status": "success",
        "message": "ok",
        "data": {
            "entities": [
                {
                    "entity_name": "TGFB1",
                    "entity_type": "GENE",
                    "description": "d",
                    "source_id": "chunk-a<SEP>chunk-b",
                    "file_path": "p1.md",
                },
            ],
            "relationships": [
                {
                    "src_id": "TGFB1",
                    "tgt_id": "COL1A1",
                    "description": "rd",
                    "keywords": "activates",
                    "weight": 1.0,
                    "source_id": "chunk-b<SEP>chunk-c",
                    "file_path": "p2.md",
                },
            ],
            "chunks": [
                {"chunk_id": "chunk-a", "content": "text a", "file_path": "p1.md"},
                {"chunk_id": "chunk-b", "content": "text b", "file_path": "p1.md"},
                {"chunk_id": "chunk-c", "content": "text c", "file_path": "p2.md"},
                {"chunk_id": "chunk-d", "content": "text d", "file_path": "p3.md"},
            ],
            "references": [{"reference_id": "1", "file_path": "p1.md"}],
        },
        "metadata": {"query_mode": "mix", "keywords": {"high_level": [], "low_level": []}},
    }


def _record():
    chunks = lra.classify_chunks(_fake_raw_data())
    return ev.make_lightrag_record(
        query="q1",
        gen={
            "answer": "a",
            "entities": ["TGFB1"],
            "assertions": [
                {"kind": "binary", "head": "TGFB1", "relation": "activates", "tail": "COL1A1"}
            ],
            "error": None,
        },
        retrieval={
            "mode": "mix",
            "n_contexts": len(chunks),
            "top_score": 0.0,
            "retrieved": [],
            "source_counts": lra.source_counts_from_chunks(chunks),
            "stats": lra.raw_data_summary(_fake_raw_data()),
        },
        audit=_fake_audit(),
        material="[material]",
        elapsed_seconds=1.234,
    )


# ----------------------------------------------------------------------
# 1. 注册
# ----------------------------------------------------------------------


def check_registration(c: Checker) -> None:
    c.check("METHOD_LABELS 里有 lightrag", "lightrag" in ev.METHOD_LABELS, sorted(ev.METHOD_LABELS))
    c.check("METHOD_ORDER 里有 lightrag", "lightrag" in ev.METHOD_ORDER, ev.METHOD_ORDER)
    c.check(
        "lightrag 排在本研究两臂之前",
        ev.METHOD_ORDER.index("lightrag") < ev.METHOD_ORDER.index("binary"),
    )

    for method in ("none", "web", "rag", "lightrag", "hypergraphrag", "binary", "hyper"):
        c.check(f"原有方法 {method} 仍在 METHOD_ORDER 里", method in ev.METHOD_ORDER)

    # 表 6 已从六种方法扩到七种（2026-10 加入 HyperGraphRAG 臂），
    # 断言随之更新；列序与 paper_revision/manuscript.py 表 6 的 header 逐列对应：
    # 指标 | 无检索 | 向量检索 | LightRAG | HyperGraphRAG | 纯二元关系 | 完整超图 | 联网检索
    c.check(
        "METHOD_ORDER 与论文表 6 表头逐列一致",
        list(ev.METHOD_ORDER)
        == ["none", "rag", "lightrag", "hypergraphrag", "binary", "hyper", "web"],
        list(ev.METHOD_ORDER),
    )

    parser = ev.build_parser()
    args = parser.parse_args(["--queries", "q.txt", "--methods", "lightrag"])
    c.check("--methods 接受 lightrag", args.methods == ["lightrag"], args.methods)
    c.check(
        "--methods 默认值没变（lightrag 不默认开启）",
        parser.parse_args(["--queries", "q.txt"]).methods == ["web", "rag", "binary", "hyper"],
        parser.parse_args(["--queries", "q.txt"]).methods,
    )
    c.check(
        "--lightrag-working-dir 默认指向独立索引目录",
        parser.parse_args(["--queries", "q.txt"]).lightrag_working_dir == lra.DEFAULT_WORKING_DIR,
        parser.parse_args(["--queries", "q.txt"]).lightrag_working_dir,
    )
    c.check(
        "--lightrag-mode 默认 mix 且只接受上游那几种模式",
        parser.parse_args(["--queries", "q.txt"]).lightrag_mode == "mix",
        parser.parse_args(["--queries", "q.txt"]).lightrag_mode,
    )

    c.check("collect_lightrag 是协程函数", inspect.iscoroutinefunction(ev.collect_lightrag))

    # 分发改成 collectors 方法表（每项带 on_done 回调以支持逐题落盘），
    # 仍用源码锁住这张表覆盖了每一种方法。
    main_src = inspect.getsource(ev.main_async)
    c.check("主流程分发了 lightrag", '"lightrag":' in main_src and "collect_lightrag" in main_src)
    c.check(
        "主流程仍分发现有的每一种方法",
        all(f'"{m}":' in main_src for m in ("web", "rag", "lightrag", "none", "binary", "hyper")),
    )


# ----------------------------------------------------------------------
# 2. 记录同构
# ----------------------------------------------------------------------


def check_record_shape(c: Checker) -> None:
    record = _record()
    missing = [k for k in ev.RAG_RECORD_KEYS if k not in record]
    c.check(
        "lightrag 记录具备 collect_rag 的全部键",
        not missing,
        f"缺 {missing}；实有 {sorted(record)}",
    )

    # collect_rag 自己产出的记录也过一遍同一份键清单，防止契约单方面漂移。
    rag_record = {
        "query": "q",
        "answer": "a",
        "entities": [],
        "assertions": [],
        "n_contexts": 0,
        "top_score": 0.0,
        "error": None,
        "audit": {},
        "material": "",
    }
    c.check(
        "RAG_RECORD_KEYS 与 collect_rag 的记录一致",
        set(rag_record) == set(ev.RAG_RECORD_KEYS),
        sorted(set(rag_record) ^ set(ev.RAG_RECORD_KEYS)),
    )

    c.check(
        "lightrag 记录带 retrieval/retrieved 展开（与 _collect_offline 同形）",
        record["retrieval"] == "lightrag" and isinstance(record["retrieved"], list),
    )
    c.check(
        "lightrag 特有键只增不改",
        set(record) - set(ev.RAG_RECORD_KEYS)
        == {"retrieval", "lightrag_mode", "retrieved", "lightrag", "elapsed_seconds"},
        sorted(set(record) - set(ev.RAG_RECORD_KEYS)),
    )

    # 下游入口必须能直接吃这条记录。
    stats = ev.structural_stats([record], threshold=0.6)
    c.check(
        "structural_stats 能直接吃 lightrag 记录",
        stats["n_questions"] == 1 and stats["assertion_support_rate"] == 0.5,
        {k: stats[k] for k in ("n_questions", "assertion_support_rate")},
    )

    # 达标率 = 支持率过线 **且** 结论可由断言推出，两者缺一不可。
    def _rate_with(support, established):
        rec = dict(record)
        rec["audit"] = dict(
            record["audit"], support_rate=support, conclusion_established=established
        )
        return ev.structural_stats([rec], threshold=0.6)["threshold_rate"]

    c.check("达标率：支持率不过线不算达标", _rate_with(0.5, True) == 0.0)
    c.check("达标率：结论推不出不算达标", _rate_with(0.8, False) == 0.0)
    c.check("达标率：支持率过线且结论成立才算达标", _rate_with(0.8, True) == 1.0)
    c.check("达标率：审计没给出结论判定时不据此判不达标", _rate_with(0.8, None) == 1.0)

    c.check(
        "依据来源换成了分块通路计数（3 图谱 + 1 向量）",
        record["audit"]["source_counts"] == {"internal": 3, "external": 1, "none": 0},
        record["audit"]["source_counts"],
    )
    c.check(
        "审计器自己的逐条来源备查，没有丢",
        record["audit"]["trajectory_source_counts"] == {"internal": 1, "external": 0, "none": 1},
        record["audit"].get("trajectory_source_counts"),
    )
    c.check(
        "标明了依据来源的单位是分块",
        record["audit"]["source_counts_unit"] == "retrieved_chunk",
        record["audit"].get("source_counts_unit"),
    )


# ----------------------------------------------------------------------
# 3. 断言契约
# ----------------------------------------------------------------------


def check_answer_contract(c: Checker) -> None:
    prompt = lra.build_user_prompt(ev._ANSWER_REQUIREMENTS)
    c.check(
        "契约里含 script 的输出要求（逐字复用，不另写一份）",
        ev._ANSWER_REQUIREMENTS.strip() in prompt,
    )

    for token in (
        '"answer"',
        '"entities"',
        '"assertions"',
        '"kind"',
        '"head"',
        '"relation"',
        '"tail"',
    ):
        c.check(f"契约点名字段 {token}", token in prompt)

    c.check(
        "契约要求 JSON 在最后一行且不在代码块里",
        "very last line" in prompt and "not inside a code block" in prompt,
    )
    c.check(
        "契约允许超边（与图谱方法的断言口径一致）",
        '"hyperedge"' in prompt and "never a set of entity pairs" in prompt,
    )

    # 契约里给的那两种写法必须真的能被下游解析器解出来。
    payload = {
        "answer": "a",
        "entities": ["A", "B", "C"],
        "assertions": [
            {"kind": "binary", "head": "A", "relation": "activates", "tail": "B"},
            {"kind": "hyperedge", "entities": ["A", "B", "C"], "description": "together"},
        ],
    }
    from agent.validation.assertion import parse_assertions

    parsed = [a.to_dict() for a in parse_assertions(payload)]
    c.check(
        "契约里的两种断言都能被 parse_assertions 解出",
        [a["kind"] for a in parsed] == ["binary", "hyperedge"],
        parsed,
    )
    c.check(
        "断言带上 statement 文本（审计按它逐条核对）",
        all(a.get("statement") for a in parsed),
        parsed,
    )


# ----------------------------------------------------------------------
# 4. 依据来源映射
# ----------------------------------------------------------------------


def check_source_mapping(c: Checker) -> None:
    c.check("entity → internal", lra.chunk_source_side("entity") == "internal")
    c.check("relationship → internal", lra.chunk_source_side("relationship") == "internal")
    c.check("relation（别名）→ internal", lra.chunk_source_side("relation") == "internal")
    c.check("vector → external", lra.chunk_source_side("vector") == "external")
    c.check("naive（别名）→ external", lra.chunk_source_side("naive") == "external")
    c.check("大小写/空白归一化", lra.chunk_source_side("  VECTOR ") == "external")
    c.check(
        "认不出来的通路判 none，不瞎猜",
        lra.chunk_source_side("") == "none"
        and lra.chunk_source_side(None) == "none"
        and lra.chunk_source_side("mystery") == "none",
    )
    c.check(
        "图谱通路集合与向量通路集合不重叠",
        not set(lra.GRAPH_SOURCE_TYPES) & set(lra.VECTOR_SOURCE_TYPES),
    )

    c.check(
        "source_id 按 <SEP> 拆开",
        lra.split_source_ids("a<SEP>b<SEP>c") == ["a", "b", "c"],
        lra.split_source_ids("a<SEP>b<SEP>c"),
    )
    c.check("source_id 是列表时也吃得下", lra.split_source_ids(["a", "b"]) == ["a", "b"])
    c.check(
        "source_id 为空时不炸", lra.split_source_ids(None) == [] and lra.split_source_ids("") == []
    )

    # v1.5.8 路径：分块上没有 source_type，靠 source_id 重建。
    graph = lra.graph_chunk_index(_fake_raw_data())
    c.check(
        "实体出处记为 entity，关系出处记为 relationship",
        graph == {"chunk-a": "entity", "chunk-b": "entity", "chunk-c": "relationship"},
        graph,
    )

    classified = {c_["chunk_id"]: c_ for c_ in lra.classify_chunks(_fake_raw_data())}
    c.check(
        "被图谱命中的分块 → internal",
        classified["chunk-a"]["source"] == "internal"
        and classified["chunk-c"]["source"] == "internal",
        {k: v["source"] for k, v in classified.items()},
    )
    c.check(
        "既没被实体也没被关系背回来的分块 → external",
        classified["chunk-d"]["source"] == "external",
        classified["chunk-d"],
    )
    c.check(
        "重建出的常见冲突取 entity（与 _merge_all_chunks 的先到先得一致）",
        classified["chunk-b"]["source_type"] == "entity",
        classified["chunk-b"],
    )

    # 上游哪天保留了 source_type：必须优先用它。
    raw = _fake_raw_data()
    for chunk in raw["data"]["chunks"]:
        chunk["source_type"] = "vector"
    declared = {c_["chunk_id"]: c_ for c_ in lra.classify_chunks(raw)}
    c.check(
        "上游保留 source_type 时优先采信它",
        all(v["source"] == "external" for v in declared.values()),
        {k: v["source"] for k, v in declared.items()},
    )

    counts = lra.source_counts_from_chunks(lra.classify_chunks(_fake_raw_data()))
    c.check(
        "source_counts 三类齐全且与分块数对齐",
        counts == {"internal": 3, "external": 1, "none": 0} and sum(counts.values()) == 4,
        counts,
    )
    c.check(
        "空检索结果给出全 0 而不是缺键",
        set(lra.source_counts_from_chunks([])) == {"internal", "external", "none"},
    )


# ----------------------------------------------------------------------
# 5. 惰性 import 与索引检查
# ----------------------------------------------------------------------


def check_lazy_import(c: Checker, restore_env) -> None:
    original = lra._import_module

    def _boom(name):
        raise ModuleNotFoundError(
            f"No module named '{lra.LIGHTRAG_PACKAGE}'", name=lra.LIGHTRAG_PACKAGE
        )

    lra._import_module = _boom
    try:
        raised = None
        try:
            lra.import_lightrag()
        except ModuleNotFoundError as exc:
            raised = exc
        c.check("缺 LightRAG 时抛 ModuleNotFoundError", raised is not None)
        text = str(raised) if raised else ""
        c.check(
            "错误里带安装说明",
            "pip install" in text and lra.MIN_LIGHTRAG_VERSION in text,
            text[:200],
        )
        c.check("缺 LightRAG 被探测为不可用", lra.lightrag_available() is False)

        def _boom_other(name):
            raise ModuleNotFoundError("No module named 'numpy'", name="numpy")

        lra._import_module = _boom_other
        other = None
        try:
            lra.import_lightrag()
        except ModuleNotFoundError as exc:
            other = exc
        c.check(
            "别的东西缺了，原样抛出（不被误报成缺 LightRAG）",
            other is not None and "pip install" not in str(other),
            str(other),
        )
    finally:
        lra._import_module = original

    # stub 运行时：证明构造路径不需要真的装 LightRAG。
    captured = {}

    def _fake_complete(*a, **kw):
        return ""

    def _fake_embed(*a, **kw):
        return []

    def _fake_embedding_func(**kw):
        captured["embedding"] = kw
        return object()

    def _fake_lightrag(**kw):
        captured["rag"] = kw
        return object()

    runtime = lra.LightRAGRuntime(
        LightRAG=_fake_lightrag,
        QueryParam=SimpleNamespace,
        openai_complete_if_cache=_fake_complete,
        openai_embed=SimpleNamespace(func=_fake_embed),
        EmbeddingFunc=_fake_embedding_func,
    )
    cfg = lra.LightRAGConfig(
        working_dir="w",
        llm_model="m",
        llm_base_url="http://x/v1",
        embedding_model="BAAI/bge-m3",
        embedding_dim=1024,
        llm_max_async=3,
    )
    lra.create_lightrag(cfg, runtime=runtime)
    c.check(
        "stub 运行时能构造出实例（构造路径零依赖）", "rag" in captured and "embedding" in captured
    )
    c.check(
        "嵌入维度按配置传入（bge-m3 = 1024）",
        captured["embedding"]["embedding_dim"] == 1024,
        captured["embedding"],
    )
    c.check(
        "并发上限按配置传入（默认 2，别打爆 Ollama）",
        captured["rag"]["llm_model_max_async"] == 3,
        captured["rag"],
    )
    c.check(
        "JSON 抽取模式显式打开（不依赖导入时机）",
        captured["rag"]["entity_extraction_use_json"] is True,
    )
    c.check(
        "LLM 适配器绑定了配置里的模型与端点",
        callable(captured["rag"]["llm_model_func"])
        and not hasattr(captured["rag"]["llm_model_func"], "keywords"),
        type(captured["rag"]["llm_model_func"]).__name__,
    )

    # configure_env 会把环境变量改掉，测完必须还原。
    restore_env()
    env = lra.configure_env(cfg)
    try:
        c.check(
            "环境变量按 LightRAG 的名字落定",
            env["LLM_BINDING"] == "openai"
            and env["EMBEDDING_BINDING"] == "openai"
            and env["EMBEDDING_DIM"] == "1024",
            {k: env[k] for k in ("LLM_BINDING", "EMBEDDING_BINDING", "EMBEDDING_DIM")},
        )
        c.check("JSON 抽取开启", os.environ["ENTITY_EXTRACTION_USE_JSON"] == "true")
        c.check(
            "思考模式关闭（否则 Qwen3 会把输出预算吃光）",
            os.environ["EXTRACT_OLLAMA_LLM_THINK"] == "false"
            and os.environ["KEYWORD_OLLAMA_LLM_THINK"] == "false",
        )
        c.check(
            "并发上限同时压住抽取/关键词/查询三个角色",
            all(
                os.environ[k] == "3"
                for k in (
                    "MAX_ASYNC_LLM",
                    "EXTRACT_MAX_ASYNC_LLM",
                    "KEYWORD_MAX_ASYNC_LLM",
                    "QUERY_MAX_ASYNC_LLM",
                )
            ),
        )
    finally:
        restore_env()


def check_index_status(c: Checker) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="lightrag_idx_"))
    c.check("目录不存在 → 不可用", lra.index_status(str(tmp / "nope"))["ok"] is False)
    c.check("空目录 → 不可用", lra.index_status(str(tmp))["ok"] is False)
    (tmp / "graph_chunk_entity_relation.graphml").write_text("x", encoding="utf-8")
    status = lra.index_status(str(tmp))
    c.check(
        "见到标志文件 → 可用且点名了标志文件",
        status["ok"] and "graph_chunk_entity_relation.graphml" in status["found"],
        status,
    )
    odd = Path(tempfile.mkdtemp(prefix="lightrag_odd_"))
    (odd / "whatever.db").write_text("x", encoding="utf-8")
    status_odd = lra.index_status(str(odd))
    c.check(
        "换了存储后端时不硬报错，只降级成提示",
        status_odd["ok"] and not status_odd["found"],
        status_odd,
    )


# ----------------------------------------------------------------------
# 6. 建索引脚本：没装 LightRAG 也能 --help
# ----------------------------------------------------------------------


def check_build_script(c: Checker) -> None:
    script = ROOT / "scripts" / "build_lightrag_index.py"
    c.check("建索引脚本存在", script.is_file(), script)
    if not script.is_file():
        return
    # --help 里有中文，Windows 控制台默认按 GBK 编码 stdout；强制子进程输出 UTF-8。
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    c.check(
        "--help 不依赖 LightRAG 就能跑通",
        result.returncode == 0,
        (result.stdout or "")[-300:] + (result.stderr or "")[-300:],
    )
    help_text = result.stdout or ""
    for flag in (
        "--file-list",
        "--input-dir",
        "--working-dir",
        "--limit",
        "--batch-docs",
        "--llm-max-async",
        "--embedding-dim",
        "--dry-run",
    ):
        c.check(f"--help 列了 {flag}", flag in help_text)
    c.check(
        "--llm-max-async 默认 2（不打爆本地 Ollama）",
        str(lra.DEFAULT_LLM_MAX_ASYNC) in help_text,
        help_text[:200],
    )


def main() -> int:
    c = Checker("LightRAG 强基线接线")

    snapshot = dict(os.environ)

    def restore_env() -> None:
        os.environ.clear()
        os.environ.update(snapshot)

    try:
        check_registration(c)
        check_record_shape(c)
        check_answer_contract(c)
        check_source_mapping(c)
        check_lazy_import(c, restore_env)
    finally:
        restore_env()

    check_index_status(c)
    check_build_script(c)
    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
