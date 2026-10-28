#!/usr/bin/env python
"""build_lightrag_index.py — 用 LightRAG 预建强基线索引（只建一次，之后只查询）。

语料是 ``config/subset100.txt`` 里列的文献 + ``data/raw/md/`` 下的 markdown。
产物落在独立的 ``--working-dir``（默认 ``data/processed/lightrag_index``），
与本研究 KG、RAG 语料都不共用目录。

为什么单独一个脚本：``initialize_storages`` 与 ``ainsert`` 没有耦合 —— 索引可以
先离线建好并落盘，评测时只跑查询（``scripts/evaluation/evaluate_comparison.py --methods lightrag``）。
这样表 6 的采集耗时里不含建索引，各方法才是同一件事在比。

调用示例::

    # 1) 小样校准：先用 5 篇量一下单篇耗时与失败模式（强烈建议先跑这一步）
    python scripts/data_prep/build_lightrag_index.py --limit 5 \\
        --working-dir data/processed/lightrag_index_calib

    # 2) 正式建 100 篇（断点续建：中断后原样再跑，已处理的文档会被跳过）
    python scripts/data_prep/build_lightrag_index.py

    # 3) 只看计划、不碰 LLM（会打印实际装到的 lightrag 版本与超时设置）
    python scripts/data_prep/build_lightrag_index.py --dry-run

**LightRAG 不在本项目的依赖里**，请先用评测环境解释器单独装好（脚本会给出提示）：

    <python> -m pip install lightrag-hku==1.5.7

版本不用纠结：集群已实测 **1.5.7 就能跑通完整建索引流程**（12 个 storage 正常
初始化 / 落盘 / finalize），不需要为跑起来去换源码或升版本。适配层对 1.5.x 两种
``raw_data`` 形状都兼容；版本对不上只会打一条提示（见 ``version_warning()``），
不会中断。

**本地模型必须抬超时。** LightRAG 给每次 LLM 调用套的函数级超时 ``LLM_TIMEOUT``
默认只有 240s（实际生效的 worker 超时是它的 2 倍 = 480s）。本地 9B 抽一个 3000 字
的块经常要几百秒，不改就会看到 ``Worker execution timeout after 480s`` 把整块丢掉
（实测 5 篇校准里就栽了 1 个块）。适配层默认把它抬到 1800s（→ worker 3600s），
与本研究流水线 ``chunk_timeout`` 的量级对齐；要调就加 ``--llm-timeout``。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent.lightrag_adapter import (  # noqa: E402
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_LLM_MAX_ASYNC,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_WORKING_DIR,
    LIGHTRAG_INSTALL_HINT,
    LightRAGConfig,
    configure_env,
    create_lightrag,
    import_lightrag,
    installed_lightrag_version,
    lightrag_available,
    version_warning,
)
from agent.logging_utils import print_header, print_info, setup_logging  # noqa: E402

DEFAULT_FILE_LIST = "config/subset100.txt"
DEFAULT_INPUT_DIR = "data/raw/md"

#: LightRAG 的默认分块参数（CHUNK_SIZE=1200 / CHUNK_OVERLAP_SIZE=100，
#: lightrag.py:1475）。只用来估调用量，不影响真实分块。
CHUNK_TOKENS = 1200
CHUNK_OVERLAP_TOKENS = 100
#: 英文科研正文大约 4 字符/token。
CHARS_PER_TOKEN = 4.0
#: 每个分块大约要多少次 LLM 调用：1 次首抽 + 约 0.35 次续抽/补抽，
#: 再由 0.25 次的摘要/合并撑起合并阶段。这是**假设**，校准跑完请用实测替换。
LLM_CALLS_PER_CHUNK = 1.6


def read_subset(path: Path) -> List[str]:
    """读清单：``#`` 注释与空行跳过（与 make_subset.py 写出的格式对应）。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def resolve_documents(input_dir: Path, names: List[str]) -> Tuple[List[Path], List[str]]:
    """把清单里的文件名解析成真实路径，返回 (存在的路径, 缺失的文件名)。"""
    found: List[Path] = []
    missing: List[str] = []
    for name in names:
        path = input_dir / name
        if path.is_file():
            found.append(path)
        else:
            missing.append(name)
    return found, missing


def read_document(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def estimate_chunks(docs: List[Path]) -> float:
    """按 LightRAG 的默认分块参数估算总块数（只看文件大小，不读正文）。

    token ≈ 字节数 / CHARS_PER_TOKEN；步长 = CHUNK_TOKENS - CHUNK_OVERLAP_TOKENS。
    中英混排的语料会偏，所以它是一个量级估计而不是承诺。
    """
    total_tokens = sum(p.stat().st_size for p in docs) / CHARS_PER_TOKEN
    stride = max(1, CHUNK_TOKENS - CHUNK_OVERLAP_TOKENS)
    return total_tokens / stride


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="用 LightRAG 预建强基线索引（独立 working_dir，支持断点续建）",
    )
    p.add_argument(
        "--file-list", default=DEFAULT_FILE_LIST, help="文献清单（每行一个文件名，# 为注释）"
    )
    p.add_argument("--input-dir", "-i", default=DEFAULT_INPUT_DIR, help="文献所在目录")
    p.add_argument(
        "--working-dir",
        default=DEFAULT_WORKING_DIR,
        help="LightRAG 索引输出目录（评测时用 --lightrag-working-dir 指向它）",
    )
    p.add_argument(
        "--limit", type=int, default=0, help="只建清单里的前 N 篇（0 = 全部）；用于小样校准"
    )
    p.add_argument(
        "--batch-docs", type=int, default=8, help="每批插入的文档数：批与批之间落盘，中断最多丢一批"
    )

    # --- 接入点（默认取 config/.env；命令行只用于覆盖） ---
    p.add_argument(
        "--llm-base-url",
        default=None,
        help="OpenAI 兼容 LLM 端点，如 http://gpu01:11434/v1（默认 LLM_BASE_URL）",
    )
    p.add_argument("--llm-model", default=None, help="抽取用的模型名（默认 LLM_MODEL）")
    p.add_argument("--llm-api-key", default=None, help="LLM 密钥（本地 Ollama 可留空）")
    p.add_argument(
        "--llm-max-async",
        type=int,
        default=DEFAULT_LLM_MAX_ASYNC,
        help=f"LLM 并发上限（默认 {DEFAULT_LLM_MAX_ASYNC}，别打爆本地 Ollama）",
    )
    p.add_argument(
        "--llm-timeout",
        type=int,
        default=DEFAULT_LLM_TIMEOUT,
        help=f"每次 LLM 调用的函数级超时秒数（默认 {DEFAULT_LLM_TIMEOUT}；"
        f"LightRAG 实际生效的 worker 超时是它的 2 倍）。"
        f"LightRAG 自己的默认只有 240s，本地 9B 抽一个块常要几百秒，"
        f"不改就会看到 `Worker execution timeout after 480s` 把块丢掉",
    )
    p.add_argument(
        "--embedding-base-url", default=None, help="嵌入端点（默认 EMBEDDING_BASE_URL，即硅基流动）"
    )
    p.add_argument(
        "--embedding-model", default=None, help="嵌入模型（默认 EMBEDDING_MODEL，即 BAAI/bge-m3）"
    )
    p.add_argument("--embedding-api-key", default=None, help="嵌入密钥（默认 EMBEDDING_API_KEY）")
    p.add_argument(
        "--embedding-dim",
        type=int,
        default=None,
        help=f"嵌入维度（默认 {DEFAULT_EMBEDDING_DIM}，bge-m3 就是 1024；"
        "**必须与查询端一致**，否则检索会全错）",
    )

    p.add_argument(
        "--assume-chunks-per-doc",
        type=float,
        default=0.0,
        help="覆盖调用量估计里的「分块数/篇」（0 = 按语料大小自动估）",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印计划与配置，不连 LLM、不写盘")
    p.add_argument(
        "--enqueue-only",
        dest="enqueue_only",
        action="store_true",
        help="**只入队，不调 LLM**：做分块 + 分块嵌入（走云端 SiliconFlow，不占 GPU）。"
        "把不占卡的活提前干掉，之后正式建索引时 GPU 上只剩实体/关系抽取。"
        "分两步跑：先 --enqueue-only，再不带该参数跑一次（后者只处理已入队的文档）。",
    )
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def print_plan(args, docs: List[Path], missing: List[str], cfg: LightRAGConfig) -> None:
    print_header("LightRAG 建索引计划")
    print_info(
        f"清单: {Path(args.file_list)}  候选 {len(docs) + len(missing)} 篇（已解析 {len(docs)} 篇）"
    )
    if missing:
        print_info(f"  清单里有 {len(missing)} 篇在本机找不到，例如: {', '.join(missing[:3])}")
    print_info(f"语料目录: {Path(args.input_dir)}")
    print_info(f"索引目录: {cfg.working_dir}（断点续建：再跑一次会跳过已处理的文档）")
    print_info(f"批大小: {args.batch_docs} 篇/批")
    print_info(f"接入点: {cfg.resolved()}")
    if args.assume_chunks_per_doc > 0:
        chunks = len(docs) * args.assume_chunks_per_doc
        basis = f"{args.assume_chunks_per_doc:g} 分块/篇（命令行给定）"
    else:
        chunks = estimate_chunks(docs)
        basis = (
            f"按语料 {sum(p.stat().st_size for p in docs) / 1e6:.1f} MB ÷ "
            f"{CHARS_PER_TOKEN:g} 字符/token ÷ {CHUNK_TOKENS - CHUNK_OVERLAP_TOKENS} "
            f"token/块"
        )
    print_info(
        f"调用量估计: 约 {chunks:.0f} 分块（{basis}）"
        f" × {LLM_CALLS_PER_CHUNK} ≈ {chunks * LLM_CALLS_PER_CHUNK:.0f} 次 LLM 调用"
    )
    print_info(f"并发: LLM ≤ {cfg.llm_max_async}")
    print_info(f"超时: LLM 函数 {cfg.llm_timeout}s（LightRAG 的 worker 超时 = 它的 2 倍）")
    _print_version()


def _print_version() -> None:
    """把实际装到的 lightrag 版本与不一致提示打出来。

    这一步是吃过亏加上的：适配层的 ``MIN_LIGHTRAG_VERSION`` 叫 "MIN"、旧文案又写
    "按这个版本编写"，看日志的人（包括我）会以为版本不对就跑不了，白折腾环境。
    实际上 1.5.7 就能跑通，所以这里**只提示、不拦截**。
    """
    installed = installed_lightrag_version()
    print_info(f"lightrag 版本: {installed or '（取不到）'}")
    warning = version_warning()
    if warning:
        print_info(f"  [注意] {warning}")


async def build(args, docs: List[Path], cfg: LightRAGConfig) -> int:
    # ⚠️ 顺序不能反：环境变量必须在**任何** lightrag 导入之前落定。
    # LightRAG 的 dataclass 默认值（LLM_TIMEOUT / MAX_ASYNC_LLM 等）是**模块导入时**
    # 求值的，导入之后再改 os.environ 不生效。
    # 而 lightrag_available() 内部会调 import_lightrag() —— 所以必须排在 configure_env
    # **之后**，否则超时退回默认 240s（LightRAG 的 worker 超时 = 2 倍 = 480s），
    # 慢分块会被整块丢弃（5 篇校准全部 failed 就是这么挂的，超时"改了"却没生效）。
    configure_env(cfg)
    if not lightrag_available():
        print(f"[ERR] {LIGHTRAG_INSTALL_HINT}")
        return 1

    runtime = import_lightrag()
    rag = create_lightrag(cfg, runtime=runtime)
    await rag.initialize_storages()

    print_header("建索引")
    total = len(docs)
    done = 0
    started_all = time.monotonic()
    try:
        for start in range(0, total, max(1, int(args.batch_docs))):
            batch = docs[start : start + max(1, int(args.batch_docs))]
            texts = [read_document(p) for p in batch]
            # 幂等 id + file_paths：id 用文件名，重跑时 LightRAG 会过滤掉已处理的
            # 文档（apipeline_enqueue_documents 第 3 步），这就是断点续建的机制。
            ids = [p.name for p in batch]
            file_paths = [p.name for p in batch]
            started = time.monotonic()
            print_info(
                f"  批次 {start // max(1, int(args.batch_docs)) + 1}: "
                f"{len(batch)} 篇（第 {start + 1}-{start + len(batch)}/{total}）…"
            )
            if args.enqueue_only:
                # 只入队（分块 + 分块嵌入，嵌入走云端 SiliconFlow）：**不调 LLM、不占 GPU**。
                # 之后不带 --enqueue-only 再跑一次时，文档已在队列里，
                # ainsert 会跳过入队直接处理，GPU 上只剩实体/关系抽取。
                await rag.apipeline_enqueue_documents(texts, ids=ids, file_paths=file_paths)
            else:
                await rag.ainsert(texts, ids=ids, file_paths=file_paths)
            done += len(batch)
            elapsed = time.monotonic() - started
            rate = done / max(1e-6, time.monotonic() - started_all)
            remaining = (total - done) / rate if rate > 0 else 0.0
            print_info(
                f"    本批 {elapsed:.1f}s，累计 {done}/{total}，"
                f"均 {elapsed / max(1, len(batch)):.1f}s/篇，"
                f"按此速率剩余约 {remaining / 60:.1f} min"
            )
    finally:
        # 必须调用：少了它 KV/向量库不落盘（JsonKVStorage 只在 finalize 里 flush）。
        await rag.finalize_storages()

    total_elapsed = time.monotonic() - started_all
    print_header("完成")
    print_info(
        f"共处理 {done}/{total} 篇，用时 {total_elapsed / 60:.1f} min"
        f"（均 {total_elapsed / max(1, done):.1f}s/篇）"
    )
    print_info(f"索引目录: {cfg.working_dir}")
    print_info("下一步（评测时用同一套接入点与同一个工作目录）：")
    print(
        "    python scripts/evaluation/evaluate_comparison.py --queries <queries.txt> \\\n"
        "        --methods lightrag --lightrag-working-dir " + cfg.working_dir
    )
    return 0


def main() -> int:
    args = build_parser().parse_args()
    setup_logging(verbose=args.verbose)

    list_path = (ROOT / args.file_list).resolve()
    if not list_path.is_file():
        print(f"[ERR] 文献清单不存在: {list_path}")
        return 1
    input_dir = (ROOT / args.input_dir).resolve()
    names = read_subset(list_path)
    if args.limit and args.limit > 0:
        names = names[: args.limit]

    docs, missing = resolve_documents(input_dir, names)
    if not docs:
        print(f"[ERR] 清单里的文献在本机一篇都找不到（目录: {input_dir}）。")
        print(
            "      语料在集群上，本机没有 data/raw/md 是正常的；请把语料同步过来或改 --input-dir。"
        )
        return 1

    cfg = LightRAGConfig.from_env(
        working_dir=str((ROOT / args.working_dir).resolve()),
        llm_max_async=int(args.llm_max_async),
        llm_timeout=int(args.llm_timeout),
        embedding_dim=args.embedding_dim,
        embedding_model=args.embedding_model,
        embedding_base_url=args.embedding_base_url,
        embedding_api_key=args.embedding_api_key,
    )
    if args.llm_base_url or args.llm_model or args.llm_api_key:
        cfg.llm_base_url = args.llm_base_url or cfg.llm_base_url
        cfg.llm_model = args.llm_model or cfg.llm_model
        cfg.llm_api_key = args.llm_api_key or cfg.llm_api_key

    print_plan(args, docs, missing, cfg)

    if args.dry_run:
        available = lightrag_available()
        print_info(f"LightRAG 可导入: {available}")
        if not available:
            print(f"    {LIGHTRAG_INSTALL_HINT}")
        print_info("--dry-run：不连 LLM、不写盘，直接退出")
        return 0

    try:
        return asyncio.run(build(args, docs, cfg))
    except KeyboardInterrupt:
        print("\n中断：已落盘的批次保留，原样重跑即可续建")
        return 1


if __name__ == "__main__":
    sys.exit(main())
