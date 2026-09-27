#!/usr/bin/env python
"""
推理模块实验入口 — 支持批量推理、超边贡献分析、RAG 基线对比

用法:
    # 单条查询 (完整超图)
    python reasoning_cli.py --query "Does microgravity cause bone loss?" --kg data/final/kg_global_Q8.json

    # 批量查询（从文件读取）
    python reasoning_cli.py --batch --queries queries.txt --kg data/final/kg_global_Q8.json --output results.csv

    # 超边贡献对比（自动剥离超边）
    python reasoning_cli.py --batch --queries queries.txt --kg data/final/kg_global_Q8.json --compare-hyperedge --output results.csv

    # RAG 基线（纯向量检索，不查图） 
    python reasoning_cli.py --rag --query "Does microgravity cause bone loss?" --top-k 5
    python reasoning_cli.py --batch --rag --queries queries.txt --top-k 5 --output rag_results.csv

    # ReAct 联网检索基线（表 6「联网检索」列）
    python reasoning_cli.py --web --query "Does microgravity cause bone loss?" --output output/web_react.json
    python reasoning_cli.py --web --batch --queries queries.txt --provider siliconflow --output output/web_react.json

    # 假说生成 + 外部知识库断言核验
    python reasoning_cli.py --query "Does microgravity cause bone loss?" --kg data/final/kg_global_Q8.json --cross-validate

    # 详细模式
    python reasoning_cli.py --query "What drugs can treat osteoporosis?" --kg data/final/kg_global_Q8.json --verbose --output result.json
"""

import os
import sys
import json
import asyncio
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from dataclasses import asdict, is_dataclass
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("LLM_PROVIDER", "local")

try:
    from agent.reasoning import ReasoningOrchestrator
    from agent.llm_factory import LLMFactory
    from agent.core.dedup import EmbeddingCache
except ImportError as e:
    print(f"Failed to import reasoning modules: {e}")
    print("Make sure you are running from the project root directory.")
    sys.exit(1)

# ----------------------------- RAG 实现 -----------------------------

def jsonable(obj: Any) -> Any:
    """递归把 dataclass / 自定义对象转成可 `json.dump` 的结构。

    单条模式下 `json.dump(result)` 直接抛
    ``TypeError: Object of type BinaryHypothesis is not JSON serializable`` ——
    ``execution_result.supported_assertions`` 里装的是断言 dataclass。
    FastAPI 那条通路有 `jsonable_encoder` 兜着，命令行没有，所以在这里统一收口：
    凡是带 `to_dict()` 或 dataclass 的，一律转成普通 dict 再输出。
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        try:
            return jsonable(to_dict())
        except Exception:  # noqa: BLE001 - 兜底成字符串，别让写盘失败
            pass
    if is_dataclass(obj) and not isinstance(obj, type):
        try:
            return jsonable(asdict(obj))
        except Exception:  # noqa: BLE001
            pass
    return str(obj)


class SimpleRAG:
    """基于缓存摘要的简单 RAG 实现，作为 Table 6 的向量检索基线"""

    def __init__(self, llm_factory: LLMFactory, top_k: int = 5, source: str = "auto"):
        """
        Args:
            source: 检索语料来源
                - ``summary``：只用 ``data/processed/summaries/``（语义压缩后的摘要）
                - ``chunk``  ：只用 ``data/processed/chunks/``（原始分块）
                - ``auto``   ：优先摘要；摘要为空时自动回退到分块
        """
        self.llm_factory = llm_factory
        self.top_k = top_k
        self.source = source
        self.summaries = []          # 所有检索文本
        self.metadatas = []          # 对应的元数据（源文件、块索引）
        self.embeddings = None       # numpy 矩阵 (N, dim)
        self._embedding_cache = EmbeddingCache()
        self._initialized = False
        self._loaded_source = ""

    def _load_from_summaries(self) -> int:
        summary_dir = ROOT_DIR / "data" / "processed" / "summaries"
        if not summary_dir.exists():
            return 0
        files = list(summary_dir.glob("*_summaries.json"))
        count = 0
        for f in files:
            try:
                with open(f, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
                for item in data.get("summaries", []):
                    text = item.get("summary", "")
                    if text and len(text) > 10:
                        self.summaries.append(text)
                        self.metadatas.append({
                            "source_file": f.stem,
                            "chunk_index": item.get("chunk_index", -1),
                            "origin": "summary",
                        })
                        count += 1
            except Exception as e:
                print(f"[RAG] 读取 {f.name} 失败: {e}")
        return count

    def _load_from_chunks(self) -> int:
        """回退语料：直接使用分块文本（摘要缓存为空时）。"""
        chunk_dir = ROOT_DIR / "data" / "processed" / "chunks"
        if not chunk_dir.exists():
            return 0
        files = [p for p in chunk_dir.glob("*_chunks.json")]
        count = 0
        for f in files:
            try:
                with open(f, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
                chunks = data.get("chunks") or data.get("items") or []
                for item in chunks:
                    if isinstance(item, str):
                        text, idx = item, -1
                    elif isinstance(item, dict):
                        text = item.get("text") or item.get("content") or ""
                        idx = item.get("chunk_index", item.get("index", -1))
                    else:
                        continue
                    text = (text or "").strip()
                    # 截断过长分块，避免上下文超限
                    if len(text) > 25:
                        self.summaries.append(text[:2000])
                        self.metadatas.append({
                            "source_file": f.stem,
                            "chunk_index": idx,
                            "origin": "chunk",
                        })
                        count += 1
            except Exception as e:
                print(f"[RAG] 读取 {f.name} 失败: {e}")
        return count

    def _load_summaries(self):
        """按 ``source`` 策略加载检索语料。"""
        self.summaries = []
        self.metadatas = []

        n_sum = 0
        n_chunk = 0
        if self.source in ("summary", "auto"):
            n_sum = self._load_from_summaries()
        if self.source in ("chunk", "auto") and (self.source == "chunk" or n_sum == 0):
            if n_sum == 0 and self.source == "auto":
                print("[RAG] 未找到摘要缓存，回退到原始分块语料")
            n_chunk = self._load_from_chunks()

        self._loaded_source = (
            "summary" if n_sum and not n_chunk else ("chunk" if n_chunk else "none")
        )
        if not self.summaries:
            print(f"[RAG] 警告: 未加载到任何检索语料 "
                  f"(summaries={n_sum}, chunks={n_chunk})")
            print("       请确认 data/processed/summaries/ 或 data/processed/chunks/ 下有数据")
        else:
            print(f"[RAG] 加载了 {len(self.summaries)} 条检索文本（来源: {self._loaded_source}）")

    def _build_index(self):
        """构建向量索引（带本地缓存）"""
        if self._initialized:
            return
        if not self.summaries:
            self._load_summaries()
        if not self.summaries:
            print("[RAG] 没有摘要数据，无法构建索引")
            return

        print(f"[RAG] 正在为 {len(self.summaries)} 条文本构建向量索引...")

        embedding_client = self.llm_factory.create_embedding()
        # 缓存键包含来源、条数与内容指纹，避免语料变化后误用旧索引
        import hashlib as _hashlib
        fp = _hashlib.md5()
        fp.update(self._loaded_source.encode())
        fp.update(str(len(self.summaries)).encode())
        for t in self.summaries[:20] + self.summaries[-20:]:
            fp.update(t[:200].encode("utf-8", "ignore"))
        cache_key = f"rag_index_{self._loaded_source}_{fp.hexdigest()[:12]}"
        cached = self._embedding_cache.get(cache_key)

        if cached:
            print("[RAG] 从缓存加载向量索引...")
            self.embeddings = np.array(cached, dtype=np.float32)
            # 归一化
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1e-8
            self.embeddings = self.embeddings / norms
            self._initialized = True
            return

        # 批量计算嵌入（分批避免 OOM）
        batch_size = 32
        all_embeds = []
        for i in range(0, len(self.summaries), batch_size):
            batch = self.summaries[i:i+batch_size]
            try:
                embeds = embedding_client.embed_documents(batch)
                all_embeds.extend(embeds)
            except AttributeError:
                # 降级为逐个嵌入
                for t in batch:
                    all_embeds.append(embedding_client.embed_query(t))
            if (i + batch_size) % 128 == 0:
                print(f"[RAG] 向量化进度: {i+len(batch)}/{len(self.summaries)}")

        self.embeddings = np.array(all_embeds, dtype=np.float32)
        # L2 归一化
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        self.embeddings = self.embeddings / norms

        # 缓存
        self._embedding_cache.set(cache_key, self.embeddings.tolist())
        print(f"[RAG] 向量索引构建完成，共 {len(self.embeddings)} 条")
        self._initialized = True

    def retrieve(self, query: str) -> List[Dict]:
        """检索最相关的 top_k 摘要"""
        if not self._initialized:
            self._build_index()
        if self.embeddings is None or len(self.embeddings) == 0:
            return []

        embedding_client = self.llm_factory.create_embedding()
        q_vec = np.array(embedding_client.embed_query(query), dtype=np.float32)
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-8)

        # 余弦相似度（已归一化，直接点积）
        similarities = np.dot(self.embeddings, q_vec)

        # 取 top_k
        top_indices = np.argsort(similarities)[-self.top_k:][::-1]

        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:  # 阈值，避免乱匹配
                results.append({
                    "text": self.summaries[idx],
                    "metadata": self.metadatas[idx],
                    "score": float(similarities[idx])
                })
        return results

    async def answer(self, query: str) -> Dict:
        """执行 RAG：检索 + LLM 生成"""
        docs = self.retrieve(query)

        if not docs:
            return {
                "query": query,
                "answer": "未找到相关上下文。",
                "contexts": [],
                "error": "No relevant contexts found"
            }

        # 构建上下文
        context_text = "\n\n---\n\n".join([
            f"[来源: {d['metadata'].get('source_file', 'unknown')}]\n{d['text']}"
            for d in docs
        ])

        prompt = f"""Answer the question from the literature passages below.
Say so when the passages hold nothing relevant.

Passages:
{context_text}

Question:
{query}

Answer requirements:
1. Answer in Chinese, concisely and accurately.
2. List the key entities.
3. Output structured assertions, in the same format the knowledge graph methods use:
   - binary: {{"kind": "binary", "head": "head entity", "relation": "relation", "tail": "tail entity"}}
   - hyperedge: {{"kind": "hyperedge", "entities": ["entity 1", "entity 2", "entity 3"], "description": "higher-order relation"}}
   A hyperedge covers three or more entities taking part in one process and is always one
   assertion, never a set of entity pairs.
4. End with one JSON line, not inside a code block:
   {{"answer": "...", "entities": ["..."], "assertions": [{{"kind": "binary", "head": "A", "relation": "inhibits", "tail": "B"}}]}}
"""

        try:
            llm = self.llm_factory.create(temperature=0.0)
            response = await llm.ainvoke(prompt)
            answer = response.content
            from agent.validation.assertion import parse_assertions
            from agent.reasoning.json_utils import extract_json_object

            payload = extract_json_object(answer) or {}
            return {
                "query": query,
                "answer": answer,
                "assertions": [a.to_dict() for a in parse_assertions(payload)],
                "contexts": docs,
                "error": None
            }
        except Exception as e:
            return {
                "query": query,
                "answer": f"LLM 调用失败: {e}",
                "assertions": [],
                "contexts": docs,
                "error": str(e)
            }


# ----------------------------- 原有函数 -----------------------------

def load_kg(kg_path: Path) -> Dict:
    if not kg_path.exists():
        raise FileNotFoundError(f"KG file not found: {kg_path}")
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg_data = json.load(f)
    return {
        "knowledge_nodes": kg_data.get("knowledge_nodes", []),
        "binary_relations": kg_data.get("binary_relations", []),
        "hyperedges": kg_data.get("hyperedges", []),
    }


def strip_hyperedges(kg_data: Dict) -> Dict:
    return {
        "knowledge_nodes": kg_data.get("knowledge_nodes", []),
        "binary_relations": kg_data.get("binary_relations", []),
        "hyperedges": [],
    }


def load_queries(file_path: Path) -> List[str]:
    if not file_path.exists():
        raise FileNotFoundError(f"Queries file not found: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        queries = [line.strip() for line in f if line.strip()]
    return queries


# ----------------------------- 实验运行器 -----------------------------

class ReasoningExperiment:
    def __init__(
        self,
        kg_path: Path,
        max_iterations: int = 3,
        assertion_threshold: float = 0.6,
        verbose: bool = False,
        cross_validate: bool = False,
        provider: Optional[str] = None,
        rag_source: str = "auto",
        internal_verify: bool = False,
        internal_concurrency: int = 3,
        mechanism_retrieval: Optional[bool] = None,
        mechanism_retrieval_tool_calls: Optional[int] = None,
        mechanism_retrieval_web_search: Optional[bool] = None,
    ):
        self.kg_path = kg_path
        self.max_iterations = max_iterations
        self.assertion_threshold = assertion_threshold
        self.verbose = verbose
        self.cross_validate = cross_validate
        self.rag_source = rag_source
        self.internal_verify = internal_verify
        self.internal_concurrency = internal_concurrency
        # 生成前机制证据检索：图谱分子层靠它补，生成器与核验者共用一套工具。
        self.mechanism_retrieval = mechanism_retrieval
        self.mechanism_retrieval_tool_calls = mechanism_retrieval_tool_calls
        self.mechanism_retrieval_web_search = mechanism_retrieval_web_search
        self.llm_factory = LLMFactory(provider=provider) if provider else LLMFactory()
        self.kg_data = load_kg(kg_path)
        self.kg_hyper = self.kg_data
        self.kg_no_hyper = strip_hyperedges(self.kg_data)

    async def run_rag(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """运行 RAG 基线"""
        rag = SimpleRAG(self.llm_factory, top_k=top_k, source=self.rag_source)
        result = await rag.answer(query)
        return {
            "query": query,
            "rag_result": result,
            "use_hyperedge": False,
            "is_rag": True,
        }

    async def run_single(
        self,
        query: str,
        use_hyperedge: bool = True,
    ) -> Dict[str, Any]:
        kg_data = self.kg_hyper if use_hyperedge else self.kg_no_hyper
        orchestrator = ReasoningOrchestrator(
            llm_factory=self.llm_factory,
            kg_data=kg_data,
            max_iterations=self.max_iterations,
            assertion_threshold=self.assertion_threshold,
            external_validation=self.cross_validate,
            internal_verification=self.internal_verify,
            internal_concurrency=self.internal_concurrency,
            mechanism_retrieval=self.mechanism_retrieval,
            mechanism_retrieval_tool_calls=self.mechanism_retrieval_tool_calls,
            mechanism_retrieval_web_search=self.mechanism_retrieval_web_search,
        )
        result = await orchestrator.reason(query)
        exec_result = result.get("execution_result", {})
        matched_entities = exec_result.get("matched_entities", [])
        assertion_support_rate = exec_result.get("assertion_support_rate", 0.0)
        confidence = exec_result.get("confidence", 0.0)
        internal = exec_result.get("internal_verification") or {}

        cv = result.get("external_validation") or {}

        # 收口成纯 dict/标量：supported_assertions 里是断言 dataclass，
        # 直接交给 json.dump 会 TypeError（命令行没有 FastAPI 的 jsonable_encoder）。
        return jsonable({
            "query": query,
            "use_hyperedge": use_hyperedge,
            "matched_entities": matched_entities,
            "assertion_support_rate": assertion_support_rate,
            "n_assertions": exec_result.get("n_assertions", 0),
            "n_supported": exec_result.get("n_supported", 0),
            "internal_verification": internal,
            "diagnoses": exec_result.get("diagnoses", []),
            "agent_checked": internal.get("n_checked_by_agent"),
            "agent_auto_exact": internal.get("n_auto_exact"),
            "confidence": confidence,
            "iterations": result.get("stats", {}).get("iterations", 0),
            "elapsed_seconds": result.get("stats", {}).get("elapsed_seconds", 0.0),
            "is_observed_match": bool(exec_result.get("matched_binary")) or bool(exec_result.get("matched_hyperedges")),
            "matched_binary_count": len(exec_result.get("matched_binary", [])),
            "matched_hyperedge_count": len(exec_result.get("matched_hyperedges", [])),
            "nl_summary": result.get("nl", ""),
            "hypothesis": result.get("hypothesis", {}),
            "external_validation": cv,
            "external_assertion_support_rate": cv.get("external_assertion_support_rate"),
            "external_n_supported": cv.get("n_supported"),
            "external_n_assertions": cv.get("n_assertions"),
            "mechanism_retrieval": result.get("mechanism_retrieval") or {"enabled": False},
            # 生成侧开卷度：决定"外部断言支持率"能否被当作对生成的独立检验
            "generation_external_access": bool(result.get("generation_external_access")),
            "intent": result.get("intent") or {},
            "raw_result": result,
        })

    async def run_batch(
        self,
        queries: List[str],
        use_hyperedge: bool = True,
        rag_mode: bool = False,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        results = []
        total = len(queries)

        from tqdm import tqdm
        pbar = tqdm(total=total, desc="推理进度", disable=not self.verbose)

        for i, query in enumerate(queries):
            if self.verbose:
                print(f"\n[{i+1}/{total}] Query: {query}")

            if rag_mode:
                result = await self.run_rag(query, top_k)
                result["query_index"] = i
                result["is_rag"] = True
            else:
                result = await self.run_single(query, use_hyperedge)
                result["query_index"] = i
                result["is_rag"] = False

            results.append(result)
            if self.verbose:
                if rag_mode:
                    print(f"  RAG 回答: {result.get('rag_result', {}).get('answer', '')[:100]}...")
                else:
                    print(f"  内部断言支持率: {result['assertion_support_rate']:.2%}"
                          f" ({result['n_supported']}/{result['n_assertions']})")
            pbar.update(1)

        pbar.close()
        return results

    async def run_comparison(
        self,
        queries: List[str],
    ) -> Tuple[List[Dict], List[Dict]]:
        print(f"\n{'='*60}")
        print("Running comparison: WITH hyperedges vs WITHOUT hyperedges")
        print(f"{'='*60}")
        print(f"Queries: {len(queries)}")
        print(f"Max iterations: {self.max_iterations}")
        print(f"Assertion support threshold: {self.assertion_threshold}")
        print(f"{'='*60}\n")

        print("[Phase 1] Running with hyperedges...")
        with_hyper = await self.run_batch(queries, use_hyperedge=True)
        print("\n[Phase 2] Running without hyperedges (binary-only)...")
        no_hyper = await self.run_batch(queries, use_hyperedge=False)
        return with_hyper, no_hyper


# ----------------------------- 导出函数 -----------------------------

def export_results_csv(results: List[Dict], output_path: Path, experiment_name: str = "reasoning"):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_index", "query", "use_hyperedge", "is_rag",
        "assertion_support_rate", "n_assertions", "n_supported", "confidence",
        "iterations", "elapsed_seconds",
        "matched_binary_count", "matched_hyperedge_count",
        "is_observed_match",
        "agent_checked", "agent_auto_exact",
        "external_assertion_support_rate", "external_n_supported", "external_n_assertions",
    ]
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    print(f"CSV results saved to: {output_path}")


def export_comparison_report(with_hyper: List[Dict], no_hyper: List[Dict], output_path: Path,
                             assertion_threshold: float = 0.6):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def compute_stats(results: List[Dict]) -> Dict:
        n = len(results)
        if n == 0:
            return {}
        rates = [r["assertion_support_rate"] for r in results]
        ext_rates = [r["external_assertion_support_rate"] for r in results
                     if r.get("external_assertion_support_rate") is not None]
        return {
            "count": n,
            "assertion_support_rate_mean": sum(rates) / n,
            "confidence_mean": sum(r["confidence"] for r in results) / n,
            "iterations_mean": sum(r["iterations"] for r in results) / n,
            "assertion_support_rate_min": min(rates),
            "assertion_support_rate_max": max(rates),
            "num_achieved_threshold": sum(
                1 for r in results if r["assertion_support_rate"] >= assertion_threshold
            ),
            "num_complete_match": sum(1 for r in results if r["assertion_support_rate"] >= 0.99),
            # 外部断言支持率（仅在启用 --cross-validate 时有值）
            "external_assertion_support_rate": (
                sum(ext_rates) / len(ext_rates) if ext_rates else None
            ),
        }

    stats_with = compute_stats(with_hyper)
    stats_no = compute_stats(no_hyper)
    gain = None
    if stats_with and stats_no:
        gain = {
            "assertion_support_rate_gain": (
                stats_with["assertion_support_rate_mean"]
                - stats_no["assertion_support_rate_mean"]
            ),
            "assertion_support_rate_gain_pct": (
                (stats_with["assertion_support_rate_mean"]
                 - stats_no["assertion_support_rate_mean"])
                / max(stats_no["assertion_support_rate_mean"], 0.001) * 100
            ),
            "threshold_improvement": stats_with["num_achieved_threshold"] - stats_no["num_achieved_threshold"],
        }

    report = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "max_iterations": 3,
            "assertion_threshold": assertion_threshold,
            "num_queries": len(with_hyper),
        },
        "with_hyperedge": {"summary": stats_with, "details": with_hyper},
        "without_hyperedge": {"summary": stats_no, "details": no_hyper},
        "gain": gain,
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Comparison report saved to: {output_path}")

    if stats_with and stats_no:
        print("\n" + "=" * 60)
        print("COMPARISON SUMMARY")
        print("=" * 60)
        print(f"\n{'Metric':<28} {'With Hyperedges':<18} {'Without Hyperedges':<18} {'Gain':<15}")
        print("-" * 82)
        print(f"{'Assertion support rate':<28} {stats_with['assertion_support_rate_mean']:.3f}"
              f"{' '*12} {stats_no['assertion_support_rate_mean']:.3f}"
              f"{' '*12} {gain['assertion_support_rate_gain']:+.3f}"
              f" ({gain['assertion_support_rate_gain_pct']:+.1f}%)")
        print(f"{'Iterations (mean)':<28} {stats_with['iterations_mean']:.2f}"
              f"{' '*12} {stats_no['iterations_mean']:.2f}")
        print(f"{'Achieved threshold':<28} {stats_with['num_achieved_threshold']:>2}/{len(with_hyper)}"
              f"{' '*12} {stats_no['num_achieved_threshold']:>2}/{len(no_hyper)}"
              f"{' '*12} +{gain['threshold_improvement']}")
        cw, cn = (stats_with.get("external_assertion_support_rate"),
                  stats_no.get("external_assertion_support_rate"))
        if cw is not None and cn is not None:
            print(f"{'External assertion support':<28} {cw:<18.3f} {cn:<18.3f} {cw - cn:+.3f}")
        print("=" * 60)


# ----------------------------- 主入口 -----------------------------

async def main():
    parser = argparse.ArgumentParser(
        description="Hypothesis reasoning experiment harness + RAG baseline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 单条查询 (完整超图)
  python reasoning_cli.py --query "Does microgravity cause bone loss?" --kg data/final/kg_global_Q8.json

  # RAG 基线 (纯向量检索，不查图)
  python reasoning_cli.py --rag --query "Does microgravity cause bone loss?" --top-k 5

  # 批量 RAG
  python reasoning_cli.py --batch --rag --queries queries.txt --top-k 5 --output rag_results.csv

  # 超边贡献对比
  python reasoning_cli.py --batch --queries queries.txt --kg data/final/kg_global_Q8.json --compare-hyperedge --output results.csv
        """
    )

    parser.add_argument("--query", "-q", type=str, help="Single natural language query")
    parser.add_argument("--batch", action="store_true", help="Batch mode: read queries from file")
    parser.add_argument("--queries", "-Q", type=str, help="Path to queries file (one query per line)")
    parser.add_argument("--kg", "-k", type=str, default="data/final/kg_global_agent.json", help="Path to KG JSON file")
    parser.add_argument("--compare-hyperedge", action="store_true", help="Run comparison with and without hyperedges")
    parser.add_argument("--iterations", "-i", type=int, default=3, help="Maximum reasoning iterations (default: 3)")
    parser.add_argument("--threshold", "-t", type=float, default=0.6, help="内部断言支持率达标阈值，达到即终止迭代（默认: 0.6）")
    parser.add_argument("--output", "-o", type=str, default="output/reasoning_result.json", help="Output path for results (JSON or CSV)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print detailed output")

    # ====== 新增 RAG 参数 ======
    parser.add_argument("--rag", action="store_true", help="Use pure vector retrieval (RAG) baseline, no KG query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top chunks to retrieve for RAG (default: 5)")
    parser.add_argument("--rag-source", choices=["auto", "summary", "chunk"], default="auto",
                        help="RAG 检索语料来源：auto（摘要优先，缺失回退分块）/ summary / chunk")

    # ====== 新增：外部断言核验（ReAct 智能体 + 外部知识库） ======
    parser.add_argument("--cross-validate", action="store_true",
                        help="对生成的假说做外部断言核验（ReAct 智能体调用 BioPortal / Open Targets / "
                             "DGIdb / STRING / Europe PMC / 外部超图）")
    parser.add_argument("--internal-verify", action="store_true",
                        help="用内部核验智能体复核断言（知识超图 + 原文分块）：精确命中的二元关系直接算支持，"
                             "其余二元关系与全部超边逐条由智能体判定并给出诊断意见")
    parser.add_argument("--internal-concurrency", type=int, default=3,
                        help="内部核验并发（默认 3）")

    # ====== 生成前机制证据检索（把核验者的工具公开给生成器） ======
    parser.add_argument("--mechanism-retrieval", dest="mechanism_retrieval",
                        action="store_true", default=None,
                        help="生成假说前先检索一轮分子机制证据（与核验同一套工具：知识超图 / "
                             "文献 / 联网），并把检索结果注入生成提示词。不传时按 "
                             "config/pipeline.yaml 的 reasoning.mechanism_retrieval.enabled 决定")
    parser.add_argument("--no-mechanism-retrieval", dest="mechanism_retrieval",
                        action="store_false", default=None,
                        help="关闭生成前机制证据检索（无检索对照臂）")
    parser.add_argument("--mechanism-retrieval-tool-calls", type=int, default=None,
                        help="机制检索的工具调用次数上限（默认取配置，8；提示词要求至少 3 次）")
    parser.add_argument("--no-mechanism-web", action="store_true", default=None,
                        help="机制检索禁用通用联网检索（只用图谱与文献）")

    # ====== 新增：ReAct 联网检索基线 ======
    parser.add_argument("--web", action="store_true",
                        help="使用 ReAct 联网检索基线（Tavily + PubMed + 外部知识图谱）而非知识图谱推理")
    parser.add_argument("--web-iterations", type=int, default=8,
                        help="ReAct 基线的最大迭代轮次（默认 8）")
    parser.add_argument("--provider", type=str, default=None,
                        help="LLM 提供商覆盖: local / icompify / siliconflow")

    args = parser.parse_args()

    # -------------------- ReAct 联网检索基线 --------------------
    if args.web:
        if not (args.query or args.batch):
            print("ERROR: --web 需要 --query 或 --batch --queries")
            sys.exit(1)
        try:
            from agent.baselines import WebSearchAgent
        except ImportError as e:
            print(f"ERROR: 联网检索基线不可用: {e}")
            sys.exit(1)

        queries = ([args.query] if args.query
                   else load_queries(Path(args.queries)))
        print(f"[联网检索基线] {len(queries)} 个问题，ReAct 最大轮次 {args.web_iterations}")

        factory = LLMFactory(provider=args.provider) if args.provider else LLMFactory()
        web_agent = WebSearchAgent(
            llm_factory=factory, max_iterations=args.web_iterations
        )
        results = []
        for i, q in enumerate(queries):
            print(f"\n[{i+1}/{len(queries)}] {q}")
            r = await web_agent.answer(q)
            print(f"  工具调用 {r.n_tool_calls} 次 / {r.elapsed_seconds}s"
                  + (f" / ERR {r.error}" if r.error else ""))
            print(f"  工具: {[s.get('tool') for s in r.steps if s.get('type') == 'tool_call']}")
            print(f"  回答: {(r.answer or '')[:200]}...")
            results.append(r.to_dict())

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n结果已保存: {output_path}")
        print("提示：用 scripts/evaluate_comparison.py 核验这些回答输出的断言，"
              "并按论文表 6 的口径统计外部断言支持率。")
        return

    if args.rag and not args.kg:
        print("[提示] RAG 模式不需要 KG 文件，忽略 --kg 参数")

    kg_path = Path(args.kg) if not args.rag else None
    if not args.rag and (not kg_path or not kg_path.exists()):
        print(f"ERROR: KG file not found: {kg_path}")
        sys.exit(1)

    try:
        # -------------------- RAG 单条/批量模式 --------------------
        if args.rag:
            llm_factory = LLMFactory()
            rag = SimpleRAG(llm_factory, top_k=args.top_k, source=args.rag_source)

            if args.batch:
                if not args.queries:
                    print("ERROR: --queries required for batch RAG mode")
                    sys.exit(1)
                queries = load_queries(Path(args.queries))
                print(f"Loaded {len(queries)} queries for RAG")
                results = []
                for i, q in enumerate(queries):
                    print(f"[{i+1}/{len(queries)}] RAG query: {q}")
                    res = await rag.answer(q)
                    results.append({
                        "query_index": i,
                        "query": q,
                        "answer": res.get("answer"),
                        "contexts": res.get("contexts"),
                        "error": res.get("error"),
                    })
                output_path = Path(args.output)
                if output_path.suffix == '.csv':
                    # 导出 CSV
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(output_path, 'w', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=["query_index", "query", "answer", "error"])
                        writer.writeheader()
                        for r in results:
                            writer.writerow({
                                "query_index": r["query_index"],
                                "query": r["query"],
                                "answer": r["answer"],
                                "error": r["error"]
                            })
                    print(f"RAG results saved to: {output_path}")
                else:
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
                    print(f"RAG results saved to: {output_path}")
                return

            if not args.query:
                print("ERROR: --query required for single RAG mode")
                sys.exit(1)

            res = await rag.answer(args.query)
            print("\n" + "=" * 60)
            print("RAG 回答")
            print("=" * 60)
            print(f"\n[Query]\n  {args.query}")
            print(f"\n[Answer]\n  {res.get('answer')}")
            print(f"\n[Retrieved Contexts ({len(res.get('contexts', []))})]")
            for i, ctx in enumerate(res.get('contexts', [])[:3]):
                print(f"  [{i+1}] Score: {ctx.get('score', 0):.3f}")
                print(f"      Source: {ctx.get('metadata', {}).get('source_file', 'unknown')}")
                print(f"      Text: {ctx.get('text', '')[:150]}...")
            if args.output:
                with open(Path(args.output), 'w', encoding='utf-8') as f:
                    json.dump(res, f, ensure_ascii=False, indent=2)
                print(f"\nResult saved to: {args.output}")
            return

        # -------------------- 原有推理模式 (完整图 / 纯二元 / 对比) --------------------
        experiment = ReasoningExperiment(
            kg_path=kg_path,
            max_iterations=args.iterations,
            assertion_threshold=args.threshold,
            verbose=args.verbose,
            cross_validate=args.cross_validate,
            provider=args.provider,
            internal_verify=args.internal_verify,
            internal_concurrency=args.internal_concurrency,
            mechanism_retrieval=args.mechanism_retrieval,
            mechanism_retrieval_tool_calls=args.mechanism_retrieval_tool_calls,
            mechanism_retrieval_web_search=(
                None if args.no_mechanism_web is None else not args.no_mechanism_web
            ),
        )

        if args.batch:
            if not args.queries:
                print("ERROR: --queries required for batch mode")
                sys.exit(1)
            queries = load_queries(Path(args.queries))
            print(f"Loaded {len(queries)} queries")

            if args.compare_hyperedge:
                with_hyper, no_hyper = await experiment.run_comparison(queries)
                output_path = Path(args.output)
                if output_path.suffix == '.json':
                    export_comparison_report(with_hyper, no_hyper, output_path)
                else:
                    csv_path = output_path.with_suffix('.csv') if output_path.suffix != '.csv' else output_path
                    with_hyper_csv = csv_path.parent / f"{csv_path.stem}_with_hyper.csv"
                    no_hyper_csv = csv_path.parent / f"{csv_path.stem}_no_hyper.csv"
                    export_results_csv(with_hyper, with_hyper_csv, "with_hyperedge")
                    export_results_csv(no_hyper, no_hyper_csv, "without_hyperedge")
                    print(f"\nComparison results saved to: {csv_path.parent}")
                    print(f"  With hyperedges: {with_hyper_csv.name}")
                    print(f"  Without hyperedges: {no_hyper_csv.name}")
                    json_path = csv_path.parent / f"{csv_path.stem}_report.json"
                    export_comparison_report(with_hyper, no_hyper, json_path,
                                             assertion_threshold=args.threshold)
            else:
                results = await experiment.run_batch(queries, use_hyperedge=True)
                output_path = Path(args.output)
                if output_path.suffix == '.csv':
                    export_results_csv(results, output_path, "batch")
                else:
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
                    print(f"Results saved to: {output_path}")
                if results:
                    rates = [r["assertion_support_rate"] for r in results]
                    print("\n" + "=" * 50)
                    print("BATCH SUMMARY")
                    print("=" * 50)
                    print(f"  Total queries: {len(results)}")
                    print(f"  Avg internal assertion support rate: {sum(rates)/len(rates):.3f}")
                    print(f"  Achieved threshold ({args.threshold}): "
                          f"{sum(1 for c in rates if c >= args.threshold)}/{len(results)}")
                    print("=" * 50)
            return

        # 单条模式
        if not args.query:
            print("ERROR: --query required for single mode")
            sys.exit(1)

        result = await experiment.run_single(args.query, use_hyperedge=True)
        output_path = Path(args.output)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"Result saved to: {output_path}")

        print("\n" + "=" * 60)
        print("REASONING RESULT")
        print("=" * 60)
        print("\n[Query]")
        print(f"  {result['query']}")
        print("\n[Execution Result]")
        print(f"  Internal assertion support rate: {result['assertion_support_rate']:.2%}"
              f" ({result['n_supported']}/{result['n_assertions']})")
        print(f"  Confidence:{result['confidence']:.3f}")
        print(f"  Iterations:{result['iterations']}")
        print(f"  Matched entities: {len(result['matched_entities'])}")
        if result['matched_entities']:
            print(f"  Matched: {', '.join(result['matched_entities'][:10])}")
        print("\n[Summary]")
        print(f"  {result['nl_summary'][:200]}...")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())