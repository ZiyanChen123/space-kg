"""
pipeline.py — 批量假说生成流水线（生成 → 外部断言核验 → 排序 → 导出）

导师需求（第 4 条）的完整落地：用户划定模糊范围 → 程序批量产出假说表 →
专家评分 / 实验同学挑选。

综合排序分 ``rank_score`` 的构造（可解释、可调权重）
---------------------------------------------------
    rank_score = 0.40 · internal_confidence
               + 0.35 · external_support
               + 0.15 · path_diversity
               + 0.10 · quality_score

- ``internal_confidence``：知识超图内部路径置信度（文献抽取可信度）
- ``external_support``   ：该假说断言是否获得外部知识库证据支持（0 或 1，
                           由 ReAct 外部核验智能体逐条判定）
- ``path_diversity``     ：机制锚点多样性（不同锚点的个数归一化）
- ``quality_score``      ：涉及实体的三维质量分均值

四项均在 [0,1]，权重和为 1，因此 ``rank_score ∈ [0,1]``，便于跨批次比较。
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..logging_utils import make_progress
from ..reasoning.kg_interface import KGInterface
from ..validation.assertion import assertions_from_hypothesis
from ..validation.external_verifier import ExternalAssertionVerifier
from .exporter import export_all
from .generator import BatchHypothesisGenerator, HypothesisRecord

logger = logging.getLogger(__name__)

RANK_WEIGHTS = {
    "internal_confidence": 0.40,
    "external_support": 0.35,
    "path_diversity": 0.15,
    "quality": 0.10,
}


class BatchHypothesisPipeline:
    """批量假说流水线。"""

    def __init__(
        self,
        kg: KGInterface,
        llm_factory: Optional[Any] = None,
        verifier: Optional[ExternalAssertionVerifier] = None,
        seed: int = 42,
    ):
        self.kg = kg
        self.llm_factory = llm_factory
        self.generator = BatchHypothesisGenerator(kg, llm_factory=llm_factory, seed=seed)
        self.verifier = verifier
        self._owns_verifier = False
        if self.verifier is None and self.llm_factory is not None:
            try:
                self.verifier = ExternalAssertionVerifier(llm_factory=self.llm_factory)
                self._owns_verifier = True
            except Exception as exc:
                logger.warning("[BatchPipeline] 外部核验智能体初始化失败: %s", exc)
                self.verifier = None

    # ------------------------------------------------------------------
    async def run(
        self,
        target_count: int = 150,
        quotas: Optional[Dict[str, int]] = None,
        keywords: Optional[Sequence[str]] = None,
        scope_text: str = "",
        include_llm: bool = False,
        llm_count: int = 20,
        validate_external: bool = True,
        max_validate: int = 200,
        out_dir: Optional[Path] = None,
        prefix: str = "batch",
        title: str = "批量假说清单",
        progress: bool = True,
        progress_cb: Optional[Any] = None,
    ) -> Dict[str, Any]:
        def _report(frac: float, msg: str) -> None:
            if progress_cb is None:
                return
            try:
                progress_cb(frac, msg)
            except Exception:
                pass

        # ---------- 1) 生成 ----------
        _report(0.02, "正在按范围检索种子实体并生成假说…")
        records = self.generator.generate_structural(
            target_count=target_count,
            quotas=quotas,
            keywords=keywords,
            scope_text=scope_text,
            progress=progress,
        )
        if include_llm:
            _report(0.30, "正在用 LLM 生成开放式假说…")
            try:
                llm_records = await self.generator.generate_with_llm(
                    target_count=llm_count, progress=progress
                )
                records.extend(llm_records)
            except Exception as exc:
                logger.warning("[BatchPipeline] LLM 通路失败（已跳过）: %s", exc)

        if not records:
            return {"n": 0, "records": [], "files": {}, "summary": {}}

        # 重编号，保证 hid 唯一
        for i, r in enumerate(records, 1):
            r.hid = f"H{i:04d}"

        # ---------- 2) 外部断言核验 ----------
        if validate_external and self.verifier is not None:
            _report(0.35, f"正在对 {min(len(records), max_validate)} 条假说做外部断言核验…")
            await self._validate(
                records[:max_validate], progress=progress, progress_cb=progress_cb
            )
        elif validate_external:
            logger.warning(
                "[BatchPipeline] 未提供 LLM 骨干，外部断言核验已跳过（rank_score 中该项按 0 计）"
            )

        # ---------- 3) 排序 ----------
        _report(0.90, "正在计算综合评分并排序…")
        self._rank(records)
        records.sort(key=lambda r: r.rank_score, reverse=True)

        # ---------- 4) 导出 ----------
        _report(0.96, "正在导出实验挑选表…")
        summary = self._summarize(records)
        files: Dict[str, str] = {}
        if out_dir is not None:
            files = {k: str(v) for k, v in export_all(
                records, Path(out_dir), prefix=prefix, title=title
            ).items()}
        _report(1.0, "完成")

        return {
            "n": len(records),
            "records": [r.to_dict() for r in records],
            "files": files,
            "summary": summary,
            "scope": {
                "quotas": quotas or {},
                "keywords": list(keywords or []),
                "scope_text": scope_text,
                "target_count": target_count,
                "include_llm": include_llm,
            },
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _record_assertion(rec: HypothesisRecord):
        """把一条批量假说记录转成待核验断言（超边整体一条，不拆对）。"""
        if rec.hypothesis_type == "binary":
            payload = {
                "kind": "binary",
                "head": rec.entities[0] if rec.entities else "",
                "relation": rec.relation or "may_associate_with",
                "tail": rec.entities[1] if len(rec.entities) > 1 else "",
                "confidence": rec.internal_confidence,
            }
        else:
            payload = {
                "kind": "hyperedge",
                "entities": list(rec.entities),
                "description": rec.description or rec.statement,
                "confidence": rec.internal_confidence,
            }
        items = assertions_from_hypothesis({
            "binary_relations": [payload] if rec.hypothesis_type == "binary" else [],
            "hyperedges": [payload] if rec.hypothesis_type != "binary" else [],
        })
        return items[0] if items else None

    async def _validate(
        self,
        records: Sequence[HypothesisRecord],
        progress: bool = True,
        progress_cb: Optional[Any] = None,
    ) -> None:
        verifier = self.verifier
        if verifier is None:
            return

        pairs = []
        for rec in records:
            assertion = self._record_assertion(rec)
            if assertion is not None:
                pairs.append((rec, assertion))

        bar = make_progress("外部断言核验", len(pairs), unit="条") if progress else None
        total = max(1, len(pairs))
        done = {"n": 0}

        sem = asyncio.Semaphore(3)

        async def _guarded(rec: HypothesisRecord, assertion) -> None:
            async with sem:
                try:
                    res = await verifier.verify(assertion)
                    rec.external_validation = res.to_dict()
                except Exception as exc:
                    logger.debug("[BatchPipeline] 外部核验失败 %s: %s", rec.hid, exc)
                    rec.external_validation = {
                        "judgment": "unsupported",
                        "supported": False,
                        "error": str(exc),
                    }
                done["n"] += 1
                if bar is not None:
                    try:
                        bar.update(1)
                    except Exception:
                        pass
                if progress_cb is not None:
                    try:
                        progress_cb(0.35 + 0.55 * done["n"] / total,
                                    f"外部断言核验 {done['n']}/{total}")
                    except Exception:
                        pass

        await asyncio.gather(*[_guarded(r, a) for r, a in pairs])
        if bar is not None:
            try:
                bar.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _rank(self, records: Sequence[HypothesisRecord]) -> None:
        for rec in records:
            support = 1.0 if (rec.external_validation or {}).get("supported") else 0.0
            diversity = min(1.0, len(set(rec.mechanism_anchors)) / 3.0)
            rec.rank_score = (
                RANK_WEIGHTS["internal_confidence"] * max(0.0, min(1.0, rec.internal_confidence))
                + RANK_WEIGHTS["external_support"] * support
                + RANK_WEIGHTS["path_diversity"] * diversity
                + RANK_WEIGHTS["quality"] * max(0.0, min(1.0, rec.quality_score))
            )

    # ------------------------------------------------------------------
    @staticmethod
    def _summarize(records: Sequence[HypothesisRecord]) -> Dict[str, Any]:
        if not records:
            return {}
        n = len(records)
        n_supported = sum(
            1 for r in records if (r.external_validation or {}).get("supported")
        )
        n_validated = sum(1 for r in records if r.external_validation)
        return {
            "n_hypotheses": n,
            "n_binary": sum(1 for r in records if r.hypothesis_type == "binary"),
            "n_hyperedge": sum(1 for r in records if r.hypothesis_type == "hyperedge"),
            "mean_internal_confidence": round(
                sum(r.internal_confidence for r in records) / n, 4),
            "n_externally_validated": n_validated,
            "n_externally_supported": n_supported,
            "external_assertion_support_rate": (
                round(n_supported / n_validated, 4) if n_validated else None
            ),
            "mean_rank_score": round(sum(r.rank_score for r in records) / n, 4),
            "n_mechanism_backed": sum(1 for r in records if r.mechanism_anchors),
        }


__all__ = ["BatchHypothesisPipeline", "RANK_WEIGHTS"]
