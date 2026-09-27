"""
exporter.py — 批量假说导出（实验挑选表 / 机器可读格式）

产出三类文件：

1. ``*_hypotheses.json``  —— 机器可读的完整记录（含证据与外部核验明细）
2. ``*_lab_selection.csv``  —— **候选挑选表**：只列可核对的字段（实体、锚点、
   内部置信度、外部核验结论、启发式排序分），供人工挑选，**不含任何自动生成的
   实验方案**
3. ``*_hypotheses.md``     —— **人类可读清单**（按排序分排序，含机制路径与外部证据）

关于"实验方案"为什么**没有**这一列
----------------------------------
本模块曾用一张 18 条的显式映射表（实体类型组合 → 实验方案/模型体系/工作量）填
``suggested_assay`` / ``model_system`` / ``lab_effort`` 三列。现在**整张表已删除**，
理由有两条，与"科学结论必须能被证据追溯"直接相关：

1. **它是规则表，不是推断**。一条 ``GENE + PROTEIN`` 的假说，无论问的是骨丢失还是
   辐射损伤，都会得到同一句"敲低/过表达后 Western blot"——那是查表结果，不是针对
   这个假说的实验设计。把它印在给做实验的人看的表里，等于让规则冒充判断。
2. **已经有了有据可查的替代路径**。真正需要实验设计的场景（单问题机制链条假说）
   由模型在**检索到的文献证据**上生成 ``experiment_design``，并强制给出
   ``falsifiable_if``（证伪条件）；那条通路的设计是可追溯、可反驳的，本文件不再
   重复造一份。

工作量估计（低/中/高）与优先级分档同理删除：它们由排序分阈值切出来，
而排序分本身是启发式的（见 ``generator.KEYWORD_*``），两层启发式叠加后
看起来像客观判断，实际没有依据。
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, Sequence

from .generator import HypothesisRecord

logger = logging.getLogger(__name__)


def _basic_columns(rec: HypothesisRecord) -> Dict[str, Any]:
    ev = rec.external_validation or {}
    return {
        "hid": rec.hid,
        "statement": rec.statement,
        "type": rec.hypothesis_type,
        "entities": "; ".join(rec.entities),
        "entity_types": "; ".join(t or "" for t in rec.entity_types),
        "relation": rec.relation or "",
        "mechanism_anchors": "; ".join(rec.mechanism_anchors),
        "internal_confidence": round(rec.internal_confidence, 4),
        "quality_score": round(rec.quality_score, 4),
        "novelty_class": rec.novelty,
        "external_judgment": ev.get("judgment", ""),
        "external_supported": ev.get("supported", ""),
        "external_n_evidence": ev.get("n_evidence", 0),
        "external_tools_used": "; ".join(ev.get("tools_used") or []),
        "external_reasoning": (ev.get("reasoning") or "")[:200],
        # 列名带 heuristic：这是抽样/排序用的启发式分数，**不是**论文指标，
        # 也不参与内部断言支持率、外部断言支持率与达标率。
        "rank_score_heuristic": round(rec.rank_score, 4),
        "generation_mode": rec.generation_mode,
        "scope": rec.scope,
    }


def export_hypotheses_json(records: Sequence[HypothesisRecord], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in records], f, ensure_ascii=False, indent=2)
    return path


def export_lab_selection_csv(records: Sequence[HypothesisRecord], path: Path) -> Path:
    """
    候选挑选表：**只列可核对的字段**，供人工挑选。

    没有 ``suggested_assay`` / ``lab_effort`` / ``priority`` 三列 —— 那是查表得到的
    实验方案、拍出来的工作量与按启发式分数切出来的优先级，见模块顶部说明。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "hid", "statement", "type", "entities", "entity_types", "mechanism_anchors",
        "internal_confidence", "quality_score", "novelty_class",
        "external_judgment", "external_supported", "external_n_evidence",
        "external_tools_used", "external_reasoning",
        "rank_score_heuristic", "generation_mode", "scope", "notes",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            row = _basic_columns(rec)
            row["notes"] = ""
            writer.writerow(row)
    return path


def export_markdown(records: Sequence[HypothesisRecord], path: Path, title: str = "批量假说清单") -> Path:
    """人类可读清单（按 rank_score 降序）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        f"- 假说总数：**{len(records)}**",
        f"- 生成模式：{sorted({r.generation_mode for r in records})}",
        "",
        "## 汇总统计",
        "",
    ]
    if records:
        n_bin = sum(1 for r in records if r.hypothesis_type == "binary")
        n_hyper = sum(1 for r in records if r.hypothesis_type == "hyperedge")
        n_validated = sum(1 for r in records if r.external_validation)
        n_supported = sum(
            1 for r in records if (r.external_validation or {}).get("supported")
        )
        mean_conf = sum(r.internal_confidence for r in records) / len(records)
        support_rate = (n_supported / n_validated) if n_validated else 0.0
        lines += [
            "| 指标 | 值 |",
            "|---|---|",
            f"| 二元关系假说 | {n_bin} |",
            f"| 超边假说 | {n_hyper} |",
            f"| 平均内部置信度 | {mean_conf:.3f} |",
            f"| 已外部核验假说 | {n_validated} / {len(records)} |",
            f"| 外部断言支持率 | {support_rate:.1%}（{n_supported}/{n_validated or 0}） |",
            "",
        ]

    lines += ["## 假说清单（按**启发式**排序分降序；该分数不是论文指标）", ""]
    for i, rec in enumerate(records, 1):
        ev = rec.external_validation or {}
        lines.append(f"### {i}. [{rec.hid}] {rec.statement}")
        lines.append("")
        lines.append(f"- 类型：`{rec.hypothesis_type}`　启发式排序分：**{rec.rank_score:.3f}**（非指标）　"
                     f"内部置信度：{rec.internal_confidence:.3f}")
        if rec.mechanism_anchors:
            lines.append(f"- 机制锚点：{'、'.join(rec.mechanism_anchors)}")
        if ev:
            verdict_zh = "外部有证据支持" if ev.get("supported") else "外部未见支持证据"
            lines.append(f"- 外部断言核验：**{verdict_zh}**"
                         f"（判定 {ev.get('judgment', '')}，"
                         f"置信 {float(ev.get('confidence') or 0):.2f}，"
                         f"工具 {', '.join(ev.get('tools_used') or []) or '—'}）")
            for s in (ev.get("evidence") or [])[:2]:
                lines.append(f"    - 证据〔{s.get('source', '')}〕：{str(s.get('detail', ''))[:180]}")
            if ev.get("reasoning"):
                lines.append(f"    - 判定依据：{str(ev['reasoning'])[:200]}")
        if rec.internal_evidence:
            ev = rec.internal_evidence[0]
            if ev.get("relation_1"):
                lines.append(f"- 证据路径：`{ev.get('relation_1')}`；`{ev.get('relation_2')}`")
            if ev.get("evidence_sentence"):
                lines.append(f"- 原文证据：“{ev['evidence_sentence'][:200]}”")
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def export_all(
    records: Sequence[HypothesisRecord],
    out_dir: Path,
    prefix: str = "batch",
    title: str = "批量假说清单",
) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    return {
        "json": export_hypotheses_json(records, out_dir / f"{prefix}_hypotheses.json"),
        "lab_csv": export_lab_selection_csv(records, out_dir / f"{prefix}_lab_selection.csv"),
        "markdown": export_markdown(records, out_dir / f"{prefix}_hypotheses.md", title=title),
    }


__all__ = [
    "export_hypotheses_json",
    "export_lab_selection_csv",
    "export_markdown",
    "export_all",
]
