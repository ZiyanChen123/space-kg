"""SpaceOmicsBench 题库加载与格式对齐。

只做格式转换：外部题库 → 内部结构，并提供两个导出（一行一题、裁判评分表）。
某道题所需的证据是否在所用语料之内，属于研究判断，本模块不给结论。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BANK = ROOT / "data" / "SpaceOmicsBench" / "evaluation" / "llm" / "question_bank.json"
DEFAULT_CONTEXT_DIR = ROOT / "data" / "SpaceOmicsBench" / "evaluation" / "llm" / "data_context"


@dataclass
class BenchQuestion:
    """一道评测题。字段与题库一一对应，缺失的容错为空。"""

    id: str
    question: str
    modality: str = ""
    category: str = ""
    difficulty: str = ""
    key_facts: List[str] = field(default_factory=list)
    expected_reasoning: List[str] = field(default_factory=list)
    rubric: Dict[str, Any] = field(default_factory=dict)
    context_files: List[str] = field(default_factory=list)

    def context_paths(self, context_dir: Optional[Path] = None) -> List[Path]:
        base = Path(context_dir) if context_dir else DEFAULT_CONTEXT_DIR
        return [base / name for name in self.context_files]

    def to_scoring_record(self) -> Dict[str, Any]:
        """给裁判用的最小记录：题目 + 标准要点 + 逐题评分细则。"""
        return {
            "id": self.id,
            "question": self.question,
            "modality": self.modality,
            "difficulty": self.difficulty,
            "key_facts": self.key_facts,
            "rubric": self.rubric,
        }


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Iterable):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def load_question_bank(path: Optional[Path] = None) -> List[BenchQuestion]:
    """读题库。容忍人工改过的文件：缺少的键按空处理，未知键忽略。"""
    src = Path(path) if path else DEFAULT_BANK
    data = json.loads(src.read_text(encoding="utf-8"))
    raw = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        raise ValueError(f"题库结构不认识（没有 questions 数组）: {src}")

    out: List[BenchQuestion] = []
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        if not question:
            continue
        rubric = item.get("rubric")
        out.append(
            BenchQuestion(
                id=str(item.get("id") or f"Q{i:02d}"),
                question=question,
                modality=str(item.get("modality") or ""),
                category=str(item.get("category") or ""),
                difficulty=str(item.get("difficulty") or ""),
                key_facts=_as_list(item.get("ground_truth_key_facts")),
                expected_reasoning=_as_list(item.get("expected_reasoning")),
                rubric=rubric if isinstance(rubric, dict) else {},
                context_files=_as_list(item.get("data_context_files")),
            )
        )
    return out


def select(
    questions: List[BenchQuestion],
    modality: Optional[List[str]] = None,
    difficulty: Optional[List[str]] = None,
    ids: Optional[List[str]] = None,
) -> List[BenchQuestion]:
    """按模态/难度/编号筛题（纯属选取，不做证据判断）。"""

    def keep(q: BenchQuestion) -> bool:
        if modality and q.modality not in modality:
            return False
        if difficulty and q.difficulty not in difficulty:
            return False
        return not (ids and q.id not in ids)

    return [q for q in questions if keep(q)]


def write_queries(questions: List[BenchQuestion], out_path: Path) -> Path:
    """写成 evaluate_comparison.py --queries 需要的"一行一题"格式。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(q.question.replace("\n", " ").strip() for q in questions) + "\n",
        encoding="utf-8",
    )
    return out_path


def write_scoring_sheet(questions: List[BenchQuestion], out_path: Path) -> Path:
    """写成裁判用的评分表（题目 + 标准要点 + 逐题 rubric）。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"questions": [q.to_scoring_record() for q in questions]}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return out_path


def describe(questions: List[BenchQuestion]) -> Dict[str, Any]:
    """分布统计（搭框架时先看格式对不对，不做任何判断）。"""

    def count(key: str) -> Dict[str, int]:
        acc: Dict[str, int] = {}
        for q in questions:
            v = getattr(q, key) or "(空)"
            acc[v] = acc.get(v, 0) + 1
        return dict(sorted(acc.items(), key=lambda kv: (-kv[1], kv[0])))

    missing_ctx = sum(1 for q in questions if not q.context_files)
    ctx_hist: Dict[str, int] = {}
    for q in questions:
        ctx_hist[str(len(q.context_files))] = ctx_hist.get(str(len(q.context_files)), 0) + 1
    return {
        "总数": len(questions),
        "按模态": count("modality"),
        "按难度": count("difficulty"),
        "按题型": count("category"),
        "有标准要点": sum(1 for q in questions if q.key_facts),
        "有逐题细则": sum(1 for q in questions if q.rubric),
        "缺 context 清单": missing_ctx,
        "上下文文件数分布": dict(sorted(ctx_hist.items())),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SpaceOmicsBench 题库加载与格式对齐")
    ap.add_argument("--bank", default=str(DEFAULT_BANK))
    ap.add_argument("--stats", action="store_true", help="打印题库结构与字段完整性")
    ap.add_argument("--modality", nargs="*", default=None)
    ap.add_argument("--difficulty", nargs="*", default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--queries", default="", help="导出成一行一题（给 evaluate_comparison.py）")
    ap.add_argument("--scoring-sheet", default="", help="导出裁判用的评分表 JSON")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 题（调试用）")
    args = ap.parse_args()

    qs = load_question_bank(Path(args.bank))
    picked = select(qs, args.modality, args.difficulty, args.ids)
    if args.limit:
        picked = picked[: args.limit]

    if args.stats:
        print(json.dumps(describe(qs), ensure_ascii=False, indent=1))
        print("\n首题（对齐检查）:")
        print(json.dumps(qs[0].to_scoring_record(), ensure_ascii=False, indent=1)[:600])

    if args.queries:
        print(f"已导出题目 → {write_queries(picked, Path(args.queries))}（{len(picked)} 题）")
    if args.scoring_sheet:
        print(
            f"已导出评分表 → {write_scoring_sheet(picked, Path(args.scoring_sheet))}"
            f"（{len(picked)} 题）"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
