"""Check drafts for phrasing and formatting issues."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HARD = {
    "自我贬低": [r"(?<!不)仅是", r"(?<!不)只是", r"一小步", r"尚不完善", r"能力有限", r"偏弱", r"较差"],
    "主动免责": [r"均不计入本文贡献", r"不参与构建判定", r"不具备概率语义",
                 r"统计口径为", r"只在实现细节中说明", r"不属于本文贡献"],
    "推卸责任": [r"由下游分析承担", r"不属于本文(?:的)?范围", r"不是本文的重点"],
    "浮夸排比": [r"可整体检索", r"可编排、可续跑", r"不仅[^。]{0,30}而且", r"既[^。]{0,20}又"],
    "符号": [r"——", r"；"],
}

WARN = {
    "对比/条件词（看上下文）": [r"而非", r"不足", r"无法", r"未", r"仅", r"只"],
    "数字千分位（论文可保留，公文需去掉）": [r"(?<=\d),(?=\d{3})"],
}

def load_text(path: Path) -> list[tuple[str, str]]:
    """返回 [(位置, 段落文本)]。"""
    if path.suffix.lower() == ".docx":
        from docx import Document

        doc = Document(str(path))
        out = [(f"段{i}", p.text) for i, p in enumerate(doc.paragraphs)]
        for ti, tb in enumerate(doc.tables):
            for ri, row in enumerate(tb.rows):
                for ci, cell in enumerate(row.cells):
                    out.append((f"表{ti}[{ri},{ci}]", cell.text))
        return out
    text = path.read_text(encoding="utf-8")
    return [(f"行{i}", line) for i, line in enumerate(text.splitlines(), 1)]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="docx / md / txt")
    ap.add_argument("--all", action="store_true", help="同时打印警告项")
    args = ap.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"文件不存在：{path}")
        return 2
    blocks = load_text(path)

    hard_total = 0
    for cat, pats in HARD.items():
        for pat in pats:
            rx = re.compile(pat)
            for loc, txt in blocks:
                for m in rx.finditer(txt):
                    hard_total += 1
                    s = max(0, m.start() - 24)
                    e = min(len(txt), m.end() + 24)
                    print(f"[硬违规/{cat}] {loc}: …{txt[s:e]}…")

    if args.all:
        for cat, pats in WARN.items():
            for pat in pats:
                rx = re.compile(pat)
                hits = 0
                for loc, txt in blocks:
                    for m in rx.finditer(txt):
                        if hits >= 5:
                            break
                        hits += 1
                        s = max(0, m.start() - 20)
                        e = min(len(txt), m.end() + 20)
                        print(f"[警告/{cat}] {loc}: …{txt[s:e]}…")

    print()
    if hard_total:
        print(f"结果：{hard_total} 处硬违规（必须清零）")
        return 1
    print("结果：硬违规 0 处")
    return 0

if __name__ == "__main__":
    sys.exit(main())