# -*- coding: utf-8 -*-
"""Dump formatting templates from the clean draft (UTF-8 output)."""
import json
from docx import Document
from lxml import etree

doc = Document("初稿.docx")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

lines = []
lines.append("== sections")
for s in doc.sections:
    lines.append(f"page {s.page_width.cm:.2f}x{s.page_height.cm:.2f} margins L{s.left_margin.cm:.2f} R{s.right_margin.cm:.2f} T{s.top_margin.cm:.2f} B{s.bottom_margin.cm:.2f}")

lines.append("== paragraphs")
for i, p in enumerate(doc.paragraphs):
    txt = p.text.strip().replace("\n", " ")
    ppr = p._p.find(W + "pPr")
    ppr_s = etree.tostring(ppr, encoding="unicode") if ppr is not None else ""
    ppr_s = ppr_s.split(">", 1)[1][:1200] if ppr_s else ""
    lines.append(f"[{i}] style={p.style.name} | {txt[:70]}")
    if i < 20 or p.style.name in ("Heading 1", "Heading 2", "Heading 3", "EndNote Bibliography Title"):
        lines.append("    pPr: " + ppr_s.replace("\n", ""))

lines.append("== tables")
lines.append(f"count={len(doc.tables)}")
for t in doc.tables[:2]:
    lines.append(etree.tostring(t._tbl, encoding="unicode")[:2500])

open(".analysis_tmp/template_dump.txt", "w", encoding="utf-8").write("\n".join(lines))
print("written")
