# -*- coding: utf-8 -*-
"""Validate the generated manuscript."""
import collections
import re
from docx import Document
from docx.oxml.ns import qn
from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
doc = Document("初稿_修改稿.docx")
body = doc.element.body

lines = []
paras = doc.paragraphs
lines.append(f"paragraphs={len(paras)} tables={len(doc.tables)} inline_shapes={len(doc.inline_shapes)}")

begins = doc.element.body.findall(".//" + f"{{{W}}}fldChar")
kinds = collections.Counter(fc.get(f"{{{W}}}fldCharType") for fc in begins)
lines.append(f"fldChar={dict(kinds)}")

instrs = [i.text for i in doc.element.body.findall(".//" + f"{{{W}}}instrText")]
cite_instr = [i for i in instrs if "EN.CITE" in i]
reflist = [i for i in instrs if "EN.REFLIST" in i]
lines.append(f"EN.CITE fields={len(cite_instr)} EN.REFLIST={len(reflist)}")

recs = []
for s in cite_instr:
    recs.extend(re.findall(r"<RecNum>(\d+)</RecNum>", s))
lines.append(f"recnum tokens={len(recs)} unique={len(set(recs))}")
disp = []
for s in cite_instr:
    m = re.search(r"<DisplayText><style face=\"superscript\">([^<]*)</style>", s)
    disp.append(m.group(1) if m else "?")
lines.append("display order: " + " | ".join(disp))

maths = doc.element.body.findall(".//" + f"{{{M}}}oMath")
lines.append(f"oMath elements={len(maths)}")

lines.append("headings:")
for p in paras:
    txt = p.text.strip()
    if re.match(r"^(\d+(\.\d+)*)\s", txt) and len(txt) < 40:
        lines.append("   " + txt)

bib = [p for p in paras if p.style.name == "EndNote Bibliography"]
lines.append(f"bib paragraphs={len(bib)}")
for p in bib[:3] + bib[-2:]:
    lines.append("   " + p.text[:110])
nums = []
for p in bib:
    m = re.match(r"^\((\d+)\)", p.text.strip())
    nums.append(int(m.group(1)) if m else -1)
lines.append(f"bib numbers monotonic={nums == list(range(1, len(nums) + 1))} n={len(nums)}")

# find REFLIST span
seq = []
for el in body:
    if el.tag == f"{{{W}}}p":
        fcs = [fc.get(f"{{{W}}}fldCharType") for fc in el.findall(".//" + f"{{{W}}}fldChar")]
        if "begin" in fcs:
            seq.append("B")
        if "end" in fcs:
            seq.append("E")
lines.append("field begin/end sequence: " + "".join(seq))

lines.append("table sizes: " + ", ".join(f"{len(t.rows)}x{len(t.columns)}" for t in doc.tables))

empty = sum(1 for p in paras if not p.text.strip() and not p._p.findall(".//" + f"{{{W}}}drawing")
            and p._p.findall(".//" + f"{{{M}}}oMath") == [] and p._p.findall(".//" + f"{{{W}}}fldChar") == [])
lines.append(f"empty paragraphs={empty}")

with open(".analysis_tmp/verify_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("ok")
