# -*- coding: utf-8 -*-
"""Extract reusable assets from the draft: EndNote Cite payloads, bibliography
entries and OMML equations."""
import json
import re
from lxml import etree
from docx import Document

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

doc = Document("初稿.docx")

# ---- EndNote Cite payloads -------------------------------------------------
cites = {}
for p in doc.paragraphs:
    for node in p._p.iter(W + "instrText"):
        text = node.text or ""
        if "ADDIN EN.CITE" not in text:
            continue
        payload = text[text.index("<EndNote>"):text.rindex("</EndNote>") + len("</EndNote>")]
        root = etree.fromstring(payload)
        for cite in root.findall("Cite"):
            rec = cite.findtext("RecNum")
            if not rec:
                continue
            for dt in cite.findall("DisplayText"):
                cite.remove(dt)
            cites[rec] = etree.tostring(cite, encoding="unicode")

# ---- bibliography entries -------------------------------------------------
# static bibliography order in the draft -> record numbers
BIB_RECS = ["22", "2", "3", "23", "24", "34", "25", "36", "35", "37", "4", "5", "6",
            "7", "8", "9", "30", "16", "18", "11", "1", "12", "13", "28", "21",
            "19", "20", "15", "45", "46"]
bib_paras = [p for p in doc.paragraphs if p.style.name == "EndNote Bibliography"]
assert len(bib_paras) == len(BIB_RECS), (len(bib_paras), len(BIB_RECS))
bib = {}
for rec, p in zip(BIB_RECS, bib_paras):
    txt = p.text.strip()
    m = re.match(r"^\(\d+\)\s*", txt)
    bib[rec] = txt[m.end():]

# ---- OMML equations -------------------------------------------------------
TARGETS = {
    "eq_h": [112],
    "eq_bip": [115, 116],
    "eq_neigh": [168],
    "eq_logic": [174],
    "eq_support": [180],
    "eq_rd": [209],
    "eq_rc": [213],
    "eq_prior": [235],
    "eq_post": [237],
    "eq_shift": [241],
}
paras = doc.paragraphs
eqs = {}
for key, idxs in TARGETS.items():
    maths = []
    for i in idxs:
        found = paras[i]._p.findall(".//" + M + "oMath")
        assert found, (key, i)
        maths.append(found[0])
    if key == "eq_shift":
        extra = [m for m in paras[241]._p.findall(".//" + M + "oMath")]
        if len(extra) > 1:
            maths = [extra[0], extra[-1]]
    eqs[key] = [etree.tostring(m, encoding="unicode") for m in maths]

assets = {"cites": cites, "bib": bib, "eqs": eqs}

# ---- EndNote REFLIST field skeleton ---------------------------------------
def _runs_with_field(p, kind):
    out = []
    for r in p.runs:
        for c in r._r:
            if c.tag == W + "fldChar" and c.get(W + "fldCharType") == kind:
                out.append(etree.tostring(r._r, encoding="unicode"))
    return out

p377 = paras[377]
p407 = paras[407]
assets["reflist"] = {
    "begin": _runs_with_field(p377, "begin")[0],
    "instr": [etree.tostring(r._r, encoding="unicode") for r in p377.runs
              if r._r.find(W + "instrText") is not None][0],
    "separate": _runs_with_field(p377, "separate")[0],
    "end": _runs_with_field(p407, "end")[0],
}
entry_run = next(r for r in paras[378].runs if r.text.strip())
assets["bib_rPr"] = etree.tostring(entry_run._r.find(W + "rPr"), encoding="unicode")
cite_run = next(r for r in paras[10].runs if r._r.find(W + "fldChar") is not None)
assets["cite_rPr"] = etree.tostring(cite_run._r.find(W + "rPr"), encoding="unicode")

with open(".analysis_tmp/assets.json", "w", encoding="utf-8") as f:
    json.dump(assets, f, ensure_ascii=False, indent=1)

with open(".analysis_tmp/assets.json", "w", encoding="utf-8") as f:
    json.dump(assets, f, ensure_ascii=False, indent=1)

print("cites", len(cites), "bib", len(bib), "eqs", {k: len(v) for k, v in eqs.items()})
