# -*- coding: utf-8 -*-
"""Build the revised manuscript .docx from the clean draft template.

The template supplies styles, page setup and the EndNote REFLIST field
skeleton; all body content is rebuilt from manuscript.BLOCKS.
"""
import copy
import json
import re
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt
from lxml import etree

import manuscript as MS
import newrefs
import omml

TEMPLATE = "初稿.docx"
OUT = "初稿_修改稿.docx"

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
ASSETS = json.load(open(".analysis_tmp/assets.json", encoding="utf-8"))

FONT = "Times New Roman"
CJK = "宋体"
TEXT_WIDTH_CM = 15.8


def make_rpr(size=21, bold=False, superscript=False, italic=False):
    rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:hint"), "eastAsia")
    fonts.set(qn("w:ascii"), FONT)
    fonts.set(qn("w:hAnsi"), FONT)
    fonts.set(qn("w:eastAsia"), CJK)
    fonts.set(qn("w:cs"), FONT)
    rpr.append(fonts)
    if bold:
        rpr.append(OxmlElement("w:b"))
        rpr.append(OxmlElement("w:bCs"))
    if italic:
        rpr.append(OxmlElement("w:i"))
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(size))
    rpr.append(sz)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(size))
    rpr.append(szcs)
    if superscript:
        va = OxmlElement("w:vertAlign")
        va.set(qn("w:val"), "superscript")
        rpr.append(va)
    return rpr


BODY_RPR = make_rpr(21)


def make_ppr(jc="both", first_line=420, before=0, after=0, line=300,
             left=0, hanging=0, keep_next=False, tabs=None, outline=None):
    ppr = OxmlElement("w:pPr")
    if keep_next:
        ppr.append(OxmlElement("w:keepNext"))
        ppr.append(OxmlElement("w:keepLines"))
    if tabs:
        tabs_el = OxmlElement("w:tabs")
        for kind, pos in tabs:
            tab = OxmlElement("w:tab")
            tab.set(qn("w:val"), kind)
            tab.set(qn("w:pos"), str(pos))
            tabs_el.append(tab)
        ppr.append(tabs_el)
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:before"), str(before))
    spacing.set(qn("w:after"), str(after))
    if line:
        spacing.set(qn("w:line"), str(line))
        spacing.set(qn("w:lineRule"), "auto")
    ppr.append(spacing)
    if first_line or left or hanging:
        ind = OxmlElement("w:ind")
        if first_line:
            ind.set(qn("w:firstLine"), str(first_line))
        if left:
            ind.set(qn("w:left"), str(left))
        if hanging:
            ind.set(qn("w:hanging"), str(hanging))
        ppr.append(ind)
    jc_el = OxmlElement("w:jc")
    jc_el.set(qn("w:val"), jc)
    ppr.append(jc_el)
    if outline is not None:
        ol = OxmlElement("w:outlineLvl")
        ol.set(qn("w:val"), str(outline))
        ppr.append(ol)
    ppr.append(copy.deepcopy(BODY_RPR))
    return ppr


class Builder:
    def __init__(self):
        self.doc = Document(TEMPLATE)
        self.body = self.doc.element.body
        self.sect_pr = self.body.find(qn("w:sectPr"))
        for child in list(self.body):
            if child is not self.sect_pr:
                self.body.remove(child)
        self.num_map = {}
        self.used_order = []

    # -- low level ---------------------------------------------------------
    def _new_p(self, ppr):
        p = OxmlElement("w:p")
        if ppr is not None:
            p.append(ppr)
        self.sect_pr.addprevious(p)
        return p

    def _run(self, p, text, rpr, bold=False, size=None):
        r = OxmlElement("w:r")
        r.append(copy.deepcopy(rpr))
        if bold or size:
            rpr2 = r.find(qn("w:rPr"))
            if bold and rpr2.find(qn("w:b")) is None:
                b = OxmlElement("w:b")
                rpr2.insert(1, b)
            if size:
                for tag in ("w:sz", "w:szCs"):
                    el = rpr2.find(qn(tag))
                    if el is not None:
                        el.set(qn("w:val"), str(size))
        t = OxmlElement("w:t")
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text
        r.append(t)
        p.append(r)

    def _tab_run(self, p):
        r = OxmlElement("w:r")
        r.append(copy.deepcopy(BODY_RPR))
        r.append(OxmlElement("w:tab"))
        p.append(r)

    def _page_break(self, p):
        r = OxmlElement("w:r")
        r.append(copy.deepcopy(BODY_RPR))
        r.append(OxmlElement("w:br"))
        r.find(qn("w:br")).set(qn("w:type"), "page")
        p.append(r)

    # -- citations ---------------------------------------------------------
    def _numbers_for(self, recs):
        out = []
        for rec in recs:
            key = str(rec)
            if key not in self.num_map:
                self.num_map[key] = len(self.num_map) + 1
                self.used_order.append(key)
            out.append(self.num_map[key])
        return out

    def _cite_payload(self, recs, numbers):
        root = etree.Element("EndNote")
        display = ", ".join(str(n) for n in numbers)
        for i, rec in enumerate(recs):
            key = str(rec)
            payload = ASSETS["cites"].get(key) or newrefs.endnote_cite(int(key))
            cite = etree.fromstring(payload)
            if i == 0:
                dt = etree.SubElement(cite, "DisplayText")
                style = etree.SubElement(dt, "style")
                style.set("face", "superscript")
                style.text = display
                record = cite.find("record")
                if record is not None:
                    cite.remove(dt)
                    record.addprevious(dt)
            root.append(cite)
        return etree.tostring(root, encoding="unicode")

    def add_citation(self, p, recs):
        numbers = self._numbers_for(recs)
        payload = self._cite_payload(recs, numbers)
        rpr = copy.deepcopy(BODY_RPR)

        r = OxmlElement("w:r")
        r.append(copy.deepcopy(rpr))
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), "begin")
        r.append(fc)
        p.append(r)

        r = OxmlElement("w:r")
        r.append(copy.deepcopy(rpr))
        instr = OxmlElement("w:instrText")
        instr.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        instr.text = " ADDIN EN.CITE " + payload
        r.append(instr)
        p.append(r)

        r = OxmlElement("w:r")
        r.append(copy.deepcopy(rpr))
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), "separate")
        r.append(fc)
        p.append(r)

        r = OxmlElement("w:r")
        r.append(copy.deepcopy(make_rpr(21, superscript=True)))
        t = OxmlElement("w:t")
        t.text = ", ".join(str(n) for n in numbers)
        r.append(t)
        p.append(r)

        r = OxmlElement("w:r")
        r.append(copy.deepcopy(rpr))
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), "end")
        r.append(fc)
        p.append(r)

    # -- blocks ------------------------------------------------------------
    def add_body(self, text):
        p = self._new_p(make_ppr())
        for kind, val in parse_text(text):
            if kind == "t":
                for mkind, mval in split_math(val):
                    if mkind == "m":
                        p.append(omml.inline(mval))
                    else:
                        self._run(p, mval, BODY_RPR)
            else:
                self.add_citation(p, val)
        return p

    def add_heading(self, text, level):
        spec = {1: (28, 360, 180), 2: (24, 240, 120), 3: (21, 180, 90)}[level]
        size, before, after = spec
        p = self._new_p(make_ppr(jc="left", first_line=0, before=before, after=after,
                                 line=300, keep_next=True, outline=level - 1))
        self._run(p, text, make_rpr(size, bold=True))
        return p

    def add_figure(self, path, caption, width_cm=None):
        p = self._new_p(make_ppr(jc="center", first_line=0, before=120, after=60, keep_next=True))
        from docx.text.paragraph import Paragraph
        para = Paragraph(p, self.doc._body)
        import os
        if not os.path.exists(path):
            path = os.path.join("paper_revision", path)
        para.add_run().add_picture(path, width=Cm(width_cm or TEXT_WIDTH_CM - 0.2))
        cap = self._new_p(make_ppr(jc="center", first_line=0, before=0, after=240, line=260))
        self._run(cap, caption, make_rpr(18))

    def add_equation(self, key, number):
        ppr = make_ppr(jc="left", first_line=0, before=120, after=120, line=240,
                       tabs=[("center", 4478), ("right", 8957)])
        p = self._new_p(ppr)
        self._tab_run(p)
        maths = self._equation_elements(key)
        for i, math_el in enumerate(maths):
            if i:
                br = OxmlElement("w:r")
                br.append(OxmlElement("w:br"))
                p.append(br)
                self._tab_run(p)
            p.append(math_el)
        self._tab_run(p)
        self._run(p, number, BODY_RPR)

    def _equation_elements(self, key):
        if key == "eq_support":
            return [omml.eq_support()]
        if key == "eq_rd":
            return [omml.eq_rd()]
        if key == "eq_rc":
            return [omml.eq_conf()]
        if key == "eq_shift":
            return [omml.eq_shift_norm()]
        return [etree.fromstring(x) for x in ASSETS["eqs"][key]]

    def add_table(self, spec):
        cap = self._new_p(make_ppr(jc="center", first_line=0, before=180, after=60,
                                   line=240, keep_next=True))
        self._run(cap, spec["caption"], make_rpr(18, bold=True))

        header, rows = spec["header"], spec["rows"]
        widths = spec["widths"]
        size = spec.get("font", 15)
        table = self.doc.add_table(rows=len(rows) + 1, cols=len(header))
        tbl = table._tbl
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        tblpr = tbl.tblPr
        for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar", "w:tblBorders"):
            old = tblpr.find(qn(tag))
            if old is not None:
                tblpr.remove(old)
        self._table_borders(tbl)
        w = OxmlElement("w:tblW")
        w.set(qn("w:w"), "5000")
        w.set(qn("w:type"), "pct")
        tblpr.append(w)
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tblpr.append(layout)
        mar = OxmlElement("w:tblCellMar")
        for side, val in (("top", 30), ("left", 90), ("bottom", 30), ("right", 90)):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:w"), str(val))
            e.set(qn("w:type"), "dxa")
            mar.append(e)
        tblpr.append(mar)

        grid = tbl.find(qn("w:tblGrid"))
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[i] * 567)))

        for j, text in enumerate(header):
            cell = table.cell(0, j)
            cell.width = Cm(widths[j])
            self._cell_text(cell, text, make_rpr(size, bold=True), j == 0)
            self._cell_border(cell, bottom=6)
        tr = table.rows[0]._tr
        trpr = tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        trpr.append(th)

        for i, row in enumerate(rows, start=1):
            for j, text in enumerate(row):
                cell = table.cell(i, j)
                cell.width = Cm(widths[j])
                self._cell_text(cell, text, make_rpr(size), j == 0)
        for row in table.rows:
            for cell in row.cells:
                tcpr = cell._tc.get_or_add_tcPr()
                va = OxmlElement("w:vAlign")
                va.set(qn("w:val"), "center")
                tcpr.append(va)

        for idx, row in enumerate(table.rows):
            trpr = row._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit")
            trpr.insert(0, cs)
            if idx < len(table.rows) - 1:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        para._p.get_or_add_pPr().insert(0, OxmlElement("w:keepNext"))

        if spec.get("note"):
            note = self._new_p(make_ppr(jc="both", first_line=0, before=60, after=200, line=240))
            self._run(note, spec["note"], make_rpr(16))

    def _table_borders(self, tbl):
        tblpr = tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{side}")
            if side in ("top", "bottom"):
                e.set(qn("w:val"), "single")
                e.set(qn("w:sz"), "12")
            else:
                e.set(qn("w:val"), "none")
                e.set(qn("w:sz"), "0")
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), "000000")
            borders.append(e)
        tblpr.append(borders)

    def _cell_border(self, cell, bottom=6):
        tcpr = cell._tc.get_or_add_tcPr()
        borders = OxmlElement("w:tcBorders")
        e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(bottom))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        borders.append(e)
        tcpr.append(borders)

    def _cell_text(self, cell, text, rpr, left):
        p = cell.paragraphs[0]
        ppr = p._p.find(qn("w:pPr"))
        if ppr is None:
            ppr = OxmlElement("w:pPr")
            p._p.insert(0, ppr)
        spacing = OxmlElement("w:spacing")
        spacing.set(qn("w:before"), "20")
        spacing.set(qn("w:after"), "20")
        spacing.set(qn("w:line"), "240")
        spacing.set(qn("w:lineRule"), "auto")
        ppr.append(spacing)
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "left" if left else "center")
        ppr.append(jc)
        r = OxmlElement("w:r")
        r.append(copy.deepcopy(rpr))
        t = OxmlElement("w:t")
        t.text = text
        r.append(t)
        p._p.append(r)

    # -- front matter ------------------------------------------------------
    def add_front_matter(self):
        p = self._new_p(make_ppr(jc="center", first_line=0, before=0, after=120, line=300))
        for i, line in enumerate(MS.TITLE.split("\n")):
            if i:
                br = OxmlElement("w:r")
                br.append(OxmlElement("w:br"))
                p.append(br)
            self._run(p, line, make_rpr(32, bold=True))

        p = self._new_p(make_ppr(jc="center", first_line=0, before=120, after=0, line=260))
        self._run(p, MS.AUTHOR, make_rpr(21))

        p = self._new_p(make_ppr(jc="center", first_line=0, before=0, after=60, line=240))
        self._run(p, MS.AFFIL1, make_rpr(18))

        p = self._new_p(make_ppr(jc="center", first_line=0, before=0, after=200, line=240))
        self._run(p, MS.AFFIL2, make_rpr(18))

        p = self._new_p(make_ppr(jc="both", first_line=0, left=1134, hanging=1134,
                                 before=0, after=60, line=280))
        self._run(p, "摘要：", make_rpr(21, bold=True))
        self._tab_run(p)
        self._run(p, MS.ABSTRACT, make_rpr(21))

        p = self._new_p(make_ppr(jc="both", first_line=0, left=1134, hanging=1134,
                                 before=0, after=240, line=280))
        self._run(p, "关键词：", make_rpr(21, bold=True))
        self._tab_run(p)
        self._run(p, MS.KEYWORDS, make_rpr(21))

    # -- bibliography ------------------------------------------------------
    def add_bibliography(self):
        self.add_heading(MS.REFERENCES_END, 1)

        entries = [(i + 1, rec) for i, rec in enumerate(self.used_order)]
        first = True
        for number, rec in entries:
            ppr = make_ppr(jc="both", first_line=0, left=454, hanging=454,
                           before=0, after=30, line=240)
            style = OxmlElement("w:pStyle")
            style.set(qn("w:val"), "16")
            ppr.insert(0, style)
            p = self._new_p(ppr)
            if first:
                p.append(etree.fromstring(ASSETS["reflist"]["begin"]))
                p.append(etree.fromstring(ASSETS["reflist"]["instr"]))
                p.append(etree.fromstring(ASSETS["reflist"]["separate"]))
                first = False
            text = newrefs.acs_entry(int(rec)) if int(rec) >= 47 else ASSETS["bib"][rec]
            self._run(p, f"({number}) {text}", make_rpr(20))

        tail = self._new_p(make_ppr(first_line=0, before=0, after=0, line=240))
        tail.append(etree.fromstring(ASSETS["reflist"]["end"]))

    # -- main --------------------------------------------------------------
    def build(self):
        self.add_front_matter()
        for block in MS.BLOCKS:
            kind = block[0]
            if kind == "h1":
                self.add_heading(block[1], 1)
            elif kind == "h2":
                self.add_heading(block[1], 2)
            elif kind == "h3":
                self.add_heading(block[1], 3)
            elif kind == "p":
                self.add_body(block[1])
            elif kind == "fig":
                self.add_figure(block[1], block[2], block[3] if len(block) > 3 else None)
            elif kind == "eq":
                self.add_equation(block[1], block[2])
            elif kind == "table":
                self.add_table(block[1])
            else:
                raise ValueError(kind)
        self.add_bibliography()
        self.doc.save(OUT)
        print("saved", OUT, "citations", len(self.used_order))


TOKEN_RE = re.compile(r"\{\{([0-9,]+)\}\}")
MATH_RE = re.compile(r"\$(.+?)\$")
SENTINEL = ""


def split_math(text):
    text = text.replace(r"\$", SENTINEL)
    parts, pos = [], 0
    for m in MATH_RE.finditer(text):
        if m.start() > pos:
            parts.append(("t", text[pos:m.start()]))
        parts.append(("m", m.group(1)))
        pos = m.end()
    if pos < len(text):
        parts.append(("t", text[pos:]))
    return [(k, v.replace(SENTINEL, "$")) for k, v in parts]


def parse_text(text):
    parts, pos = [], 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            parts.append(("t", text[pos:m.start()]))
        parts.append(("c", [int(x) for x in m.group(1).split(",")]))
        pos = m.end()
    if pos < len(text):
        parts.append(("t", text[pos:]))
    merged = []
    for kind, val in parts:
        if kind == "c" and merged and merged[-1][0] == "c":
            merged[-1] = ("c", merged[-1][1] + val)
        else:
            merged.append((kind, val))
    return merged


if __name__ == "__main__":
    Builder().build()
    with open("paper_revision/new_references.ris", "w", encoding="utf-8") as f:
        f.write(newrefs.ris_entries())
