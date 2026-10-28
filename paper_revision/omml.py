# -*- coding: utf-8 -*-
"""Minimal OMML builder for display equations and inline math."""
import re
from lxml import etree

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
IDENT_RE = re.compile(r"[A-Za-z\u0370-\u03ff\u1d62-\u1d6a]+")
LATEX_RE = re.compile(r"\\([A-Za-z]+)")
LATEX = {
    "subseteq": "⊆", "subset": "⊂", "supseteq": "⊇", "in": "∈", "notin": "∉",
    "ge": "≥", "geq": "≥", "le": "≤", "leq": "≤", "ne": "≠", "neq": "≠",
    "times": "×", "cdot": "·", "pm": "±", "approx": "≈", "to": "→",
    "rightarrow": "→", "infty": "∞", "cup": "∪", "cap": "∩", "setminus": "∖",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "theta": "θ", "lambda": "λ", "mu": "μ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "omega": "ω", "Delta": "Δ", "Sigma": "Σ", "Omega": "Ω",
    "sum": "∑", "prod": "∏", "lvert": "|", "rvert": "|", "mid": "|",
    "quad": "\u2003", "qquad": "\u2003\u2003", " ": " ",
}


def _m(tag):
    return f"{{{M}}}{tag}"


def run(text, upright=False):
    r = etree.Element(_m("r"))
    if upright:
        rpr = etree.SubElement(r, _m("rPr"))
        sty = etree.SubElement(rpr, _m("sty"))
        sty.set(_m("val"), "p")
    t = etree.SubElement(r, _m("t"))
    t.set(XML_SPACE, "preserve")
    t.text = text
    return r


def _pre(text):
    """Expand LaTeX commands into Unicode math characters."""
    def sub(m):
        name = m.group(1)
        if name in LATEX:
            return LATEX[name]
        if name in ("text", "mathrm", "operatorname"):
            return ""
        return name
    return LATEX_RE.sub(sub, text)


def _wrap(tag, *children):
    el = etree.Element(_m(tag))
    for c in children:
        if isinstance(c, list):
            for cc in c:
                el.append(cc)
        else:
            el.append(c)
    return el


def ssub(base, sub):
    el = etree.Element(_m("sSub"))
    el.append(_wrap("e", base))
    el.append(_wrap("sub", sub))
    return el


def ssup(base, sup):
    el = etree.Element(_m("sSup"))
    el.append(_wrap("e", base))
    el.append(_wrap("sup", sup))
    return el


def subsup(base, sub, sup):
    el = etree.Element(_m("sSubSup"))
    el.append(_wrap("e", base))
    el.append(_wrap("sub", sub))
    el.append(_wrap("sup", sup))
    return el


def frac(num, den):
    el = etree.Element(_m("f"))
    el.append(_wrap("num", num))
    el.append(_wrap("den", den))
    return el


def nary(chr_, sub, body, sup=None):
    el = etree.Element(_m("nary"))
    pr = etree.SubElement(el, _m("naryPr"))
    c = etree.SubElement(pr, _m("chr"))
    c.set(_m("val"), chr_)
    lim = etree.SubElement(pr, _m("limLoc"))
    lim.set(_m("val"), "undOvr")
    el.append(_wrap("sub", sub))
    se = etree.SubElement(el, _m("sup"))
    for x in (sup or []):
        se.append(x)
    el.append(_wrap("e", body))
    return el


def parse(text):
    """Parse a small math string into a list of OMML elements."""
    text = _pre(text)
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        m = IDENT_RE.match(text, i)
        if m:
            token = m.group(0)
            i = m.end()
            base = run(token, upright=len(token) > 1)
            while i < len(text) and text[i] in "_^":
                kind = text[i]
                i += 1
                if i < len(text) and text[i] == "{":
                    j = text.index("}", i)
                    inner = text[i + 1:j]
                    i = j + 1
                else:
                    inner = text[i]
                    i += 1
                base = ssub(base, parse(inner)) if kind == "_" else ssup(base, parse(inner))
            out.append(base)
            continue
        if ch.isdigit() or ch == ".":
            j = i
            while j < len(text) and (text[j].isdigit() or text[j] == "."):
                j += 1
            out.append(run(text[i:j]))
            i = j
            continue
        out.append(run(ch))
        i += 1
    return out


def omath(elements):
    el = etree.Element(_m("oMath"))
    for x in elements:
        el.append(x)
    return el


def inline(text):
    return omath(parse(text))


def eq_support():
    return omath([*parse("GroundingRate = "),
                  frac(parse("|A_{supported}|"), parse("|A|"))])


def eq_rd():
    base = subsup(parse("R"), parse("dup"), parse("(binary)"))
    body = [run("("), *parse("|g| − 1"), run(")")]
    num = [nary("∑", parse("g∈S_{binary}"), body)]
    return omath([base, *parse(" = "), frac(num, parse("N_{b}"))])


def eq_conf():
    base = subsup(parse("R"), parse("conf"), parse("(binary)"))
    num = [run("|"), nary("⋃", parse("c∈C_{binary}"), parse("c")), run("|")]
    return omath([base, *parse(" = "), frac(num, parse("N_{b}"))])


def eq_shift_norm():
    return omath([frac(parse("Δμ"), parse("Δ_{max}")), *parse(" ∈ [0,1]")])
