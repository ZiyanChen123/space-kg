"""表 7「标识符正确率」的判据与统计口径。

锁三件事：
1. ``name_consistency`` 的四档判定（exact / substring / partial / mismatch）与「取最强一档」；
2. ``summarize`` 的分母口径 —— ``unsupported``（命名空间没有公开校验接口）不进分母；
3. 「严格」口径确实把 ``substring`` 排除在外。

第 4 条是对实现在冻结明细上的保真度的记录：2375 行里 25 行（1.05%）与丢失的原实现不同，
原因写在脚本 docstring 里（原实现对这些行比对的是另一个没落盘的标签）。这个数字一旦变化，
说明实现被人改动了，需要重新评估。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.kg.id_census import (  # noqa: E402
    OK_MATCH,
    PREFIX_UNSUPPORTED,
    STRICT_MATCH,
    consistency_of,
    expand_curie,
    name_consistency,
    split_id,
    summarize,
)
from tests.checker import Checker  # noqa: E402


def _rows():
    def r(verdict, nc):
        return {"verdict": verdict, "name_consistency": nc}

    return (
        [r("resolved", "exact")] * 40
        + [r("resolved", "substring")] * 10
        + [r("resolved", "partial")] * 5
        + [r("resolved", "mismatch")] * 5  # 共 60 resolved
        + [r("not_found", "n/a")] * 4
        + [r("error", "n/a")] * 2
        + [r("unsupported", "n/a")] * 30
    )


def main() -> int:
    c = Checker("标识符核验判据与统计")

    cases = [
        ("Human", "Human", "exact"),
        ("human", "HUMAN", "exact"),
        ("HLA-DRA", "HLA-DRA Gene", "substring"),
        ("DnaJ-like protein", "DNAJ Protein", "partial"),
        (
            "sphingolipid signaling",
            "sphingosine-1-phosphate receptor signaling pathway",
            "mismatch",
        ),
        ("", "Human", "mismatch"),
        ("Human", "", "mismatch"),
    ]
    got = [consistency_of(a, b) for a, b, _ in cases]
    c.check(
        "四档判定与录下的正/反例一致",
        got == [w for _, _, w in cases],
        list(zip([a for a, _, _ in cases], got, [w for _, _, w in cases])),
    )

    c.check(
        "一个标识符对应多个名字时取最强的一档",
        name_consistency(["DnaJ-like protein", "exactly"], "exactly") == "exact",
        name_consistency(["DnaJ-like protein", "exactly"], "exactly"),
    )
    c.check(
        "没有名字时是最弱的一档",
        name_consistency([], "Human") == "n/a",
        name_consistency([], "Human"),
    )

    s = summarize(_rows())
    c.check(
        "分母 = resolved + not_found（unsupported 不计入）",
        s["denominator"] == 64,
        s["denominator"],
    )
    c.check(
        "计数与 verdict 分布一致",
        (s["total"], s["exists"], s["not_found"], s["error"], s["unsupported"])
        == (96, 60, 4, 2, 30),
        {k: s[k] for k in ("total", "exists", "not_found", "error", "unsupported")},
    )
    c.check(
        "correct_mapping 只认 exact/substring/partial",
        s["correct_mapping"] == 55 and s["exists_but_wrong_entity"] == 5,
        (s["correct_mapping"], s["exists_but_wrong_entity"]),
    )
    c.check(
        "严格口径排除 substring", s["correct_mapping_strict"] == 45, s["correct_mapping_strict"]
    )
    c.check(
        "可解析率与正确率按同一分母算",
        (s["exists_rate_pct"], s["correct_mapping_rate_pct"], s["not_found_rate_pct"])
        == (93.75, 85.94, 6.25),
        (s["exists_rate_pct"], s["correct_mapping_rate_pct"], s["not_found_rate_pct"]),
    )
    c.check(
        "虚构率 = 100 − 正确率",
        s["effective_fabrication_rate_pct"] == 14.06 and s["strict_fabrication_pct"] == 29.69,
        (s["effective_fabrication_rate_pct"], s["strict_fabrication_pct"]),
    )

    c.check(
        "口径常量与录下的规则一致",
        OK_MATCH == ("exact", "substring", "partial") and STRICT_MATCH == ("exact", "partial"),
        (OK_MATCH, STRICT_MATCH),
    )

    # ---- ID 拆分：几条反直觉的必须照抄原实现 ----
    ids = [
        ("http://purl.bioontology.org/ontology/MESH/C000595081", "MESH", "C000595081"),
        ("http://purl.bioontology.org/ontology/LNC/11200-3", "LNC", "11200-3"),
        ("http://purl.obolibrary.org/obo/GO_0000975", "GO", "0000975"),
        ("http://purl.obolibrary.org/obo/NCBIGene_11722", "NCBIGene", "11722"),
        ("http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#C101157", "NCIT", "C101157"),
        ("rgo:03198", "rgo", "03198"),
    ]
    got_ids = [(split_id(r)[0], split_id(r)[1]) for r, _, _ in ids]
    c.check(
        "常规 IRI 的拆分",
        got_ids == [(p, b) for _, p, b in ids],
        list(zip([r for r, _, _ in ids], got_ids)),
    )

    others = [
        "http://id.nlm.nih.gov/mesh/D001370",  # 原生 MeSH IRI 形式也判 unsupported
        "http://purl.bioontology.org/ontology/npo#NPO_1548",  # 片段式 IRI
        "http://purl.bioontology.org/ontology/PMR.owl#Posturography",
        "http://purl.obolibrary.org/obo/TEMP#251020000159",
        "http://bhi.washington.edu/OPB#OPB_00092",
        "urn:agi-folder:hallmarks_of_cancer",
        "file:/srv/ncbo/repository/COGAT/8/cogat.owl#cnt_52694f7753cc0",
    ]
    got_o = [(split_id(r)[0], split_id(r)[1]) for r in others]
    c.check(
        "这几类整条落 <OTHER_IRI>/<URN>/<FILE>，裸标识符就是原串",
        all(b == r for (p, b), r in zip(got_o, others))
        and [p for p, _ in got_o][:5] == ["<OTHER_IRI>"] * 5,
        list(zip(others, got_o)),
    )
    c.check(
        "unsupported 前缀集合与明细一致",
        PREFIX_UNSUPPORTED
        == frozenset({"<OTHER_IRI>", "<URN>", "<FILE>", "<NO_PREFIX>", "gpc", "rgo", "MIRDB"}),
        sorted(PREFIX_UNSUPPORTED),
    )

    # ---- CURIE 形式：KARMA 的 normalized_id 是 ``PREFIX:LOCAL`` ----
    curies = [
        ("MESH:D013265", "MESH", "D013265"),
        ("NCBI:10785", "NCBI", "10785"),
        ("GO:0042589", "GO", "0042589"),
        ("CHEBI:38760", "CHEBI", "38760"),
        ("KEGG:000201", "KEGG", "000201"),
        ("UniProt:Q9H023", "UniProt", "Q9H023"),
        ("NCBIGene:23479", "NCBIGene", "23479"),
        ("UBERON:0002107", "UBERON", "0002107"),
    ]
    got_c = [(split_id(r)[0], split_id(r)[1]) for r, _, _ in curies]
    c.check(
        "CURIE 拆成 (命名空间, 本地标识符)",
        got_c == [(p, b) for _, p, b in curies],
        list(zip([r for r, _, _ in curies], got_c)),
    )

    c.check(
        "CURIE 前缀都不算 unsupported",
        not any(split_id(r)[0] in PREFIX_UNSUPPORTED for r, _, _ in curies),
    )

    # 含 :// 的整条必须在 CURIE 规则之前判掉，否则会被冒号切成两段
    c.check(
        "未知形态的 http IRI 不被冒号切开",
        split_id("http://bhi.washington.edu/OPB#OPB_00092")
        == ("<OTHER_IRI>", "http://bhi.washington.edu/OPB#OPB_00092"),
    )
    c.check(
        "裸标识符（无冒号）落 <NO_PREFIX>",
        split_id("C0003254") == ("<NO_PREFIX>", "C0003254")
        and split_id("GSE65943") == ("<NO_PREFIX>", "GSE65943"),
    )
    c.check(
        "urn / file 仍走各自分支",
        split_id("urn:agi-folder:x")[0] == "<URN>" and split_id("file:/srv/x.owl#y")[0] == "<FILE>",
    )

    # ---- CURIE 展开成端点要的 IRI ----
    c.check(
        "OBO 系展开到 purl.obolibrary.org",
        expand_curie("CHEBI", "38760", "CHEBI:38760")
        == "http://purl.obolibrary.org/obo/CHEBI_38760"
        and expand_curie("GO", "0042589", "GO:0042589")
        == "http://purl.obolibrary.org/obo/GO_0042589",
    )
    c.check(
        "非 OBO 系展开到 BioPortal 的 IRI 形式",
        expand_curie("MESH", "D013265", "MESH:D013265")
        == "http://purl.bioontology.org/ontology/MESH/D013265",
    )
    c.check(
        "本来就是 IRI 的原样返回",
        expand_curie("SNOMEDCT", "1", "http://purl.bioontology.org/ontology/SNOMEDCT/1")
        == "http://purl.bioontology.org/ontology/SNOMEDCT/1",
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
