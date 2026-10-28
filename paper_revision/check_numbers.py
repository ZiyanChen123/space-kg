# -*- coding: utf-8 -*-
"""check_numbers.py — 修改稿的"数字一致性"自检。

做三件事：
1. **表内派生值校验**：把表格里能互相推导的比例重新算一遍（占比、加权忠实率等），
   确认论文里的每个百分比都和它的分子分母对得上；
2. **正文–表格校验**：对一批"正文里出现的数字 ↔ 表格里的单元格"逐条核对；
3. **占位清单**：列出所有还写着"待填"的格子，并给出每一格的来源脚本与命令。

用法::

    python paper_revision/check_numbers.py            # 报告（退出码非 0 表示有错）
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper_revision"))

import manuscript as MS  # noqa: E402


# ----------------------------------------------------------------------
# 取表
# ----------------------------------------------------------------------


def collect_tables() -> List[Dict[str, Any]]:
    tables = []
    for block in MS.BLOCKS:
        if block[0] == "table":
            spec = block[1]
            tables.append({
                "caption": spec["caption"],
                "header": spec["header"],
                "rows": spec["rows"],
                "note": spec.get("note", ""),
            })
    return tables


def find_table(tables, keyword: str) -> Dict[str, Any]:
    for t in tables:
        if keyword in t["caption"]:
            return t
    raise KeyError(f"表里找不到含 {keyword!r} 的表")


def cell(table, row_kw: str, col: int) -> str:
    for row in table["rows"]:
        if row and row_kw in str(row[0]):
            return str(row[col])
    raise KeyError(f"{table['caption'][:18]} 里找不到行 {row_kw!r}")


def num(s: str) -> float:
    s = str(s).replace(",", "").replace("%", "").strip()
    m = re.match(r"^-?\d+(\.\d+)?", s)
    if not m:
        raise ValueError(f"不是数字: {s!r}")
    return float(m.group(0))


def close(a: float, b: float, tol: float = 0.05) -> bool:
    return abs(a - b) <= tol


# ----------------------------------------------------------------------
# 1. 表内派生值
# ----------------------------------------------------------------------


def check_derived(tables) -> List[Tuple[str, bool, str]]:
    out: List[Tuple[str, bool, str]] = []

    t1 = find_table(tables, "表 1")
    entities = num(cell(t1, "实体", 1))
    mapped = num(cell(t1, "成功映射", 1))
    rel = num(cell(t1, "二元关系", 1))
    hyper = num(cell(t1, "超边", 1))
    in_hyper = num(cell(t1, "参与超边的实体", 1))
    pairs = cell(t1, "仅出现在超边", 1)
    m = re.search(r"([\d,]+)\s*/\s*([\d,]+)\s*[（(](\d+\.\d+)%[)）]", pairs)
    out.append(("表 1 实体总数", close(entities, 5501), f"{entities:,.0f}"))
    out.append(("表 1 二元关系", close(rel, 4017), f"{rel:,.0f}"))
    out.append(("表 1 超边", close(hyper, 2823), f"{hyper:,.0f}"))
    out.append(("表 1 映射占比 = 3,152/5,501",
                close(mapped / entities * 100, 57.3, 0.1), f"{mapped/entities*100:.1f}%"))
    out.append(("表 1 参与超边实体占比 = 4,191/5,501",
                close(in_hyper / entities * 100, 76.2, 0.1), f"{in_hyper/entities*100:.1f}%"))
    if m:
        only = num(m.group(1)); total = num(m.group(2)); pct = float(m.group(3))
        out.append((f"表 1 仅超边共现对占比 = {only:,.0f}/{total:,.0f}",
                    close(only / total * 100, pct, 0.1), f"{only/total*100:.1f}% vs {pct}%"))
    else:
        out.append(("表 1 仅超边共现对行格式", False, pairs))

    t4 = find_table(tables, "表 4")
    for row_kw, expect in (("Q1", None), ("Q8", None)):
        pass
    for i, row in enumerate(t4["rows"]):
        if not row or not str(row[0]).startswith(("Q1", "Q8")):
            continue
        cfg = str(row[0]); typ = str(row[1])
        faithful, partial, unfaith = num(row[2]), num(row[3]), num(row[4])
        weighted = (faithful + 0.5 * partial) / 100 * 100
        out.append((f"表 4 {cfg}/{typ} 加权忠实度 = 忠实 + 0.5×部分忠实",
                    close(weighted, num(row[5]), 0.6),
                    f"{weighted:.1f}% vs 表中 {row[5]}"))
        out.append((f"表 4 {cfg}/{typ} 三分类合计 = 100",
                    close(faithful + partial + unfaith, 100, 0.5),
                    f"{faithful+partial+unfaith:.0f}"))

    t6 = find_table(tables, "表 6")
    for col_name, idx in (("完整超图", 6), ("纯二元关系", 5)):
        if len(t6["header"]) <= idx:
            continue
        sup = cell(t6, "断言支持率", idx)
        out.append((f"表 6 {col_name} 支持率在 [0,1]",
                    0.0 <= num(sup.split("±")[0]) <= 1.0, sup))
    return out


# ----------------------------------------------------------------------
# 2. 正文–表格
# ----------------------------------------------------------------------

PROSE_CHECKS = [
    ("5,501 个实体", "表 1", "实体", 1, 5501),
    ("4,017 条二元关系", "表 1", "二元关系", 1, 4017),
    ("2,823 条超边", "表 1", "超边", 1, 2823),
    ("76.2% 的实体参与至少一条超边", "表 1", "参与超边的实体", 1, None),
    ("74.6% 的实体共现对只出现在超边中", "表 1", "仅出现在超边", 1, None),
    ("0.921", "表 6", "断言支持率", 6, 0.921),
    ("0.560", "表 6", "达标率", 6, 0.560),
    ("96.6%", "表 6", "内部依据占比", 6, 96.6),
    ("0.925", "表 6", "断言支持率", 5, 0.925),
    ("0.504", "表 6", "达标率", 5, 0.504),
    ("93.3%", "表 6", "内部依据占比", 5, 93.3),
    ("0.508", "表 6", "断言支持率", 3, 0.508),
    ("0.240", "表 6", "达标率", 3, 0.240),
    ("95.1%", "表 6", "内部依据占比", 3, None),
    ("0.235", "表 6", "断言支持率", 2, 0.235),
    ("0.024", "表 6", "达标率", 2, 0.024),
    ("81.2%", "表 6", "内部依据占比", 2, None),
    ("0.265", "表 6", "断言支持率", 7, 0.265),
    ("0.232", "表 6", "达标率", 7, 0.232),
    ("76.4%", "表 6", "外部依据占比", 7, None),
    ("47.0%", "表 5", "关系来源忠实度", 4, 47.0),
    ("67.5%", "表 5", "超边来源忠实度", 4, 67.5),
    ("57.3%", "表 5", "本体标识符覆盖率", 4, 57.3),
    ("92.5%", "表 5", "标识符正确率", 4, 92.5),
    ("20.1%", "表 5", "本体标识符覆盖率", 2, 20.1),
    ("3.2%", "表 5", "标识符正确率", 2, 3.2),
    ("0.95%", "表 3", "本系统", 2, 0.95),
    ("0.25%", "表 3", "本系统", 3, 0.25),
    ("1.36%", "表 3", "KARMA", 2, 1.36),
    ("1.16%", "表 3", "KARMA", 3, 1.16),
    ("1.38%", "表 3", "单智能体基线", 2, 1.38),
    ("0.60%", "表 3", "单智能体基线", 3, 0.60),
    ("0.880", "表 2", "Q8", 4, 0.880),
    ("0.855", "表 2", "P4", 4, 0.855),
]


def prose_text() -> str:
    chunks = []
    for block in MS.BLOCKS:
        if block[0] in ("p", "h1", "h2", "h3"):
            chunks.append(str(block[1]))
    return "\n".join(chunks)


def check_prose(tables) -> List[Tuple[str, bool, str]]:
    text = prose_text().replace(" ", "")
    out = []
    for frag, tkw, row_kw, col, expect in PROSE_CHECKS:
        in_prose = frag.replace(" ", "") in text
        try:
            value = cell(find_table(tables, tkw), row_kw, col)
            m = re.search(r"[（(](\d+(?:\.\d+)?)%[)）]", value)
            vnum = float(m.group(1)) if m else num(value.split("±")[0])
        except Exception as e:  # noqa: BLE001
            out.append((f"{frag} → {tkw}/{row_kw}", False, f"取不到单元格: {e}"))
            continue
        if expect is None:
            # 只校验表值本身（该数字允许只出现在表里）
            expect = num(frag)
            ok = close(vnum, expect, 0.001)
            detail = f"表值={value} 期望={expect}"
        else:
            ok = in_prose and close(vnum, expect, 0.001)
            detail = f"正文={in_prose} 表值={value} 期望={expect}"
        out.append((f"{frag} ↔ {tkw}/{row_kw}", ok, detail))
    return out


# ----------------------------------------------------------------------
# 3. 占位清单
# ----------------------------------------------------------------------

PLACEHOLDER_SOURCES = {
    "表 6": "集群：scripts/collect_hypergraphrag.py 采完 125 题 → merge_surprise.py → "
            "evaluate_comparison.py --from-results → scripts/evaluation/fill_table6_hgrag.py",
    "表 7": "human_eval_pack/01–04 标注回收后由 scripts/figures/human_eval_report.py 统计",
    "表 8": "同上（审计金标准包 02 的混淆矩阵）",
    "表 9": "同上（端到端盲评包 03）",
    "表 10": "集群：scripts/collect_cost_stats.py → paper_revision/fill_cost_table.py",
}


def placeholders(tables) -> List[str]:
    lines = []
    for t in tables:
        n = 0
        for row in t["rows"]:
            n += sum(1 for c in row if isinstance(c, str) and c.strip() == "待填")
        if n:
            cap = t["caption"].split("（")[0].split("(")[0].strip()
            src = next((v for k, v in PLACEHOLDER_SOURCES.items() if cap.startswith(k)), "（无来源记录）")
            lines.append(f"  {cap}：{n} 处待填 → {src}")
    return lines


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="修改稿数字一致性自检")
    ap.add_argument("--write", default="", help="把报告写入该文件")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    tables = collect_tables()
    derived = check_derived(tables)
    prose = check_prose(tables)

    bad = [x for x in derived + prose if not x[1]]
    print(f"表内派生值校验 {len(derived)} 项；正文–表格校验 {len(prose)} 项")
    for label, ok, detail in derived + prose:
        if not ok:
            print(f"  [FAIL] {label}: {detail}")
    print(f"  失败 {len(bad)} 项" + ("（全部通过）" if not bad else ""))

    print("\n占位清单：")
    for line in placeholders(tables):
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
