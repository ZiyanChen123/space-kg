#!/usr/bin/env python
"""build_human_packs.py — 生成四类人工核验材料包（可复现，固定随机种子）。

数据来源（全部来自已有实验产物，不需要重跑模型）：
* ``--table6``  ``output/table6/table6_comparison_raw.json``（逐题断言、审计判定、材料）
* ``--query-set`` ``output/query_set/query_set.json``（125 道题的角色/任务）
* ``--kg-dir``  若干篇 Q8 单篇 KG（``data/final/*_abl_Q8_agent_kg.json`` 的副本）
* ``--raw-md``  原始文献 markdown（用于给超边补上下文窗口）

产物（每个包一个目录：CSV × 2 + 标注工具 + 说明）：:

    human_eval_pack/
      00_总说明.md
      01_题目质量/{标注表_专家A.csv,标注表_专家B.csv,标注工具.html,说明.md}
      02_审计金标准/...
      03_端到端盲评/...（含 密钥.csv，标注者不可见）
      04_超边语义/...

用法::

    python scripts/figures/build_human_packs.py \
        --table6 .analysis_tmp/table6_raw.json \
        --kg-dir .analysis_tmp/packsrc \
        --out human_eval_pack
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("annotator_template.html")
SEED = 20261027


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def write_csv(path: Path, header: List[str], rows: List[List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_html(path: Path, title: str, intro: str, key: str, out_name: str,
               items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tpl = TEMPLATE.read_text(encoding="utf-8")
    data = {"key": key, "outName": out_name, "items": items}
    html = (tpl.replace("__TITLE__", title)
               .replace("__INTRO__", intro)
               .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    path.write_text(html, encoding="utf-8")


def csv_rows(items: List[Dict[str, Any]]) -> tuple[List[str], List[List[str]]]:
    keys = [f["key"] for f in items[0]["fields"]]
    header = ["id"] + keys + ["note"]
    rows = []
    for it in items:
        rows.append([it["id"]] + [""] * len(keys) + [""])
    return header, rows


# ----------------------------------------------------------------------
# 01 题目质量
# ----------------------------------------------------------------------


def build_query_pack(query_set: Path, out: Path, rng: random.Random) -> None:
    d = load_json(query_set)
    kept = d.get("kept") or []
    sample = rng.sample(kept, min(40, len(kept)))
    items = []
    for i, q in enumerate(sample, start=1):
        text = q.get("question") or q.get("query") or q.get("text") or ""
        items.append({
            "id": f"Q{i:03d}",
            "blocks": [
                {"label": f"题号 {q.get('id','')}", "text": q.get("id", "")},
                {"label": "问题", "text": text},
                {"label": "角色 / 任务", "text": f"{q.get('role','')} · {q.get('task','')}"},
            ],
            "fields": [
                {"key": "multi", "label": "这道题是否要求解释「三个及以上实体共同参与」的机制？",
                 "options": ["明确多元", "偏二元", "说不清"]},
                {"key": "answerable", "label": "仅凭这 100 篇文献，参考答案能否被推出？",
                 "options": ["能", "部分能", "不能", "无法判断"]},
                {"key": "verdict", "label": "保留意见", "options": ["可留", "需改写", "建议删除"]},
            ],
            "optional_text": "备注（哪里不清楚、建议怎么改）",
        })
    intro = ("本包用于核验 125 道机制问题中的 40 道：判断题目是否真的在问多元机制、"
             "参考答案能否由评测语料推出、以及是否值得保留。两位标注者请独立完成，不要商量。")
    write_html(out / "标注工具.html", "题目质量核验（40 题）", intro, "query", "题目质量.csv", items)
    header, rows = csv_rows(items)
    for who in ("A", "B"):
        write_csv(out / f"标注表_专家{who}.csv", header, [r[:] for r in rows])

    (out / "说明.md").write_text(
        "# 01 题目质量核验\n\n"
        "- 40 题来自 125 题（种子 20261027），两位专家独立标注。\n"
        "- 三个字段：①是否多元机制；②参考答案能否由语料推出；③保留意见。\n"
        "- 用途：报告题目层面的专家间一致性（Cohen's κ），并统计被判「需改写/建议删除」的比例。\n"
        "- 标注入口：`标注工具.html`（结果自动下载 CSV）；Excel 用户直接填 `标注表_专家A/B.csv`。\n",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------
# 02 审计金标准
# ----------------------------------------------------------------------


def _material_digest(material: str, max_lines: int = 30, max_chars: int = 2600) -> str:
    """从超长材料里抽「图谱匹配行 + 第一段原文」，给人工一个可判断的摘要。"""
    lines = [ln for ln in (material or "").splitlines() if ln.strip()]
    picked: List[str] = []
    for ln in lines:
        if ln.startswith("- ") and len(picked) < max_lines:
            picked.append(ln)
    body = "\n".join(picked)
    if len(body) < 800:
        body += "\n\n" + (material or "")[: max_chars - len(body)]
    return body[:max_chars]


def build_audit_pack(table6: Path, out: Path, rng: random.Random) -> None:
    raw = load_json(table6)
    supported, unsupported = [], []
    # 完整超图臂的「无据」断言只有十余条，不足以做召回；二元臂同样有审计记录，
    # 且审计口径与方法无关，因此「无据」样本从两臂合并抽取（密钥里保留方法来源）。
    for arm in ("hyper", "binary"):
        for qi, rec in enumerate(raw[arm]):
            for it in (rec.get("audit") or {}).get("items") or []:
                row = (arm, qi, rec, it)
                (supported if it.get("supported") else unsupported).append(row)

    picked = rng.sample(supported, min(80, len(supported))) + \
             rng.sample(unsupported, min(20, len(unsupported)))
    rng.shuffle(picked)

    items, key_rows = [], []
    for i, (arm, qi, rec, it) in enumerate(picked, start=1):
        ev = (it.get("evidence") or "").strip()
        if it.get("supported"):
            blocks = [
                {"label": "断言", "text": it.get("statement", "")},
                {"label": "审计引用的依据", "text": ev or "（无）", "style": "quote"},
                {"label": "依据来源", "text": it.get("source", "")},
            ]
        else:
            blocks = [
                {"label": "断言", "text": it.get("statement", "")},
                {"label": "审计结论", "text": "判定为「未找到支持材料」。下面是该题检索到的材料摘要，请独立判断。"},
                {"label": "该题材料摘要", "text": _material_digest(rec.get("material") or ""),
                 "style": "context"},
            ]
        items.append({
            "id": f"G{i:03d}",
            "blocks": blocks,
            "fields": [
                {"key": "support", "label": "给定的材料是否足以支持这条断言？",
                 "options": ["足以支持", "部分支持", "不足以支持", "无法判断"]},
            ],
            "optional_text": "备注（缺了什么才能支持它）",
        })
        key_rows.append([f"G{i:03d}", arm, qi, "supported" if it.get("supported") else "unsupported",
                         it.get("source", ""), it.get("statement", "")])

    intro = ("本包用于校准审计智能体：80 条「判为有据」+ 20 条「判为无据」的断言混排。"
             "请在给定材料范围内判断，不要调用外部知识；材料是生成阶段实际检索到的内容摘要。")
    write_html(out / "标注工具.html", f"审计判定金标准（{len(items)} 条）", intro, "audit",
               "审计金标准.csv", items)
    header, rows_out = csv_rows(items)
    for who in ("A", "B"):
        write_csv(out / f"标注表_专家{who}.csv", header, [r[:] for r in rows_out])
    write_csv(out / "密钥.csv", ["编号", "方法", "题号", "机器判定", "依据来源", "断言"], key_rows)

    (out / "说明.md").write_text(
        "# 02 审计金标准\n\n"
        f"- 共 {len(items)} 条：80 条「有据」+ 20 条「无据」，混排；两位专家独立标注。\n"
        "- 标注只有一个字段：材料是否足以支持该断言（四选一）。\n"
        "- 「无据」样本从完整超图与纯二元关系两臂合并抽取（审计口径与方法无关），"
        "密钥里记录方法来源，便于分层分析。\n"
        "- `密钥.csv` **标注者不可见**，用于算审计器的 precision / recall / F1 与 Cohen's κ。\n",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------
# 03 端到端盲评
# ----------------------------------------------------------------------


METHODS = ("hyper", "binary", "lightrag", "web")
LABELS = ("A", "B", "C", "D")


def build_e2e_pack(table6: Path, out: Path, rng: random.Random) -> None:
    raw = load_json(table6)
    n = len(raw["hyper"])
    qids = rng.sample(range(n), min(15, n))
    items, key_rows = [], []
    for qi, q in enumerate(qids, start=1):
        order = list(METHODS)
        rng.shuffle(order)
        question = raw["hyper"][q]["query"].strip()
        blocks = [{"label": "问题", "text": question}]
        for lab, m in zip(LABELS, order):
            ans = (raw[m][q].get("answer") or "").strip()
            blocks.append({"label": f"解释 {lab}", "text": ans or "（无输出）"})
            key_rows.append([f"E{qi:03d}-{lab}", q, m])
        items.append({
            "id": f"E{qi:03d}",
            "blocks": blocks,
            "fields": [
                {"key": "complete", "label": "A 的机制链条完整性（1=缺失，5=完整）",
                 "options": ["1", "2", "3", "4", "5"]},
                {"key": "testable", "label": "A 是否给出可检验的下一步（1=没有，5=明确）",
                 "options": ["1", "2", "3", "4", "5"]},
                {"key": "useful", "label": "A 总体是否可用于科研（1=不可用，5=可直接用）",
                 "options": ["1", "2", "3", "4", "5"]},
            ],
            "optional_text": "一句话理由（可选）",
        })
    intro = ("每题给出四个方法的解释（A–D，顺序随机，标注者不知道哪个是本系统）。"
             "请分别给 A–D 的「机制链条完整性」打 1–5 分；可检验性与总体可用性两列在 Excel 中补评。")
    for it in items:
        it["fields"] = [
            {"key": "A_complete", "label": "解释 A：机制链条完整性（1–5）", "options": ["1", "2", "3", "4", "5"]},
            {"key": "B_complete", "label": "解释 B：机制链条完整性（1–5）", "options": ["1", "2", "3", "4", "5"]},
            {"key": "C_complete", "label": "解释 C：机制链条完整性（1–5）", "options": ["1", "2", "3", "4", "5"]},
            {"key": "D_complete", "label": "解释 D：机制链条完整性（1–5）", "options": ["1", "2", "3", "4", "5"]},
        ]
    write_html(out / "标注工具.html", "端到端盲评（15 题 × 4 方法）", intro, "e2e", "端到端盲评.csv", items)
    header, rows = csv_rows(items)
    for who in ("A", "B"):
        write_csv(out / f"标注表_专家{who}.csv", header, [r[:] for r in rows])
    write_csv(out / "密钥.csv", ["编号", "题号", "方法"], key_rows)

    (out / "说明.md").write_text(
        "# 03 端到端盲评\n\n"
        "- 15 题 × 4 个方法（完整超图 / 纯二元关系 / LightRAG / 联网检索），顺序随机。\n"
        "- 本工具每题给出四个解释（A–D），对「机制链条完整性」打 1–5 分；"
        "另两个维度（可检验性、总体可用性）见 CSV 列，建议直接在 Excel 里补。\n"
        "- `密钥.csv` 记录 A–D 与实际方法的对应，**标注者不可见**。\n"
        "- 用途：报告四位标注者对方法排序的一致性（Kendall's W），以及本系统相对基线的盲评均分。\n",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------
# 04 超边语义
# ----------------------------------------------------------------------


def _context_window(text: str, needle: str, width: int = 700) -> str:
    if not needle:
        return text[: width * 2]
    pos = text.find(needle[:60])
    if pos < 0:
        return text[: width * 2]
    lo = max(0, pos - width // 2)
    return text[lo: lo + width * 2]


def build_hyperedge_pack(kg_dir: Path, raw_md: Path, out: Path, rng: random.Random) -> None:
    candidates = []
    for p in sorted(kg_dir.glob("*_abl_Q8_agent_kg.json")):
        d = load_json(p)
        for h in d.get("hyperedges") or []:
            if len(h.get("entities") or []) >= 3:
                candidates.append((p.name, d.get("source_file") or "", h))
    rng.shuffle(candidates)
    picked = candidates[:100]

    items, rows = [], []
    for i, (kg_name, src_file, h) in enumerate(picked, start=1):
        ents = h.get("entities") or []
        ev = (h.get("evidence_sentence") or "").strip()
        md_path = raw_md / Path(src_file).name
        ctx = ""
        if md_path.exists():
            ctx = _context_window(md_path.read_text(encoding="utf-8", errors="replace"), ev)
        items.append({
            "id": f"H{i:03d}",
            "blocks": [
                {"label": "实体组合", "text": "、".join(ents)},
                {"label": "系统给出的机制描述", "text": h.get("description", "")},
                {"label": "原文证据句", "text": ev or "（无）", "style": "quote"},
                {"label": "上下文（原文片段）", "text": ctx or "（未找到原文片段）", "style": "context"},
            ],
            "fields": [
                {"key": "same_unit", "label": "这些实体在原文中是否确实构成同一个机制单元？",
                 "options": ["是", "部分", "否", "原文不足"]},
                {"key": "confidence", "label": "你对该判断的把握", "options": ["高", "中", "低"]},
            ],
            "optional_text": "理由（哪里对、哪里不对）",
        })
        rows.append([f"H{i:03d}", src_file, " | ".join(ents), h.get("description", ""), ev])

    intro = ("本包用于评估超边的**语义正确性**（不只是「原文支持这句话」，而是「这些实体是否真的属于同一机制」）。"
             "请以原文片段为准；若片段不足以判断，选「原文不足」，不要凭常识补全。")
    write_html(out / "标注工具.html", "超边语义核验（100 条）", intro, "hyperedge", "超边语义.csv", items)
    header, rows_out = csv_rows(items)
    for who in ("A", "B"):
        write_csv(out / f"标注表_专家{who}.csv", header, [r[:] for r in rows_out])
    write_csv(out / "抽样清单.csv", ["编号", "来源文件", "实体组合", "机制描述", "证据句"], rows)

    (out / "说明.md").write_text(
        "# 04 超边语义核验\n\n"
        "- 从 12 篇的 Q8 单篇图谱中随机抽 100 条超边（每篇 50 余条，尽量跨篇）。\n"
        "- 判断「这些实体是否确实构成同一机制单元」，四选一：是 / 部分 / 否 / 原文不足。\n"
        "- 这条指标回答的是审稿人最常问的「超边抽取的语义正确率是多少」；"
        "来源忠实度（表 4）不能替代它。\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="生成四类人工核验材料包")
    ap.add_argument("--table6", default="output/table6/table6_comparison_raw.json")
    ap.add_argument("--query-set", default="output/query_set/query_set.json")
    ap.add_argument("--kg-dir", default="data/final/_packsrc")
    ap.add_argument("--raw-md", default="data/raw/md")
    ap.add_argument("--out", default="human_eval_pack")
    args = ap.parse_args()

    base = Path(args.out)
    rng = random.Random(SEED)
    build_query_pack(Path(args.query_set), base / "01_题目质量", rng)
    build_audit_pack(Path(args.table6), base / "02_审计金标准", rng)
    build_e2e_pack(Path(args.table6), base / "03_端到端盲评", rng)
    build_hyperedge_pack(Path(args.kg_dir), Path(args.raw_md), base / "04_超边语义", rng)
    print("done ->", base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())