#!/usr/bin/env python
"""build_human_eval_pack.py — 生成人工校核用的标注包（盲法，双人独立）。

设计
----
- **抽样**：从表 5 的 400 条（Q1/Q8 × 二元/超边 各 100）里**分层**抽，每个格 N 条；
  用固定种子，可复现。
- **盲法**：标注表里**不含**裁判的判定；裁判判定、三次投票、依据句另存一份「密钥」文件，
  分析阶段才读取。
- **材料完整**：每条都附**所属原文分块的全文**——没有原文，人工无法判断「忠实」。
- **分类沿用裁判口径**：忠实 / 部分忠实 / 不忠实 / 原文中找不到该表述，
  这样人与机器可以在同一套标签上算一致性（Cohen's κ）。

产物（默认 ``human_eval_pack/``）::

    标注说明.md             任务说明、判定口径、注意事项
    标注表_专家A.xlsx        待填（含原文分块）
    标注表_专家B.xlsx        同上（独立标注）
    标注表.csv              同一批条目的纯文本版，便于用别的方式填
    裁判判定_密钥.csv        裁判判定与投票分布（勿交标注者）
    抽样清单.csv            编号 -> 配置/类型/来源，便于溯源

用法::

    python scripts/data_prep/build_human_eval_pack.py --per-cell 25 --seed 20261017
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SOURCES = {
    "Q1": ROOT / "output" / "stats" / "grounding_Q1_rep3.json",
    "Q8": ROOT / "output" / "stats" / "grounding_Q8_rep3.json",
}
LABELS = ["忠实", "部分忠实", "不忠实", "原文中找不到该表述"]
MAP = {
    "faithful": "忠实",
    "partially_faithful": "部分忠实",
    "unfaithful": "不忠实",
    "not_in_passage": "原文中找不到该表述",
}


def load_records() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for cfg, path in SOURCES.items():
        if not path.exists():
            print(f"!! 缺少 {path}")
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        for r in d.get("records") or []:
            out.append(
                {
                    "config": cfg,
                    "kind": r.get("kind"),
                    "unit": r.get("unit") or "",
                    "verdict_key": r.get("verdict"),
                    "verdict": MAP.get(str(r.get("verdict")), str(r.get("verdict"))),
                    "votes": r.get("votes") or {},
                    "unanimous": r.get("unanimous"),
                    "span": r.get("span") or "",
                    "reason": r.get("reason") or "",
                    "chunk_source": r.get("chunk_source") or "",
                    "chunk_index": r.get("chunk_index"),
                    "suffix": d.get("cache_suffix") or "",
                }
            )
    return out


def fetch_chunks(recs: List[Dict[str, Any]]) -> None:
    """把原文分块正文补进每条记录（就地写 rec['chunk_text']）。"""
    from agent.reasoning.chunk_store import ChunkStore

    stores: Dict[str, Any] = {}
    for cfg in ("Q1", "Q8"):
        suffix = next((r["suffix"] for r in recs if r["config"] == cfg and r["suffix"]), None)
        stores[cfg] = ChunkStore(cache_suffix=suffix) if suffix else ChunkStore()
    for r in recs:
        r["chunk_text"] = ""
        store = stores.get(r["config"])
        if not store or not r["chunk_source"] or r["chunk_index"] is None:
            continue
        try:
            got = store.get_chunks(r["chunk_source"], [int(r["chunk_index"])])
        except Exception as e:  # noqa: BLE001
            r["chunk_text"] = f"(取原文失败: {e})"
            continue
        found = getattr(got, "found", None) or []
        texts = []
        for c in found:
            t = getattr(c, "text", None)
            if t is None and isinstance(c, dict):
                t = c.get("text") or c.get("content")
            if t:
                texts.append(str(t))
        if not texts and getattr(got, "missing", None):
            r["chunk_text"] = f"(分块 {got.missing} 缺失)"
            continue
        r["chunk_text"] = "\n".join(texts)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成人工校核标注包")
    ap.add_argument("--per-cell", type=int, default=25, help="每个（配置×类型）抽几条")
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--out", default=str(ROOT / "human_eval_pack"))
    args = ap.parse_args()

    recs = load_records()
    if not recs:
        print("!! 没有可用记录")
        return 1
    fetch_chunks(recs)
    no_chunk = [r for r in recs if not r["chunk_text"].strip()]
    usable = [r for r in recs if r["chunk_text"].strip()]
    print(f"记录 {len(recs)} 条，能取到原文 {len(usable)}，取不到 {len(no_chunk)}")

    rng = random.Random(args.seed)
    cells: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in usable:
        cells.setdefault((r["config"], r["kind"]), []).append(r)
    picked: List[Dict[str, Any]] = []
    for key in sorted(cells):
        pool = sorted(cells[key], key=lambda x: x["unit"])
        rng.shuffle(pool)
        picked.extend(pool[: args.per_cell])
        print(f"  {key[0]}/{key[1]}: 池 {len(pool)} -> 抽 {min(args.per_cell, len(pool))}")

    for i, r in enumerate(picked, 1):
        r["no"] = f"H{i:03d}"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    head = [
        "编号",
        "条目类型",
        "条目内容（待判断）",
        "原文分块全文（判断依据）",
        "判定",
        "依据句（可选，从原文中摘）",
        "备注",
    ]
    for who in ("A", "B"):
        rows = [
            [
                r["no"],
                "二元关系" if r["kind"] == "binary" else "超边",
                r["unit"],
                r["chunk_text"],
                "",
                "",
                "",
            ]
            for r in picked
        ]
        csv_path = out / f"标注表_专家{who}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
        _write_xlsx(out / f"标注表_专家{who}.xlsx", head, rows)
        print(f"  写出 {csv_path.name} / .xlsx（{len(rows)} 行）")

    with open(out / "标注表.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in picked:
            w.writerow(
                [
                    r["no"],
                    "二元关系" if r["kind"] == "binary" else "超边",
                    r["unit"],
                    r["chunk_text"],
                    "",
                    "",
                    "",
                ]
            )

    with open(out / "裁判判定_密钥.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "编号",
                "配置",
                "条目类型",
                "裁判判定",
                "三次投票",
                "三次是否一致",
                "裁判摘的依据句",
                "裁判理由",
                "来源文件",
                "分块号",
            ]
        )
        for r in picked:
            w.writerow(
                [
                    r["no"],
                    r["config"],
                    "二元关系" if r["kind"] == "binary" else "超边",
                    r["verdict"],
                    json.dumps(r["votes"], ensure_ascii=False),
                    "是" if r["unanimous"] else "否",
                    r["span"],
                    r["reason"],
                    r["chunk_source"],
                    r["chunk_index"],
                ]
            )

    with open(out / "抽样清单.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["编号", "配置", "条目类型", "来源文件", "分块号", "原文长度"])
        for r in picked:
            w.writerow(
                [
                    r["no"],
                    r["config"],
                    r["kind"],
                    r["chunk_source"],
                    r["chunk_index"],
                    len(r["chunk_text"]),
                ]
            )
    if no_chunk:
        with open(out / "取不到原文_已剔除.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["配置", "类型", "条目", "来源文件", "分块号"])
            for r in no_chunk:
                w.writerow([r["config"], r["kind"], r["unit"], r["chunk_source"], r["chunk_index"]])

    (out / "标注说明.md").write_text(
        _README(len(picked), args.per_cell, args.seed), encoding="utf-8"
    )
    print(f"\n完成：{out}")
    print(
        f"  条目 {len(picked)} 条，平均原文长度 "
        f"{sum(len(r['chunk_text']) for r in picked) // max(len(picked), 1)} 字符"
    )
    return 0


def _write_xlsx(path: Path, head: List[str], rows: List[List[Any]]) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
    except Exception:  # noqa: BLE001
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "标注"
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
    for r in rows:
        ws.append(r)
    widths = [8, 12, 46, 80, 14, 46, 18]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(str(path))


def _README(n: int, per_cell: int, seed: int) -> str:
    return f"""# 人工校核标注说明

## 这批是什么

从表 5 的 400 条抽样条目中**分层抽取 {n} 条**（Q1/Q8 × 二元关系/超边，每格 {per_cell} 条；
固定随机种子 {seed}，可复现）。目的是给「来源忠实度」这一步补上**人类锚点**：
既评估专家之间的一致性，也评估裁判（LLM）与专家判断的一致性。

## 怎么标

- `标注表_专家A.xlsx` 与 `标注表_专家B.xlsx` 内容相同、**请两位标注者各自独立完成，不要互相商量**。
- 每条给两样东西：
  1. **判定**：四选一，填在「判定」列（可直接写中文标签）
     - `忠实`：原文分块明确支持该条目，且方向、类型、论元都对
     - `部分忠实`：原文支持该条目的主要意思，但存在部分偏差（程度、条件、范围等）
     - `不忠实`：原文与条目矛盾，或把不相关的表述当依据，或凭空编造
     - `原文中找不到该表述`：通读原文分块，找不到任何能对应这条目的表述
  2. **依据句**（可选但强烈建议）：从「原文分块全文」里**原样摘一句**最支持/最接近的句子；
     若选「原文中找不到该表述」则留空。
- 「备注」列可写不确定之处；**不确定就写不确定，不要猜**。

## 注意

- **不要看** `裁判判定_密钥.csv`——那是机器判定，留着最后算一致性用的。标注完再交给分析脚本。
- 每条约 30–60 秒，`{n}` 条预计 **1–1.5 小时**。
- 原文分块是论文正文的**连续片段**（约 3000 字符），可能与条目跨度不完全对齐，这是正常的。

## 结果怎么发回

- 标完（或标到一半想收工）时，点页面上的 **「导出结果 CSV」** 按钮，浏览器会下载
  `标注表_专家A.csv`（B 版对应 `标注表_专家B.csv`）。
- **只需要把这个 CSV 发回给研究者**，不用发网页文件。
- 中途可以随时导出保存；页面也会自动记住进度（同一台电脑、同一浏览器重新打开可继续）。
- CSV 是 UTF-8 带 BOM 写出的，双击用 Excel 打开中文不会乱码。

## 研究者拿到结果之后

把两位专家的 CSV 放进 `human_eval_pack/`（文件名已对上，直接覆盖同名文件），然后：

```
python scripts/figures/human_eval_report.py --pack human_eval_pack
```

会输出：专家间一致率与 Cohen's κ（四分类）、有序三分类的线性/二次加权 κ、
裁判 vs 专家的一致率与 κ、混淆矩阵、按类型/配置分层，以及三方加权忠实率对比，
并写入 `human_eval_report.md` / `.json`，可直接填论文表 8。分歧条目讨论后再定稿。
"""


if __name__ == "__main__":
    raise SystemExit(main())
