#!/usr/bin/env python
"""诊断：配置间的忠实率差异，是不是「实体名与原文逐字形式不一致」造成的？

背景
----
实测 Q8（完整后处理）的加权忠实率 0.575，低于 Q1（无后处理）的 0.608。
一个自然的怀疑是：实体规范化、语义去重、迭代修正把实体名改成了非原文的规范形式，
裁判在条目所属的原文分块里找不到对应表述，于是判「不忠实 / 无原文依据」——
若真如此，掉分的是**命名**而不是**抽取内容**，结论的解读会完全不同。

本脚本给出可证伪的检验，**全部离线、不调 LLM**（只读核验记录 + 分块缓存 + KG）：

1. surface-match：条目里的实体名是否逐字出现在其所属原文分块中；
2. 「无原文依据」是否集中在 surface-match 失败的条目上；
3. **控制 surface-match 后**，两组差异是否缩小
   （若缩小 → 命名驱动；若不变 → 不是命名驱动）；
4. KG 实体级：``name`` 是否真被规范化改掉（与 ``original_names`` 对比）；
5. 错误类型分布是否出现某一组特有的错误激增。

用法（集群上跑，分块缓存都在那）::

    ~/miniconda3/envs/langgraph_env/bin/python scripts/kg/diagnose_faithfulness_naming.py

实测结论（2026-10-13，单次核验口径）：**否证**了「规范化导致掉分」——
Q8 只有 0.2%（12/5501）的实体被改名，且控制 surface-match 后差异并未缩小
（名字可逐字匹配层差 −0.039，与未分层的 −0.032 相当）。
观测到的 3.2 个百分点差异属于抽样噪声（bootstrap 95%CI 含 0）。

表 5 改用「多次判定取多数票」口径后（``--repeats``），两个差值都进一步趋近于零
（匹配层 +0.004、未分层 −0.005），结论不变。
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.reasoning.chunk_store import ChunkStore  # noqa: E402
from src.kgstore import existing_kg_path, load_kg  # noqa: E402

# (标签, 核验结果, 分块缓存后缀, 对应全局 KG)
RUNS = [
    ("Q8", "output/stats/grounding_Q8_run2.json", "abl_Q8_agent", "data/final/kg_global_Q8.db"),
    (
        "Q1",
        "output/stats/grounding_Q1_run2.json",
        "abl_P4_direct_noconf_nodedup",
        "data/final/kg_global_Q1.db",
    ),
]

#: 换成「多次判定取多数票」的核验明细时用这套（表 5 与正文口径改了之后）。
RUNS_REPEATS = [
    ("Q8", "output/stats/grounding_Q8_rep3.json", "abl_Q8_agent", "data/final/kg_global_Q8.db"),
    (
        "Q1",
        "output/stats/grounding_Q1_rep3.json",
        "abl_P4_direct_noconf_nodedup",
        "data/final/kg_global_Q1.db",
    ),
]

_BIN_RE = re.compile(r"^\((.+?)\)\s*--\[.+?\]-->\s*\((.+?)\)$")
_HYP_RE = re.compile(r"^\((.+?)\)\s*->")


def entities_of(rec: dict) -> list:
    """从核验记录的 unit 字符串里取出实体名列表。"""
    u = (rec.get("unit") or "").strip()
    if rec.get("kind") == "binary":
        m = _BIN_RE.match(u)
        return [m.group(1), m.group(2)] if m else []
    m = _HYP_RE.match(u)
    if not m:
        return []
    return [x.strip() for x in m.group(1).split(",") if x.strip()]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def weighted(recs: list) -> float:
    s = 0.0
    for r in recs:
        v = r.get("verdict")
        s += 1.0 if v == "faithful" else (0.5 if v == "partially_faithful" else 0.0)
    return s / max(len(recs), 1)


def load_rows() -> list:
    """每条核验记录补上「实体名能否逐字对上所属原文块」。"""
    rows = []
    for tag, rel_path, suffix, _kg in RUNS:
        path = ROOT / rel_path
        if not path.exists():
            print(f"[skip] 缺 {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        store = ChunkStore(cache_suffix=suffix)
        for r in data.get("records", []):
            if not r.get("verdict"):
                continue
            ents = entities_of(r)
            text = ""
            if r.get("chunk_index") is not None and r.get("chunk_source"):
                res = store.get_chunks(r["chunk_source"], [int(r["chunk_index"])])
                text = " ".join(c.text for c in res.found)
            low = norm(text)
            hit = sum(1 for e in ents if norm(e) and norm(e) in low)
            rows.append(
                {
                    "cfg": tag,
                    "kind": r.get("kind"),
                    "verdict": r.get("verdict"),
                    "error_type": r.get("error_type") or "-",
                    "unit": r.get("unit", ""),
                    "n_ent": len(ents),
                    "n_hit": hit,
                    "all_hit": bool(ents) and hit == len(ents),
                }
            )
    return rows


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="忠实率差异是否由命名造成（纯离线）")
    ap.add_argument(
        "--repeats",
        action="store_true",
        help="改用「多次判定取多数票」的核验明细（表 5 改口径后用这个）",
    )
    args = ap.parse_args()

    global RUNS
    if args.repeats:
        RUNS = RUNS_REPEATS
        print("口径：多次判定取多数票（grounding_Q*_rep3.json）\n")
    else:
        print("口径：单次核验（grounding_Q*_run2.json）\n")

    rows = load_rows()
    if not rows:
        print("没有可用的核验记录")
        return 1
    print(f"共 {len(rows)} 条记录\n")

    # ---- 1. surface-match 率 ----
    print("【1】实体名逐字出现在所属原文块的比例（surface-match）")
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        a = g[(r["cfg"], r["kind"])]
        a[0] += 1
        a[1] += 1 if r["all_hit"] else 0
    for k in sorted(g):
        tot, ok = g[k]
        print(f"   {k[0]} {str(k[1]):<10} 全部命中 {ok:>3}/{tot} = {ok / max(tot, 1):.2f}")

    # ---- 2. 「无原文依据」是否与 surface-match 失败相关 ----
    print("\n【2】「无原文依据」是否集中在「名字对不上原文」的条目")
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        a = g[(r["cfg"], "名字全部命中" if r["all_hit"] else "名字未全部命中")]
        a[0] += 1
        a[1] += 1 if r["verdict"] == "not_in_passage" else 0
    for k in sorted(g):
        tot, np_ = g[k]
        print(f"   {k[0]} / {k[1]:<14} not_in_passage {np_:>3}/{tot} = {np_ / max(tot, 1):.2f}")

    # ---- 3. 控制 surface-match 后的差异 ----
    print("\n【3】控制「名字能否对上原文」后，Q8 与 Q1 的加权忠实率")
    for kind in ("binary", "hyperedge"):
        for cond in (True, False):
            label = "名字全部命中" if cond else "名字未全部命中"
            a = [r for r in rows if r["kind"] == kind and r["cfg"] == "Q8" and r["all_hit"] == cond]
            b = [r for r in rows if r["kind"] == kind and r["cfg"] == "Q1" and r["all_hit"] == cond]
            if not a or not b:
                continue
            print(
                f"   {kind:<10} {label:<14} Q8 {weighted(a):.3f} (n={len(a):>3})  "
                f"Q1 {weighted(b):.3f} (n={len(b):>3})  差 {weighted(a) - weighted(b):+.3f}"
            )

    print("\n【4】只看名字能对上原文的条目（排除命名因素干扰）")
    for kind in ("binary", "hyperedge", None):
        sel = [r for r in rows if r["all_hit"] and (kind is None or r["kind"] == kind)]
        a = [r for r in sel if r["cfg"] == "Q8"]
        b = [r for r in sel if r["cfg"] == "Q1"]
        print(
            f"   {kind or '合计':<10} Q8 {weighted(a):.3f} (n={len(a):>3})  "
            f"Q1 {weighted(b):.3f} (n={len(b):>3})  差 {weighted(a) - weighted(b):+.3f}"
        )
    print("   （对照）不控制：")
    for kind in ("binary", "hyperedge", None):
        sel = [r for r in rows if (kind is None or r["kind"] == kind)]
        a = [r for r in sel if r["cfg"] == "Q8"]
        b = [r for r in sel if r["cfg"] == "Q1"]
        print(
            f"   {kind or '合计':<10} Q8 {weighted(a):.3f} (n={len(a):>3})  "
            f"Q1 {weighted(b):.3f} (n={len(b):>3})  差 {weighted(a) - weighted(b):+.3f}"
        )

    # ---- 5. 完整判定分布 ----
    print("\n【5】按 surface-match 分组的完整判定分布")
    for tag, _rp, _suf, _kg in RUNS:
        gg = defaultdict(Counter)
        tot = Counter()
        for r in rows:
            if r["cfg"] != tag:
                continue
            gg[r["all_hit"]][r["verdict"]] += 1
            tot[r["all_hit"]] += 1
        for ok in (True, False):
            c = gg[ok]
            print(
                f"   {tag} {'名字全命中' if ok else '名字未全命中'} n={tot[ok]:>3}  "
                f"忠实 {c['faithful']:>3} 部分 {c['partially_faithful']:>3} "
                f"不忠实 {c['unfaithful']:>3} 无依据 {c['not_in_passage']:>3}"
            )

    # ---- 6. 错误类型 ----
    print("\n【6】错误类型分布")
    for tag, _rp, _suf, _kg in RUNS:
        c = Counter(r["error_type"] for r in rows if r["cfg"] == tag)
        print(f"   {tag}: {dict(c.most_common())}")

    # ---- 7. 规范化到底改了多少名字 ----
    print("\n【7】规范化到底改了多少实体名（KG 实体级，决定性证据）")
    for tag, _rp, _suf, kg_rel in RUNS:
        p = existing_kg_path(ROOT / kg_rel)
        if p is None:
            continue
        ents = load_kg(p).get("knowledge_nodes", [])
        renamed = with_orig = 0
        for e in ents:
            orig = [o for o in (e.get("original_names") or []) if isinstance(o, str) and o.strip()]
            if not orig:
                continue
            with_orig += 1
            if norm(e.get("name", "")) not in {norm(o) for o in orig}:
                renamed += 1
        print(
            f"   {tag}: 实体 {len(ents)}，有 original_names 的 {with_orig}，"
            f"规范名≠任一原名的 {renamed} ({renamed / max(with_orig, 1):.1%})"
        )

    # ---- 8. 实例 ----
    print("\n【8】实例：Q8 中「名字对不上原文」且判不忠实/无依据的条目")
    n = 0
    for r in rows:
        if (
            r["cfg"] == "Q8"
            and not r["all_hit"]
            and r["verdict"] in ("not_in_passage", "unfaithful")
        ):
            print(f"   [{r['kind']}/{r['verdict']}] {r['unit'][:110]}")
            n += 1
            if n >= 8:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
