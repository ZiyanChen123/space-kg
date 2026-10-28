"""比较同一套机制解释流程在 Q8 图与 Q1 图上的表现（逐题配对）。

用法：python scripts/evaluation/compare_q1_q8_explanation.py
读 output/table6/table6_comparison.json 的 hyper 行（Q8 图）与
output/table6_q1/table6_q1.json 的 hyper 行（Q1 图），按问题配对检验。
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q8 = ROOT / "output" / "table6" / "table6_comparison.json"
Q1 = ROOT / "output" / "table6_q1" / "table6_q1.json"
OUT = ROOT / "output" / "table6_q1" / "q1_vs_q8_comparison.json"


def per_query(block):
    """把 summary[method] 展开成 {query: (n_supported, n)}。"""
    st = block.get("structural") or {}
    out = {}
    for row in st.get("per_query") or []:
        q = row.get("query")
        n = row.get("n") or 0
        if q is not None:
            out[q] = (row.get("n_supported") or 0, n)
    return out


def cliffs_delta(xs, ys):
    gt = lt = 0
    for x in xs:
        for y in ys:
            if x > y:
                gt += 1
            elif x < y:
                lt += 1
    return (gt - lt) / (len(xs) * len(ys)) if xs and ys else 0.0


def main():
    for p in (Q8, Q1):
        if not p.exists():
            print(f"缺文件: {p}")
            return 1
    d8 = json.loads(Q8.read_text(encoding="utf-8"))
    d1 = json.loads(Q1.read_text(encoding="utf-8"))
    b8 = d8["summary"]["hyper"]
    b1 = d1["summary"]["hyper"]
    p8, p1 = per_query(b8), per_query(b1)
    common = [q for q in p8 if q in p1]
    print(f"Q8 题数 {len(p8)}，Q1 题数 {len(p1)}，可配对 {len(common)}\n")

    def rate(t):
        s, n = t
        return (s / n) if n else None

    pairs = [(q, rate(p8[q]), rate(p1[q])) for q in common]
    pairs = [x for x in pairs if x[1] is not None and x[2] is not None]
    xs = [x[1] for x in pairs]
    ys = [x[2] for x in pairs]

    print(f"{'指标':<22}{'Q8 图':>12}{'Q1 图':>12}")
    s8 = b8.get("structural") or {}
    s1 = b1.get("structural") or {}
    print(
        f"{'断言支持率（合并）':<22}{s8.get('support_rate_pooled', 0):>11.2%}"
        f"{s1.get('support_rate_pooled', 0):>12.2%}"
    )
    print(f"{'断言数':<22}{s8.get('n_assertions', 0):>12}{s1.get('n_assertions', 0):>12}")
    sc8 = s8.get("source_counts") or {}
    sc1 = s1.get("source_counts") or {}
    print(f"{'内部来源断言':<22}{sc8.get('internal', 0):>12}{sc1.get('internal', 0):>12}")
    print(f"{'外部来源断言':<22}{sc8.get('external', 0):>12}{sc1.get('external', 0):>12}")

    st8 = d8.get("statistics") or {}
    st1 = d1.get("statistics") or {}
    a8 = st8.get("anchor_coverage_rate")
    a1 = st1.get("anchor_coverage_rate")
    if isinstance(a8, (int, float)) and isinstance(a1, (int, float)):
        print(f"{'锚点覆盖率':<22}{a8:>11.2%}{a1:>12.2%}")

    if pairs:
        try:
            from scipy.stats import wilcoxon

            diff = [x[1] - x[2] for x in pairs]
            nz = [d for d in diff if d != 0]
            if len(nz) >= 10:
                w = wilcoxon(nz)
                print(
                    f"\n配对 Wilcoxon（逐题支持率，n={len(nz)} 非零差）: W={w.statistic:.1f}, p={w.pvalue:.4g}"
                )
            else:
                print(f"\n非零差仅 {len(nz)} 题，不做 Wilcoxon")
        except Exception as e:  # noqa: BLE001
            print("\nWilcoxon 失败:", e)
        delta = cliffs_delta(xs, ys)
        print(f"Cliff's δ（Q8 vs Q1）= {delta:+.3f}")
        better = sum(1 for x in pairs if x[1] > x[2])
        worse = sum(1 for x in pairs if x[1] < x[2])
        print(
            f"逐题：Q8 更高 {better} 题，Q1 更高 {worse} 题，持平 {len(pairs) - better - worse} 题"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "n_paired": len(pairs),
                "q8_pooled": s8.get("support_rate_pooled"),
                "q1_pooled": s1.get("support_rate_pooled"),
                "cliffs_delta": cliffs_delta(xs, ys),
                "per_query": [{"query": q, "q8": a, "q1": b} for q, a, b in pairs],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n已写 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
