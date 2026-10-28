"""对比重测与原始判定：逐组一致性 + 新计数 + Fisher 检验。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent.analysis.statistics import fisher_two_sided  # noqa: E402

OLD = {
    "Q1": ROOT / "data/reports/conflict_Q1.json/kg_global_Q1",
    "Q8": ROOT / "data/reports/conflict_Q8_rebuilt/kg_global_Q8",
}
NEW = {k: ROOT / f"data/reports/rejudge_{k}" for k in ("Q1", "Q8")}


def as_set(groups):
    return frozenset(frozenset(g) for g in (groups or []))


def main() -> None:
    print("=== 判定一致性（同一组 ID 下 conflict_groups 是否相同）===")
    for tag in ("Q1", "Q8"):
        old = json.loads((OLD[tag] / "judgments_cache.json").read_text(encoding="utf-8"))
        new = json.loads((NEW[tag] / "judgments_cache.json").read_text(encoding="utf-8"))
        common = [k for k in old if k in new]
        same_c = sum(
            1
            for k in common
            if as_set(old[k].get("conflict_groups")) == as_set(new[k].get("conflict_groups"))
        )
        same_s = sum(
            1
            for k in common
            if as_set(old[k].get("same_fact_groups")) == as_set(new[k].get("same_fact_groups"))
        )
        print(f"{tag}: 共同组 {len(common)}（旧 {len(old)}，新 {len(new)}）")
        print(
            f"     conflict_groups 完全一致 {same_c} ({same_c / len(common) * 100:.1f}%)，"
            f"same_fact 完全一致 {same_s} ({same_s / len(common) * 100:.1f}%)"
        )
        # 只比超边组
        hyp = [k for k in common if not k.startswith("binary")]
        if hyp:
            sc = sum(
                1
                for k in hyp
                if as_set(old[k].get("conflict_groups")) == as_set(new[k].get("conflict_groups"))
            )
            print(f"     超边组 {len(hyp)} 个，conflict 一致 {sc} ({sc / len(hyp) * 100:.1f}%)")

    print("\n=== 新计数 vs 旧计数 ===")
    for tag in ("Q1", "Q8"):
        o = json.loads((OLD[tag] / "stats.json").read_text(encoding="utf-8"))
        n = json.loads((NEW[tag] / "stats.json").read_text(encoding="utf-8"))
        print(f"{tag}:")
        for kind in ("binary", "hyperedge"):
            print(
                f"   {kind:<10} 重复 旧 {o['duplicate_counts'][kind]:>4} -> 新 {n['duplicate_counts'][kind]:>4}   |"
                f"  冲突 旧 {o['conflict_counts'][kind]:>4} -> 新 {n['conflict_counts'][kind]:>4}"
            )

    print("\n=== 用新计数重做 Fisher ===")
    q1 = json.loads((NEW["Q1"] / "stats.json").read_text(encoding="utf-8"))
    q8 = json.loads((NEW["Q8"] / "stats.json").read_text(encoding="utf-8"))
    rows = [
        (
            "事后重复残留（二元关系）",
            q1["duplicate_counts"]["binary"],
            q1["kg_stats"]["total_binary"],
            q8["duplicate_counts"]["binary"],
            q8["kg_stats"]["total_binary"],
        ),
        (
            "事后重复残留（超边）",
            q1["duplicate_counts"]["hyperedge"],
            q1["kg_stats"]["total_hyperedges"],
            q8["duplicate_counts"]["hyperedge"],
            q8["kg_stats"]["total_hyperedges"],
        ),
        (
            "事后冲突残留（二元关系）",
            q1["conflict_counts"]["binary"],
            q1["kg_stats"]["total_binary"],
            q8["conflict_counts"]["binary"],
            q8["kg_stats"]["total_binary"],
        ),
        (
            "事后冲突残留（超边）",
            q1["conflict_counts"]["hyperedge"],
            q1["kg_stats"]["total_hyperedges"],
            q8["conflict_counts"]["hyperedge"],
            q8["kg_stats"]["total_hyperedges"],
        ),
    ]
    for name, a, n1, b, n2 in rows:
        p = fisher_two_sided(a, n1, b, n2)
        verdict = "显著" if p < 0.05 else "不显著"
        print(
            f"{name:<24} Q1 {a:>4}/{n1} ({a / n1 * 100:6.3f}%)  Q8 {b:>4}/{n2} ({b / n2 * 100:6.3f}%)"
            f"  p = {p:.3g}  {verdict}"
        )


if __name__ == "__main__":
    main()
