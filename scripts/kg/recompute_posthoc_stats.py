"""用已有判定缓存重算 5 张图谱的残留重复/冲突统计（不调用 LLM）。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent.analysis.kg_stats import load_kg, structural_counts  # noqa: E402
from agent.analysis.statistics import fisher_two_sided  # noqa: E402
from scripts.kg.stats_conflict import (  # noqa: E402
    ConflictScanner,
    FactRecluster,
    generate_table4,
)

GRAPHS = {
    "Q1": ROOT / "data/final/kg_global_Q1.db",
    "Q8": ROOT / "data/final/kg_global_Q8.db",
    "single": ROOT / "output/baseline_single_agent/kg_global.json",
    "KARMA": ROOT / "data/final/kg_global_KARMA.db",
    "KGGEN": ROOT / "data/final/kg_global_KGGEN.db",
}
LABEL = {
    "Q1": "本系统 Q1",
    "Q8": "本系统 Q8",
    "single": "单智能体",
    "KARMA": "KARMA",
    "KGGEN": "kg-gen",
}


def main() -> None:
    out = {}
    for key, path in GRAPHS.items():
        cache_p = ROOT / "data/reports" / f"rejudge_{key}" / "judgments_cache.json"
        if not cache_p.exists():
            print(f"{key}: 缺缓存")
            continue
        cache = json.loads(cache_p.read_text(encoding="utf-8"))
        kg = load_kg(path)
        c = structural_counts(kg)
        groups, _ = ConflictScanner(kg, hyperedge_threshold=0.6).scan_all()
        judgments = []
        for g in groups:
            v = cache.get(g.group_id)
            judgments.append(FactRecluster(**v) if v else None)
        stats = generate_table4(
            groups=groups,
            judgments=judgments,
            kg_stats={
                "total_entities": c["entity"],
                "total_binary": c["binary"],
                "total_hyperedges": c["hyperedge"],
            },
            conflict_stats={},
            hyperedge_threshold=0.6,
        )
        out[key] = {"kg": c, "dup": stats["duplicate_counts"], "conf": stats["conflict_counts"]}
        (ROOT / "data/reports" / f"rejudge_{key}" / "stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        d, cf = stats["duplicate_counts"], stats["conflict_counts"]
        print(
            f"{LABEL[key]:<12} 二元 {c['binary']:>6}  重复 {d['binary']:>4} "
            f"({d['binary'] / max(1, c['binary']) * 100:5.2f}%)  冲突 {cf['binary']:>4} "
            f"({cf['binary'] / max(1, c['binary']) * 100:5.2f}%)   | 超边 {c['hyperedge']:>5} "
            f"重复 {d['hyperedge']:>4} 冲突 {cf['hyperedge']:>3}"
        )

    print("\n=== 与本系统 Q8 的 Fisher 检验（二元）===")
    q8 = out["Q8"]
    for k, v in out.items():
        if k == "Q8":
            continue
        pd_ = fisher_two_sided(
            v["dup"]["binary"], v["kg"]["binary"], q8["dup"]["binary"], q8["kg"]["binary"]
        )
        pc_ = fisher_two_sided(
            v["conf"]["binary"], v["kg"]["binary"], q8["conf"]["binary"], q8["kg"]["binary"]
        )
        print(f"  {LABEL[k]:<12} 重复 p={pd_:.3g}   冲突 p={pc_:.3g}")

    print("\n=== Q1 vs Q8（全部四类）===")
    q1 = out["Q1"]
    for kind, idx in (
        ("二元重复", "binary"),
        ("超边重复", "hyperedge"),
        ("二元冲突", "binary"),
        ("超边冲突", "hyperedge"),
    ):
        if "重复" in kind:
            a, b = q1["dup"][idx], q8["dup"][idx]
        else:
            a, b = q1["conf"][idx], q8["conf"][idx]
        n1 = q1["kg"]["binary"] if idx == "binary" else q1["kg"]["hyperedge"]
        n2 = q8["kg"]["binary"] if idx == "binary" else q8["kg"]["hyperedge"]
        print(f"  {kind:<8} Q1 {a}/{n1}  Q8 {b}/{n2}  p = {fisher_two_sided(a, n1, b, n2):.3g}")


if __name__ == "__main__":
    main()
