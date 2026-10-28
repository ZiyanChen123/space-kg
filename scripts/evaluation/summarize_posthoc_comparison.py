"""汇总 5 张图谱在阈值 0.6 下的事后重复/冲突统计，并对本系统与各基线做 Fisher 检验。

输入：data/reports/rejudge_{Q1,Q8,single,KARMA,KGGEN}/stats.json（由 rejudge 脚本产出）
输出：终端表格 + data/reports/rejudge_summary.json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent.analysis.statistics import fisher_two_sided  # noqa: E402

REP = ROOT / "data" / "reports"
NAMES = [
    ("Q1", "本系统 Q1（无后处理）"),
    ("Q8", "本系统 Q8（完整）"),
    ("single", "单智能体基线"),
    ("KARMA", "KARMA"),
    ("KGGEN", "kg-gen"),
]


def main() -> None:
    data = {}
    for key, _ in NAMES:
        p = REP / f"rejudge_{key}" / "stats.json"
        if not p.exists():
            print(f"!! 缺 {p.relative_to(ROOT)}")
            continue
        data[key] = json.loads(p.read_text(encoding="utf-8"))

    print(f"可用图谱 {len(data)}/{len(NAMES)}\n")
    hdr = f"{'图谱':<20}{'二元':>8}{'二元重复':>10}{'重复率':>9}{'二元冲突':>10}{'冲突率':>9}{'超边':>8}{'超边重复':>10}{'重复率':>9}"
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for key, label in NAMES:
        if key not in data:
            continue
        d = data[key]
        ks = d["kg_stats"]
        dup, conf = d["duplicate_counts"], d["conflict_counts"]
        nb, nh = ks["total_binary"], ks["total_hyperedges"]
        db, dh = dup["binary"], dup["hyperedge"]
        cb, ch = conf["binary"], conf["hyperedge"]
        print(
            f"{label:<20}{nb:>8}{db:>10}{db / max(1, nb) * 100:>8.2f}%"
            f"{cb:>10}{cb / max(1, nb) * 100:>8.2f}%"
            f"{nh:>8}{dh:>10}{(dh / nh * 100 if nh else 0):>8.2f}%"
        )
        rows.append(
            {
                "key": key,
                "label": label,
                "n_binary": nb,
                "n_hyper": nh,
                "dup_binary": db,
                "dup_hyper": dh,
                "conf_binary": cb,
                "conf_hyper": ch,
                "n_failed": (d.get("rejudge") or {}).get("n_failed"),
                "n_judged": (d.get("rejudge") or {}).get("n_judged"),
            }
        )

    print("\n=== 与本系统 Q8 的 Fisher 检验（双侧，二元关系重复/冲突）===")
    q8 = next((r for r in rows if r["key"] == "Q8"), None)
    if q8:
        for r in rows:
            if r["key"] == "Q8":
                continue
            p_dup = fisher_two_sided(
                r["dup_binary"], r["n_binary"], q8["dup_binary"], q8["n_binary"]
            )
            p_conf = fisher_two_sided(
                r["conf_binary"], r["n_binary"], q8["conf_binary"], q8["n_binary"]
            )
            print(f"  {r['label']:<20} 重复 p={p_dup:.3g}  冲突 p={p_conf:.3g}")

    print("\n=== 各图判定量 ===")
    for r in rows:
        print(f"  {r['label']:<20} 判定组 {r['n_judged']}，失败 {r['n_failed']}")

    (REP / "rejudge_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n已写 {REP / 'rejudge_summary.json'}")


if __name__ == "__main__":
    main()
