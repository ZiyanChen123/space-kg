"""汇总各配置每篇结果里的 conflict_stats，得到真实累计拦截率（对照全局 metadata）。"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"


def main() -> None:
    print(
        f"{'配置':<8}{'篇数':>5}{'二元候选':>10}{'二元丢弃':>9}{'二元率':>9}"
        f"{'超边候选':>10}{'超边丢弃':>9}{'超边率':>9}"
    )
    print("-" * 70)

    for d in sorted(OUT.glob("abl_*")):
        if not d.is_dir():
            continue
        tot = defaultdict(int)
        n = 0
        missing = 0
        for f in sorted(d.glob("*_result.json")):
            n += 1
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                missing += 1
                continue
            cs = None
            if isinstance(j, dict):
                cs = j.get("conflict_stats") or (j.get("metadata") or {}).get("conflict_stats")
            if not cs:
                missing += 1
                continue
            for k in (
                "binary_candidates",
                "binary_discarded",
                "hyperedge_candidates",
                "hyperedge_discarded",
            ):
                v = cs.get(k)
                if v is None and k.endswith("_rate"):
                    continue
                tot[k] += int(v or 0)
        bc, bd = tot["binary_candidates"], tot["binary_discarded"]
        hc, hd = tot["hyperedge_candidates"], tot["hyperedge_discarded"]
        br = f"{bd / bc * 100:.3f}%" if bc else "—"
        hr = f"{hd / hc * 100:.3f}%" if hc else "—"
        print(
            f"{d.name:<8}{n:>5}{bc:>10}{bd:>9}{br:>9}{hc:>10}{hd:>9}{hr:>9}"
            + (f"   (缺 {missing})" if missing else "")
        )


if __name__ == "__main__":
    main()
