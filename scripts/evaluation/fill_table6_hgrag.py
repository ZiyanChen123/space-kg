#!/usr/bin/env python
"""fill_table6_hgrag.py — 从重算后的表 6 统计里取出 HyperGraphRAG 那一列的值。

用法::

    python scripts/evaluation/fill_table6_hgrag.py \
        --stats output/table6/table6_comparison_with_hgrag_out_stats.json \
        --method hypergraphrag

输出两样东西：
1. 论文表 6 里对应几行的**成稿字符串**（可直接粘进 ``paper_revision/manuscript.py``）；
2. 一份 JSON，方便其他脚本使用。

依赖评测脚本 ``build_statistics`` 的输出结构：
``assertion_support_rate.distributions[method]`` / ``threshold_rate[method]`` /
``source_counts[method]`` / ``anchor_coverage_rate.distributions[method]`` /
``surprise.distributions[method]``。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def fmt_ci(ci: Any) -> str:
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"
    return "待填"


def pick(d: Dict[str, Any], *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--method", default="hypergraphrag")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    d = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    m = args.method

    dist = (d.get("assertion_support_rate") or {}).get("distributions", {}).get(m, {})
    thr = (d.get("threshold_rate") or {}).get(m, {})
    src = (d.get("source_counts") or {}).get(m, {})
    anc = (d.get("anchor_coverage_rate") or {}).get("distributions", {}).get(m, {})
    sur = (d.get("surprise") or {}).get("distributions", {}).get(m, {})

    def as_dict(x):
        return x if isinstance(x, dict) else {}

    support = as_dict(dist)
    threshold = as_dict(thr)
    source = as_dict(src)
    anchor = as_dict(anc)
    surprise = as_dict(sur)

    mean = pick(support, "mean")
    sd = pick(support, "std", "sd_dev")
    ci = pick(support, "ci", "ci95")
    qrate = pick(threshold, "rate", "mean")
    qci = pick(threshold, "ci", "ci95")
    internal = pick(source, "internal")
    external = pick(source, "external")
    unsupported = pick(source, "unsupported", "none")
    anc_mean = pick(anchor, "mean")
    anc_sd = pick(anchor, "std", "sd_dev")
    sur_mean = pick(surprise, "mean")
    sur_sd = pick(surprise, "std", "sd_dev")

    def n3(x):
        return "待填" if x is None else f"{float(x):.3f}"

    def pct(x):
        return "待填" if x is None else f"{float(x) * 100:.1f}%"

    rows = {
        "断言支持率（mean ± SD）": (
            "待填" if mean is None else f"{float(mean):.3f} ± {float(sd or 0):.3f}"
        ),
        "　95% CI": fmt_ci(ci) if ci else "待填",
        "达标率": n3(qrate),
        "　95% CI ": fmt_ci(qci) if qci else "待填",
        "内部依据占比": pct(internal),
        "外部依据占比": pct(external),
        "锚点覆盖率": (
            "待填" if anc_mean is None else f"{float(anc_mean):.3f} ± {float(anc_sd or 0):.3f}"
        ),
        "贝叶斯惊奇度": (
            "待填" if sur_mean is None else f"{float(sur_mean):.3f} ± {float(sur_sd or 0):.3f}"
        ),
    }
    print(f"== {m} 列（表 6）==")
    for k, v in rows.items():
        print(f"  {k.strip()}: {v}")
    if unsupported is not None:
        print(f"  （无依据占比: {pct(unsupported)}）")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        print(f"\n写入 {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
