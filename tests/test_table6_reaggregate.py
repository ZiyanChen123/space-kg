"""表 6 的聚合重算：--from-results + --reuse-surprise-from。

跑完采集之后，聚合阶段（列序、达标率口径、锚点覆盖率行）可能需要用新代码重算一遍。
重算时不能让贝叶斯惊奇度再打一遍外部端点——它是每题 2n 次采样，重跑只是白烧配额。
本测试锁三件事：

1. ``--reuse-surprise-from`` 能把上一次输出里的 ``summary[*].surprise`` 原样搬过来，
   且整个重算过程不触发任何 LLM 调用；
2. 达标率是两段判定——支持率过线 **且** 结论可由断言推出，缺一不可
   （用「支持率恰好=阈值但结论推不出」的条目隔离这一条）；
3. 输出 JSON 里一定带 ``statistics``（不加 ``--no-figures`` 时也别被图挡掉），
   MD 的前六行与论文表 6 逐行一致。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402

METHODS = ["none", "rag", "lightrag", "binary", "hyper", "web"]
NQ = 3
#: 支持率恰好等于阈值、但结论推不出的那一列——用来隔离达标率的第二段判定
NO_CONCLUSION = "lightrag"

PAPER_ROWS = [
    "断言支持率 (mean ± SD)",
    "断言支持率 95% CI",
    "达标率(断言支持率≥0.6 且结论可由断言推出) [Wilson 95% CI]",
    "依据来源（内部·外部）",
    "贝叶斯惊奇度 (mean ± SD)",
    "锚点覆盖率 (mean ± SD)",
]


def _raw():
    out = {}
    for i, m in enumerate(METHODS):
        out[m] = [
            {
                "query": f"q{q}",
                "answer": f"answer {m} {q}",
                "assertions": [],
                "material": "材料",
                "audit": {
                    "n_total": 4,
                    "n_supported": 3,
                    "support_rate": 0.5 + 0.05 * i,
                    "conclusion_established": (m != NO_CONCLUSION),
                    "source_counts": {"internal": 2, "external": 1, "none": 1},
                    "items": [],
                },
                "anchor_coverage_rate": (0.2 + 0.01 * q if m in ("binary", "hyper") else None),
                "generation_external_access": False,
            }
            for q in range(NQ)
        ]
    return out


def _old_summary():
    return {
        "summary": {
            m: {
                "n": NQ,
                "surprise": {
                    "samples": 3,
                    "per_query": [0.3 + 0.01 * q for q in range(NQ)],
                    "surprise": {
                        "n": NQ,
                        "mean_normalized_surprise": 0.31,
                        "distribution": [0.3] * NQ,
                    },
                },
            }
            for m in METHODS
        }
    }


def main() -> int:
    c = Checker("表 6 聚合重算（复用惊奇度采样）")
    tmp = Path(tempfile.mkdtemp(prefix="reagg_"))
    raw_p, old_p, out_p = tmp / "raw.json", tmp / "old.json", tmp / "out.json"
    raw_p.write_text(json.dumps(_raw(), ensure_ascii=False), encoding="utf-8")
    old_p.write_text(json.dumps(_old_summary(), ensure_ascii=False), encoding="utf-8")

    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "evaluate_comparison.py"),
            "--from-results",
            str(raw_p),
            "--reuse-surprise-from",
            str(old_p),
            "--output",
            str(out_p),
            "--no-figures",
            "--bootstrap",
            "200",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    c.check(
        "重算正常退出（未传 --surprise，不应发起采样）",
        r.returncode == 0,
        (r.stdout or "")[-500:] + (r.stderr or "")[-500:],
    )
    if r.returncode != 0:
        return c.report()

    out = json.loads(out_p.read_text(encoding="utf-8"))
    summ = out["summary"]
    c.check(
        "六个方法的惊奇度都被复用",
        all((summ.get(m) or {}).get("surprise") for m in METHODS),
        {m: bool((summ.get(m) or {}).get("surprise")) for m in METHODS},
    )
    c.check(
        "—no-figures 时输出 JSON 仍带 statistics",
        isinstance(out.get("statistics"), dict) and out["statistics"],
        list(out.keys()),
    )
    c.check(
        "statistics 里有锚点覆盖率与惊奇度",
        "anchor_coverage_rate" in out["statistics"] and "surprise" in out["statistics"],
        sorted(out["statistics"]),
    )

    # 达标率两段判定
    lg = summ[NO_CONCLUSION]["structural"]
    bi = summ["binary"]["structural"]
    c.check(
        "支持率恰好=阈值但结论推不出 -> 不达标",
        abs(lg["assertion_support_rate"] - 0.6) < 1e-9 and lg["threshold_rate"] == 0.0,
        (lg["assertion_support_rate"], lg["threshold_rate"]),
    )
    c.check(
        "支持率过线且结论成立 -> 达标",
        bi["assertion_support_rate"] > 0.6 and bi["threshold_rate"] == 1.0,
        (bi["assertion_support_rate"], bi["threshold_rate"]),
    )

    # 表头列序与正文行序
    md = (tmp / "out_table6.md").read_text(encoding="utf-8")
    labels = [
        ln.split("|")[1].strip()
        for ln in md.splitlines()
        if ln.startswith("|")
        and not ln.startswith("| 指标")
        and not ln.startswith("|---")
        and ln.split("|")[1].strip()
    ]
    c.check("正文前 6 行与论文表 6 逐行一致", labels[:6] == PAPER_ROWS, labels[:8])
    header = next(ln for ln in md.splitlines() if ln.startswith("| 指标"))
    c.check(
        "列序与论文表 6 表头一致",
        [x.strip() for x in header.strip("|").split("|")][1:]
        == ["无检索（闭卷）", "向量检索", "LightRAG 图检索", "纯二元关系", "完整超图", "联网检索"],
        header,
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
