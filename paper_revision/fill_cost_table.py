# -*- coding: utf-8 -*-
"""fill_cost_table.py — 把采集到的成本数字写进修改稿的表 10。

输入是 ``scripts/evaluation/collect_cost_stats.py`` 输出的 JSON
（``{系统名: {calls, prompt_tokens, ...}}``）。脚本只改 ``paper_revision/manuscript.py``
里表 10 那几行的 "待填"，改完打印 diff 摘要，便于人工复核。

用法::

    python paper_revision/fill_cost_table.py --stats output/cost_stats.json \
        --system "本系统（完整配置）=本系统（Q8）" \
        --system "单智能体基线=单智能体基线"
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MANUSCRIPT = Path(__file__).with_name("manuscript.py")


def row_values(s: dict) -> list:
    """按表 10 的列顺序取值。"""
    return [
        f"{int(round(s['calls'])):,}",
        f"{int(round(s['prompt_tokens'])):,}",
        f"{int(round(s['completion_tokens'])):,}",
        f"{int(round(s['tokens_per_doc'])):,}",
        f"{s['latency_p95_s']:.1f}",
        (f"{s['minutes_per_doc']:.1f}" if s.get("minutes_per_doc") else "—"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--system", action="append", required=True,
                    help="论文里的行名=统计 JSON 里的键")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    text = MANUSCRIPT.read_text(encoding="utf-8")

    changed = 0
    for pair in args.system:
        row_name, key = pair.split("=", 1)
        if key not in stats:
            print(f"[WARN] 统计里没有 {key!r}，跳过")
            continue
        vals = row_values(stats[key])
        pattern = re.compile(
            r'\["' + re.escape(row_name) + r'",\s*'
            r'((?:"待填"\s*,\s*){5}"待填")\s*\]'
        )
        m = pattern.search(text)
        if not m:
            print(f"[WARN] 没找到表 10 里 {row_name!r} 那行的待填单元格，跳过")
            continue
        body = ", ".join(f'"{v}"' for v in vals)
        new = '["' + row_name + '", ' + body + ']'
        text = text[: m.start()] + new + text[m.end():]
        changed += 1
        print(f"  {row_name}: {body}")

    if not args.dry_run and changed:
        MANUSCRIPT.write_text(text, encoding="utf-8")
        print(f"已写入 {MANUSCRIPT}（{changed} 行）")
    else:
        print("(dry-run) 未写文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
