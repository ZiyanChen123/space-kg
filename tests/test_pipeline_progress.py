"""批处理进度输出：时长格式、配置标签、日志不糊。

真实问题：

    Processing papers:  99%|██▊| 99/100 [63:21:43<35:25, 2125.62s/paper]05:42:13 INF [Pipeline] [100/100] …

两种毛病叠在一行：
1. **标签写死** ``"Processing papers"`` —— 12 个消融组跑起来一模一样，换了配置看不出来；
2. 消融是 nohup 后台跑的，stderr 指向日志文件，**tqdm 的 ``\\r`` 回退在文件里不会擦除**，
   进度条和紧随其后的日志行粘成一坨，日志没法读。

修法：标签带上组名与各开关；tqdm 用 ``disable=None``（非 TTY 自动关）；每跑完一篇
写一行带标签的进度日志（这行同时是 check.sh 出报表的依据）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402


def main() -> int:
    c = Checker("批处理进度输出")

    import pipeline  # 依赖 langchain：缺依赖时 run_all 会记为 SKIP

    # ---- 时长格式 ----
    cases = [
        (0, "0s"),
        (45, "45s"),
        (61, "1m01s"),
        (125, "2m05s"),
        (3725, "1h02m"),
        (90061, "1d01h01m"),
        (316800, "3d16h00m"),
    ]
    bad = [(v, pipeline._hms(v), want) for v, want in cases if pipeline._hms(v) != want]
    c.check("时长格式 0s/45s/1m01s/1h02m/3d16h00m", not bad, bad)
    c.check("负数和 0 不炸", pipeline._hms(-5) == "0s", pipeline._hms(-5))

    # ---- 配置标签 ----
    cases = [
        # (cache_suffix, mode, iters, nosum, noann, noconf, nodedup) -> 期望
        (
            ("abl_P1_direct_nosum_noann_noconf_nodedup", "direct", None, True, True, True, True),
            "P1 nosum noann noconf nodedup",
        ),
        (
            ("abl_P3_direct_nosum_noconf_nodedup", "direct", None, True, False, True, True),
            "P3 nosum ann noconf nodedup",
        ),
        (("abl_Q8_agent", "agent", 20, False, False, False, False), "Q8 iter20 sum ann conf dedup"),
        ((None, "direct", None, False, False, True, True), "direct sum ann noconf nodedup"),
    ]
    bad = [
        (a, pipeline._progress_label(*a), want)
        for a, want in cases
        if pipeline._progress_label(*a) != want
    ]
    c.check("配置标签能区分组名与各开关", not bad, bad)
    c.check(
        "不同配置的标签互不相同（否则等于没区分）",
        len({pipeline._progress_label(*a) for a, _ in cases}) == len(cases),
    )
    c.check(
        "标签里不再写死 Processing papers",
        all("Processing papers" not in pipeline._progress_label(*a) for a, _ in cases),
    )

    # ---- 日志卫生 ----
    src = (ROOT / "pipeline.py").read_text(encoding="utf-8")
    c.check("tqdm 用 disable=None（非 TTY 自动关，避免 \\r 把日志糊成一坨）", "disable=None" in src)
    c.check(
        "进度日志行带配置标签（后台跑时这是日志里唯一的进度来源）",
        'f"  progress [{label}] {done}/{len(files)}' in src,
    )
    c.check(
        "进度行含 elapsed / avg / eta 三项",
        all(k in src for k in ("elapsed={_hms(elapsed)}", "avg={avg:.0f}s/paper", "eta={_hms(")),
    )
    c.check("batch_summary 记录墙钟时间（check.sh 的耗时报表要读）", '"elapsed_seconds"' in src)
    c.check("batch_summary 记录跳过篇数（跳过的不计入 completed）", '"skipped": skipped' in src)

    # ---- check.sh ----
    # 同步脚本**故意**只把 .sh 推到集群的 ~/ 下（不在 space_kg 里留第二份），
    # 所以集群上要按 ~/check.sh 找。两处都没有就跳过，别报假红。
    sh_path = next(
        (p for p in (ROOT / "实验室集群脚本" / "check.sh", ROOT.parent / "check.sh") if p.exists()),
        None,
    )
    if sh_path is None:
        print("SKIP 找不到 check.sh（本地应在 实验室集群脚本/，集群应在 ~/）")
        return c.report()
    print(f"     （check.sh 取自 {sh_path}）")
    sh = sh_path.read_text(encoding="utf-8")
    c.check("check.sh 有论文耗时区块", "论文耗时" in sh and "processing_time_seconds" in sh)
    c.check("check.sh 从单篇 KG 逐篇取时间（正则，不整体 json.load）", "TIME_RE = re.compile" in sh)
    c.check(
        "check.sh 输出平均/中位/最长/墙钟/ETA",
        all(k in sh for k in ("平均/篇", "中位/篇", "最长", "墙钟", "eta")),
    )
    c.check(
        "check.sh 用最后一条 START/DONE 判断是否收工（重跑不会被误判成已完成）",
        "tail -1)" in sh and "*DONE*" in sh,
    )
    c.check(
        "check.sh 会剥掉旧日志里进度条的残留（只留 [N/100] 文件名）",
        r"sed 's/.*\[\([0-9]\+\)\/\([0-9]\+\)\]/[\1\/\2]/'" in sh,
    )
    c.check("check.sh 在 token 全为 0 时明说未采集，而不是印个 0 糊弄", "未采集" in sh)

    # 时间正则必须真的能匹配单篇 KG 的写法
    m = re.search(
        r'"processing_time_seconds"\s*:\s*([0-9.eE+-]+)',
        '  "processing_time_seconds": 1104.7424294948578,',
    )
    c.check("时间正则可匹配单篇 KG 的字段写法", bool(m), m and m.group(0))
    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
