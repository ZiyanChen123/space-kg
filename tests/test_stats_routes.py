"""「统计与质检」三个接口的接线测试。

这三个页面（指标分布 / 冲突与重复 / 抽样验证）的后端能力本来就在 scripts/ 里，
缺口全在 web 层。这里锁死接线本身：路由在、请求模型能收默认值、处理函数是协程、
返回的相对路径能被 /api/files/download 直接使用 —— 防止以后重构时又把这层弄丢。
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from web import server  # noqa: E402
from web.schemas import (  # noqa: E402
    BaselineCompareRequest,
    ConflictDedupRequest,
    LlmVerifyRequest,
    QualityStatsRequest,
)
from tests.checker import Checker  # noqa: E402

NEW_ROUTES = {
    "/api/stats/quality": "api_stats_quality",
    "/api/stats/conflict": "api_stats_conflict",
    "/api/stats/verify": "api_stats_verify",
    "/api/baseline/compare": "api_baseline_compare",
}


def main() -> int:
    c = Checker("统计与质检接口接线")

    by_path = {}
    for r in server.app.routes:
        p = getattr(r, "path", None)
        if p:
            by_path.setdefault(p, []).append(r)

    for path, handler in NEW_ROUTES.items():
        routes = by_path.get(path) or []
        c.check(f"{path} 已注册", bool(routes), list(by_path.keys())[:5])
        if routes:
            endpoint = getattr(routes[0], "endpoint", None)
            c.check(
                f"{path} 指向 {handler}",
                getattr(endpoint, "__name__", "") == handler,
                getattr(endpoint, "__name__", None),
            )
            c.check(f"{path} 是 async 处理函数", inspect.iscoroutinefunction(endpoint))

    # 请求模型必须全都有默认值，前端不传也能跑
    q = QualityStatsRequest()
    c.check(
        "QualityStatsRequest 默认分箱 10 且出图", q.bins == 10 and q.figures is True, q.model_dump()
    )
    c.check("QualityStatsRequest kg 默认空串（走默认图谱）", q.kg == "")

    cd = ConflictDedupRequest()
    c.check(
        "ConflictDedupRequest 默认阈值 0.5 且开 LLM",
        cd.hyperedge_threshold == 0.5 and cd.use_llm is True,
        cd.model_dump(),
    )

    lv = LlmVerifyRequest()
    c.check(
        "LlmVerifyRequest 默认三类全选",
        sorted(lv.types) == ["binary", "entity", "hyperedge"],
        lv.types,
    )
    c.check(
        "LlmVerifyRequest 默认每类 10 条、种子 42",
        lv.sample == 10 and lv.seed == 42,
        (lv.sample, lv.seed),
    )

    bcr = BaselineCompareRequest()
    c.check(
        "BaselineCompareRequest 三个产物默认可全空（由后端兜底报错）",
        bcr.single_agent == "" and bcr.karma == "" and bcr.ours == "",
        bcr.model_dump(),
    )
    c.check(
        "BaselineCompareRequest 默认不跑抽样验证（否则秒出的表也要等 LLM）",
        bcr.verify is False and bcr.sample == 100,
        (bcr.verify, bcr.sample),
    )

    # 相对路径助手：新接口返回相对路径，老接口返回绝对路径，两者都要能用
    rel = server._rel_to_output(server.OUTPUT_DIR / "stats" / "abc" / "x.json")
    c.check("_rel_to_output 产出可直接下载的相对路径", rel == "stats/abc/x.json", rel)
    c.check("_rel_to_output 对外部路径不炸", isinstance(server._rel_to_output("/tmp/x"), str))

    figs = server._figure_links(
        {"confidence": {"png": server.OUTPUT_DIR / "stats" / "a" / "p.png"}}
    )
    c.check(
        "_figure_links 转成相对路径", figs.get("confidence", {}).get("png") == "stats/a/p.png", figs
    )
    c.check(
        "_figure_links 丢掉空条目",
        server._figure_links({"x": {}}) == {},
        server._figure_links({"x": {}}),
    )

    # 前端三处接线也必须在（nav / section / VIEW_TITLES）
    html = (ROOT / "web" / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
    for view in ("stats-quality", "stats-conflict", "stats-verify"):
        c.check(f"index.html 有 {view} 的导航", f'data-view="{view}"' in html)
        c.check(f"index.html 有 view-{view} 区块", f'id="view-{view}"' in html)
        c.check(f"app.js 的 VIEW_TITLES 有 {view}", f"'{view}':" in js, None)
    c.check("app.js 有三维度小提琴图的渲染函数", "renderQualityStats" in js)
    c.check("app.js 有冲突/重复的渲染函数", "renderConflictStats" in js)
    c.check("app.js 有抽样验证的渲染函数", "renderVerifyStats" in js)

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
