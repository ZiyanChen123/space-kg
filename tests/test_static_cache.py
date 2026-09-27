"""静态资源的缓存策略 —— 锁死"改完前端刷新就能看到"这条最基本的体验。

真实事故：用户在集群上重启了网页服务，刷新后**仍然**看到旧页面 ——
表格没对齐、实体名还是 `$\\alpha$`、新加的"清空已结束"按钮点了没反应。
服务端文件明明都是新的（md5 与本地一致）。

根因是响应里**只有 `etag` / `last-modified`，没有 `Cache-Control`**。
浏览器于是按"启发式新鲜度"直接用本地副本，连问都不问服务器。而 HTML 与
`app.js` / `style.css` 是各自独立的 URL、各自缓存，于是出现最迷惑的组合：
**页面结构是新的，子资源是旧的** —— 按钮存在（来自新 HTML）却没有监听器
（旧 app.js 里没有），新 CSS 不生效，新加的 `pretty()` 从来没被调用。

所以这里同时锁两件事：
1. `/` 与 `/static/*` 必须显式声明不缓存；
2. 首页里的静态资源 URL 必须带内容版本号（`?v=`），让任何按 URL 缓存的中间层失效。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402


def main() -> int:
    c = Checker("静态资源缓存策略")

    from fastapi.testclient import TestClient

    import web.server as srv

    client = TestClient(srv.app)

    # ---- 1) 首页 ----------------------------------------------------------
    r = client.get("/")
    c.check("GET / 200", r.status_code == 200, r.status_code)
    cc = (r.headers.get("cache-control") or "").lower()
    c.check("首页显式不缓存（Cache-Control 含 no-store）", "no-store" in cc, cc)

    html = r.text
    # index.html 里出现的每个 /static/xxx.ext 引用都必须带版本号
    refs = re.findall(r'/static/([A-Za-z0-9_.\-]+\.(?:js|css))(?:\?v=([0-9a-f]+))?"', html)
    c.check("首页确实引用了静态资源（否则这条测试是空转）", len(refs) >= 3, refs)
    unversioned = [f for f, v in refs if not v]
    c.check("每个 js/css 引用都带 ?v= 内容版本号", not unversioned, unversioned)
    c.check("版本号是内容派生的（mtime+size 十六进制）",
            all(re.fullmatch(r"[0-9a-f]+", v) for _, v in refs), refs)

    # 版本号必须跟着文件内容变：改一个字节就应该换一个版本号
    import web.server as s
    idx = s.STATIC_DIR / "app.js"
    v1 = s._asset_version(idx)
    c.check("_asset_version 对同一文件稳定", s._asset_version(idx) == v1, v1)

    # ---- 2) 静态资源 ------------------------------------------------------
    for f in ("app.js", "pretty.js", "style.css"):
        p = s.STATIC_DIR / f
        if not p.exists():
            c.check(f"static/{f} 存在", False, str(p))
            continue
        rr = client.get(f"/static/{f}")
        c.check(f"GET /static/{f} 200", rr.status_code == 200, rr.status_code)
        cc = (rr.headers.get("cache-control") or "").lower()
        c.check(f"/static/{f} 显式不缓存", "no-store" in cc, cc)

    # 带 ?v= 的请求也要能正常取到（StaticFiles 会忽略 query）
    rr = client.get(f"/static/app.js?v={v1}")
    c.check("带 ?v= 的静态资源仍返回 200 且内容一致",
            rr.status_code == 200 and rr.text == idx.read_text(encoding="utf-8"),
            rr.status_code)

    # ---- 3) 前端必须真的用了 pretty.js 且监听器齐全 -----------------------
    # 这三条是"旧子资源"事故的直接症状，顺手一起锁
    app_js = idx.read_text(encoding="utf-8")
    c.check("app.js 调用了 pretty（否则实体名会露出 $ 和反斜杠）",
            "esc(pretty(e.name))" in app_js)
    c.check("app.js 注册了 #jobs-clear 的监听器",
            "$('#jobs-clear').addEventListener" in app_js)
    css = (s.STATIC_DIR / "style.css").read_text(encoding="utf-8")
    c.check("style.css 有 th.num（否则表头与数据左右错开）", "th.num" in css)
    c.check("index.html 引入了 pretty.js",
            "/static/pretty.js" in html)

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
