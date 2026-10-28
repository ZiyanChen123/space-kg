"""展示层名称归一化（`web/static/pretty.js`）的回归测试。

图谱里的实体名夹带 PDF→Markdown 转换遗留的 LaTeX（`$BDNF$`、`TNF-$\\alpha$`、
`$\\rm CO_2$`），网页不渲染 LaTeX 就会把 `$` 和反斜杠原样显示给用户。

这里是 Python 侧入口：真正的用例（用**真实数据里抽出来的** 32 个脏名字）放在
`tests/pretty_test.js`，由 node 执行。之所以不重写成 Python，是因为被测代码是
浏览器里跑的那一份 —— 在 Python 里复刻一遍就失去意义了。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402


def main() -> int:
    c = Checker("展示层名称归一化 pretty.js")

    node = shutil.which("node")
    js = ROOT / "tests" / "pretty_test.js"
    if node is None:
        # 服务器上没有 node（跑 pipeline 的机器不需要前端工具链）。
        # 只跳过 node 那两条，静态检查照跑；否则集群上永远是红的，
        # 真正该看的红就被淹了。本地开发机跑的是完整套。
        print("SKIP 无 node，跳过调用 node 的 2 条用例（静态接线检查继续）")
    else:
        c.check("用例文件存在", js.exists(), str(js))

    if node and js.exists():
        r = subprocess.run(
            [node, str(js)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            cwd=str(ROOT),
        )
        c.check(
            "32 个真实脏名字全部归一化正确",
            r.returncode == 0,
            (r.stdout or "")[-600:] + (r.stderr or "")[-300:],
        )

        # 接口不能被改坏：正常名字必须原样返回
        probe = subprocess.run(
            [
                node,
                "-e",
                "const p=require('./web/static/pretty.js');"
                "const bad=['p53','IL-6','Bone Loss','spaceflight-associated neuro-ocular syndrome']"
                ".filter(s=>p.pretty(s)!==s);"
                "console.log(JSON.stringify(bad))",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            cwd=str(ROOT),
        )
        c.check(
            "正常实体名不被改动",
            (probe.stdout or "").strip() == "[]",
            (probe.stdout or "").strip() + (probe.stderr or "")[-200:],
        )

    # 页面必须真的加载了 pretty.js，且在 app.js 之前
    html = (ROOT / "web" / "static" / "index.html").read_text(encoding="utf-8")
    i_pretty = html.find("/static/pretty.js")
    i_app = html.find("/static/app.js")
    c.check("index.html 引用了 pretty.js", i_pretty >= 0)
    c.check(
        "pretty.js 在 app.js 之前加载（否则 app.js 执行时 pretty 未定义）",
        0 <= i_pretty < i_app,
        (i_pretty, i_app),
    )

    # app.js 必须在显示处调用 pretty，且不能把 pretty 用去传参
    app = (ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
    c.check("实体列表用了 pretty", "esc(pretty(e.name))" in app)
    c.check("实体详情标题用了 pretty", "$('#ent-detail-name').textContent = pretty(e.name)" in app)
    c.check("出边/入边用了 pretty", "esc(pretty(r.head))" in app)
    c.check("超边成员用了 pretty", "h.entities.map(pretty).join" in app)
    c.check(
        "图谱节点标签用了 prettyShort（超边用它的 label，截更短）",
        "esc(prettyShort(" in app and "isHyper ? (n.label || '超边') : n.id" in app,
    )

    # 证据句 / 描述里同样夹着 LaTeX（`$\mathrm { F e } _ { 3 } \mathrm { O } _ { 4 }$`、
    # `$1 / 6 g$`）。只处理实体名而漏掉这两处，用户照样会看到 $ 和反斜杠。
    c.check(
        "证据句清洗链里接了 pretty（cleanEv 里带 pretty）",
        "const cleanEv = (s) => esc(pretty(String(s ?? '').replace(MARKER, '$1')));" in app,
    )
    c.check("实体描述走 cleanEv（描述里也有行内公式）", "${cleanEv(e.description || '—')}" in app)
    c.check("超边/证据句的成员名也过 pretty", "map(pretty).join(', ')" in app)

    # 显示与传参必须分开：喂给接口/分块的仍是**原始**名字，否则按名查不到数据
    c.check(
        "点开实体用 jsArg 安全嵌入（不能只用 esc）", 'onclick="loadEntity(${jsArg(e.name)})"' in app
    )
    c.check("候选实体同理", 'onclick="loadEntity(${jsArg(s)})"' in app)
    c.check("产物列表的文件路径同理", "refreshFiles(${jsArg(f.rel)})" in app)
    # 旧写法必须绝迹：esc() 不转义反斜杠，实体会被 JS 吃掉 `\m` 里的反斜杠，
    # 传过去的名字就变了样 —— 症状是"点自己检索出来的实体，右侧说没找到"。
    c.check(
        "不再有把名字直接拼进内联 JS 字符串的旧写法",
        "${esc(e.name).replace(/'/g" not in app,
        "仍有残留",
    )
    c.check("查原始分块传的是原始名", "{ kind: 'entity', name: e.name }" in app)
    c.check("图谱节点 data-id 是原始名（边要按 id 匹配）", 'data-id="${esc(n.id)}"' in app)

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
