"""前端接线完整性：app.js 里引用的每个 DOM id / class 都必须在 index.html 里存在。

这是个零构建的原生 JS 单页应用，`app.js` 在**顶层**就 `$('#x').addEventListener(...)`。
一旦某个 id 拼错或 HTML 忘了加，`$()` 返回 null → 抛 TypeError → **该行之后的整个脚本
都不再执行**，表现为"页面点什么都没反应"而不是一条清晰的报错。所以这条不变量值得
用测试锁死，而不是靠人工肉眼比对两个文件。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402

HTML = (ROOT / "web" / "static" / "index.html").read_text(encoding="utf-8")
JS = (ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")

#: 这些 id 是运行时由 JS 自己写进 DOM 的，HTML 里本来就没有，白名单放行
RUNTIME_IDS: set = set()


#: 动态拼接的 id（模板字符串）不参与静态检查
def _static_ids(js: str) -> set:
    ids = set()
    for m in re.finditer(r"\$\('#([A-Za-z0-9_-]+)'\)", js):
        ids.add(m.group(1))
    for m in re.finditer(r"\$\$\('#([A-Za-z0-9_-]+)'\)", js):
        ids.add(m.group(1))
    return ids


def _html_ids(html: str) -> set:
    return set(re.findall(r'id="([^"]+)"', html))


def main() -> int:
    c = Checker("前端 DOM 接线完整性")

    html_ids = _html_ids(HTML)
    js_ids = _static_ids(JS)

    missing = sorted(i for i in js_ids if i not in html_ids and i not in RUNTIME_IDS)
    c.check(
        f"app.js 引用的 {len(js_ids)} 个静态 id 在 index.html 中都存在",
        not missing,
        f"缺失: {missing}" if missing else "",
    )

    # 三个新页面的控件逐个点名，避免"整体通过但恰好漏了新的"
    new_controls = [
        "sq-bins",
        "sq-figures",
        "sq-run",
        "sq-result-panel",
        "sq-progress",
        "sq-figures",
        "sq-table",
        "sc-thresh",
        "sc-llm",
        "sc-run",
        "sc-result-panel",
        "sc-progress",
        "sc-body",
        "sv-sample",
        "sv-seed",
        "sv-conc",
        "sv-iters",
        "sv-entity",
        "sv-binary",
        "sv-hyper",
        "sv-web",
        "sv-run",
        "sv-result-panel",
        "sv-progress",
        "sv-body",
    ]
    missing2 = [i for i in new_controls if i not in html_ids]
    c.check("三个新页面的控件全部就位", not missing2, f"缺失: {missing2}")

    # 顶层 addEventListener 的目标必须都能取到，否则 app.js 会半路崩
    top_level = re.findall(r"^\$\('#([A-Za-z0-9_-]+)'\)\.addEventListener", JS, re.M)
    missing3 = sorted({i for i in top_level if i not in html_ids})
    c.check(
        f"顶层 addEventListener 的 {len(set(top_level))} 个目标都存在",
        not missing3,
        f"缺失: {missing3}",
    )

    # HTML 里不能有重复 id（重复会让 $('#x') 取到意料之外的那个）
    all_ids = re.findall(r'id="([^"]+)"', HTML)
    dupes = sorted({i for i in all_ids if all_ids.count(i) > 1})
    c.check("index.html 无重复 id", not dupes, f"重复: {dupes}")

    # CSS 类：页面用到的类必须真的有样式，避免"能跑但没外观"。
    # 很多结构是 app.js 里拼字符串生成的，所以两个文件都要扫。
    css = (ROOT / "web" / "static" / "style.css").read_text(encoding="utf-8")
    css_classes = set(re.findall(r"\.([a-zA-Z][A-Za-z0-9_-]*)", css))
    used_classes = set()
    for src in (HTML, JS):
        for group in re.findall(r'class="([^"]+)"', src):
            used_classes.update(group.split())
        # app.js 里也有 class='...' 的单引号写法
        for group in re.findall(r"class='([^']+)'", src):
            used_classes.update(group.split())
    must_have = {
        "card",
        "cards",
        "cards-sm",
        "table-wrap",
        "fig-grid",
        "fig-card",
        "fig-img",
        "fig-actions",
        "subhead",
        "row",
        "grid-3",
        "grid-4",
        "field",
        "form",
        "check",
        "view",
        "panel",
        "btn",
        "muted",
        "k",
        "v",
    }
    missing_css = sorted(must_have - css_classes)
    c.check("新页面用到的结构类都有样式定义", not missing_css, f"缺样式: {missing_css}")
    c.check(
        "新页面确实用到了这些类",
        must_have <= used_classes,
        f"未用到: {sorted(must_have - used_classes)}",
    )

    # 表格列对齐：`th, td` 默认 text-align:left，只有 .num 才右对齐。
    # 若数值列的表头漏了 class="num"、而单元格有，表头和数据就会各靠一边 ——
    # 用户看到的"表头和里面的数据没对齐"就是这个。用测试锁死。
    numeric = re.compile(r"[率度分数值量]|均值|标准差|分位|置信|计数|数量|实体数|关系数")
    bad = []
    for bi, block in enumerate(re.findall(r"<thead>.*?</thead>", JS, re.S), 1):
        for attrs, label in re.findall(r"<th([^>]*)>(.*?)</th>", block, re.S):
            if "num" not in attrs and numeric.search(label):
                bad.append(f"表{bi}:{label.strip()}")
    c.check(
        '所有数值列的表头都带 class="num"（表头与数据右对齐一致）',
        not bad,
        f"漏标: {bad}" if bad else "",
    )

    # ------------------------------------------------------------------
    # 子图渲染：方向、超边、缩放限位、回弹动画
    #
    # 这些都是"看不见就发现不了"的东西 —— 箭头没画出来、超边退化成普通圆点、
    # 松手没有回弹、缩放能拉到毫无意义，页面照样能跑，只有肉眼盯图才知道。
    # 所以逐条锁死，改坏了测试会红。
    # ------------------------------------------------------------------
    c.check(
        "定义了箭头 marker 并在有向边上用 marker-end",
        "function arrowDefs" in JS and 'marker-end="${ARROW_OFF}"' in JS,
    )
    c.check(
        "高亮时切换箭头颜色（marker 不继承引用元素的颜色，只能换一个）",
        "ARROW_ON" in JS and "setAttribute('marker-end'" in JS,
    )
    c.check(
        "边从节点**边界**出发（否则箭头会被节点圆盖住）",
        "function edgeEnds" in JS and "Math.min((a.r || 6) + gap, d * 0.45)" in JS,
    )

    c.check(
        "超边节点画成菱形 path，实体画成 circle",
        "L${r.toFixed(1)},0 L0,${r.toFixed(1)}" in JS and "<circle r=" in JS,
    )
    c.check("超边归入伪类别 __hyper__", "const HYPER_TYPE = '__hyper__'" in JS)
    c.check(
        "超边到成员是无向边（标了 data-directed，且 member 类不加箭头）",
        "data-directed=" in JS and "l.kind === 'member'" in JS,
    )
    c.check(
        "点击超边走 showHyperedge（不是拿 hyper::id 去查实体）",
        "n.kind === 'hyperedge') { showHyperedge(n)" in JS,
    )

    # 缩放限位：既要夹住，也不能宽到没意义
    km = re.search(r"const K_MIN = ([\d.]+), K_MAX = ([\d.]+);", JS)
    c.check("声明了 K_MIN / K_MAX", bool(km), km and km.group(0))
    if km:
        kmin, kmax = float(km.group(1)), float(km.group(2))
        c.check(f"缩放下限不过小（{kmin}；原为 0.15，缩到那个程度标签全糊）", kmin >= 0.3, kmin)
        c.check(f"缩放上限不过大（{kmax}；原为 8.0，放那么大只剩一个圆点）", kmax <= 4.0, kmax)
    c.check("zoomAt 真的把范围夹住了", "Math.max(K_MIN, Math.min(K_MAX" in JS)
    c.check(
        "触到限位时给用户提示（否则会以为滚轮坏了）",
        "function hudFlash" in JS and "hudFlash(" in JS,
    )

    # 交互里**不做物理**。这是踩坑后的结论，别再"优化"回去：
    #   ① 按下即起模拟 → 纯点击也让整张图抽搐；
    #   ② 分离是硬约束、斥力是软力，两者对"该隔多远"的判断不一致，实时跑起来
    #      互相顶着不收敛，看起来就是一直抖。
    # 现在：拖动只改被拖节点的坐标，松手什么都不发生，图的形状由布局一次算好定住。
    c.check(
        "交互里没有物理循环（没有 rAF 模拟 / startSim / simRaf）",
        "startSim" not in JS.replace("按下即 startSim", "")
        and "simRaf" not in JS
        and "cancelAnimationFrame" not in JS,
    )
    c.check(
        "没有把交互参数（欠阻尼/收敛阈值）留在 PHYS 里 —— 免得又被接回去",
        "liveDamping" not in JS and "calmFrames" not in JS and "maxFrames" not in JS,
    )
    c.check(
        "物理只服务初始布局",
        "function makePhysics" in JS and "phys.step(" in JS and JS.count("phys.step(") == 2,
    )
    c.check(
        "碰撞分离只在布局里调用（放进交互会和斥力顶牛）",
        "function separate(" in JS
        and JS.count("separate(nodes,") - JS.count("function separate(nodes,") == 2
        and "solveOverlap" not in JS,
    )
    c.check(
        "拖节点时只改坐标、不重建 DOM（重建会把鼠标下的元素换掉）",
        "function updatePositions" in JS and "updatePositions();" in JS,
    )
    c.check("拖动只改被拖节点的 x/y，不动别的节点", "n.x = w.x; n.y = w.y;" in JS)

    # 布局**不能**按画布缩放节点坐标：
    # 缩放会改变节点间距 → 弹簧被拉长/压短 → 力平衡当场破坏。
    # 铺满画布是 fitGraph 的职责。
    c.check(
        "初始布局只居中、不缩放",
        "const dx0 = cx - (minX + maxX) / 2" in JS and "nd.x = nd.x * scale + offX" not in JS,
    )
    c.check("分离之后要重新回到力平衡（否则布局收尾是失衡状态）", JS.count("phys.step(0.25)") == 1)
    # 拖拽时钉住 hovered 高亮邻居，松手必须清掉，否则除该邻域外整张图永远暗淡
    c.check(
        "松手后清除拖拽期间的 hover 高亮",
        "graph.dragNode = null;" in JS and JS.count("graph.hovered = null;") >= 3,
    )

    # CSS 侧
    c.check("CSS 有呼吸动画关键帧", "@keyframes node-breathe" in css)
    c.check("尊重 prefers-reduced-motion", "prefers-reduced-motion" in css)
    c.check(
        "CSS 有超边菱形与无向虚线的样式", ".graph-node.hyper" in css and ".graph-link.member" in css
    )

    # ------------------------------------------------------------------
    # 刷新后任务不能丢
    #
    # 真实问题：提交完任务一刷新，进度条、结果、连表单里填的参数全没了，只能重跑。
    # 后端一直留着 job 和它的 result（/api/jobs/{job_id} 返回完整结果），
    # 丢的只是前端内存里的 job id。所以必须把 job id 记下来并在加载时接回去。
    # ------------------------------------------------------------------
    c.check(
        "提交入口统一走 runJob（提交与恢复共用一张表，避免两处各写一遍）",
        "function runJob(" in JS and JS.count("runJob('") == 8,
    )
    c.check(
        "8 个视图都在 JOBS 表里登记了 panel/progress/render",
        all(
            f"'{v}'" in JS
            for v in (
                "reason",
                "batch-reason",
                "web",
                "comparison",
                "stats-quality",
                "stats-conflict",
                "stats-verify",
                "baseline-compare",
            )
        ),
    )
    c.check(
        "提交后把 job id 记进 localStorage",
        "localStorage.setItem(JOB_STORE" in JS and "jobStore.remember(view, job.job_id)" in JS,
    )
    c.check(
        "启动时把上次的任务接回来",
        "async function resumeJobs(" in JS and "await resumeJobs();" in JS,
    )
    c.check("接回时复用同一条 watchJob 轮询（不另写一套）", "watchJob(rec.job_id" in JS)
    c.check(
        "job 记录已失效（404）时悄悄忘掉，不弹错",
        "jobStore.forget(view);" in JS and "catch {" in JS,
    )
    c.check(
        "运行中的任务要接着轮询、已完成的直接渲染",
        "const isRunning = job.status === 'running' || job.status === 'queued';" in JS,
    )

    # ------------------------------------------------------------------
    # 中止：界面上必须有入口，且打的是后端的 cancel 接口
    #
    # 之前只有后端 /api/jobs/{id}/cancel，前端一个按钮都没有 —— 一次推理跑十几分钟，
    # 发现参数填错只能等它跑完。
    # ------------------------------------------------------------------
    c.check(
        "进度条里有中止按钮，且走统一的 cancelJob",
        'id="pgb-${jobId}"' in JS and "cancelJob(${jsArg(jobId)}, this)" in JS,
    )
    c.check(
        "任务列表里对运行中的任务也给中止按钮",
        "isLive(j) ? `" in JS and "btn-mini btn-danger" in JS,
    )
    c.check(
        "中止打的是 /api/jobs/{id}/cancel（不是新造一个接口）",
        "/cancel`" in JS and "post(`/api/jobs/${encodeURIComponent(jobId)}/cancel`)" in JS,
    )
    c.check(
        "中止要二次确认（第一次点击只改按钮文字，避免误杀长时间任务）",
        "确认中止？" in JS and "_cancelArmed" in JS,
    )
    c.check(
        "主动中止不当成失败弹红字（区分 onCancelled 与 onError）",
        "onCancelled" in JS and "job.status === 'cancelled'" in JS,
    )
    c.check("任务结束后撤掉中止按钮", "const dropCancel" in JS and JS.count("dropCancel();") >= 4)

    # 表单记忆：用户填的参数刷新后不该重置
    c.check(
        "表单值按 id 存进 localStorage",
        "const FORM_STORE" in JS and "localStorage.setItem(FORM_STORE" in JS,
    )
    c.check(
        "监听 input/change 自动保存",
        JS.count("document.addEventListener('input'") >= 1
        and JS.count("document.addEventListener('change'") >= 1,
    )
    c.check("启动时恢复表单", "restoreForm()" in JS and "function restoreForm(" in JS)
    c.check(
        "跳过 file/password/button，别存敏感或无效控件", "t === 'file' || t === 'password'" in JS
    )
    c.check(
        "恢复 SELECT 时先确认 option 存在（否则赋值会静默失败）",
        "some((op) => op.value === o[el.id])" in JS,
    )
    # 顺序：KG 下拉的 option 要等健康检查填好才能恢复，否则会先按默认图谱加载一次
    c.check(
        "init 的顺序：健康检查 → 恢复表单 → 接回任务",
        JS.index("await refreshHealth(false, saved['kg-select']")
        < JS.index("restoreForm();")
        < JS.index("await resumeJobs();"),
    )
    c.check(
        "健康检查支持传入上次选的 KG（避免启动时白加载一遍）",
        "async function refreshHealth(refresh = false, preferredKg = '')" in JS
        and "sel.value || preferredKg" in JS,
    )

    # 任务列表里必须能"回到"一个已完成任务的结果。
    # /api/reason、/api/comparison 这些**只在内存里返回结果、不落盘**，唯一入口就是
    # /api/jobs/{job_id}；没有这个按钮，提交它的标签页一关就再也找不回来了。
    c.check(
        "后端 job kind → 前端视图名的映射齐全（两边命名本来就不一样）",
        "const JOB_VIEW_BY_KIND" in JS
        and all(
            k in JS
            for k in (
                "reason_batch:",
                "web_baseline:",
                "stats_quality:",
                "stats_conflict:",
                "stats_verify:",
                "baseline_compare:",
            )
        ),
    )
    c.check(
        "任务列表渲染出「查看结果」按钮（仅已成功的任务）",
        "查看结果" in JS and "j.status === 'succeeded' && view" in JS,
    )
    c.check(
        "openJobResult 会切到对应视图并渲染，同时记住 job id",
        "window.openJobResult" in JS
        and "showView(view);" in JS
        and "jobStore.remember(view, jobId);" in JS,
    )
    c.check("未成功完成的任务给出明确提示，而不是渲染空结果", "任务尚未成功完成" in JS)

    # ------------------------------------------------------------------
    # 机制链条的渲染
    #
    # 解释 = 一组断言（二元 + 超边）+ 结论 + 证据缺口 + 实验设计。
    # 断言只有一份列表：以前把同一条信息写成"锚点"和"机制链条"两份，同一条断言会被
    # 判两次、结论还可能相反。断言是否有据由轨迹审计给出，不由生成器自己申报。
    # ------------------------------------------------------------------
    c.check("渲染结论（直接回答问题的句子）", "hyp.conclusion" in JS and 'conclusion">' in JS)
    c.check(
        "渲染断言列表（二元 + 超边，一份列表）",
        "hyp.binary_relations" in JS and "hyp.hyperedges" in JS and "断言 (" in JS,
    )
    c.check("渲染证据缺口", "hyp.evidence_gaps" in JS and "evidence gap" in JS)
    c.check(
        "渲染实验设计六项",
        all(
            k in JS
            for k in (
                "ed.model_system",
                "ed.intervention",
                "ed.readout",
                "ed.control",
                "ed.expected_outcome",
                "ed.falsifiable_if",
            )
        ),
    )
    c.check(
        "不再有机制链条/层级/证据状态这套自造结构",
        "mechanism_steps" not in JS
        and "mechanismChainHtml" not in JS
        and "LAYER_CN" not in JS
        and "EVIDENCE_TAG" not in JS,
    )
    c.check(
        "新样式齐全（结论/断言行/缺口）",
        all(
            k in css
            for k in (".conclusion", ".mech-line", ".mech-index", ".mech-body", ".evidence.gap")
        ),
    )

    # ------------------------------------------------------------------
    # 机制证据检索：固定开启，界面只给「允许外部工具」这一个开关
    #
    # 后端把检索摘要放在 result.mechanism_retrieval 里；前端若不渲染，
    # 用户只能看到一个可信度无从判断的链条。检索本身不再有开关（固定开），
    # 保留的开关只控制是否让外部知识参与，用于对照外部知识的贡献。
    # ------------------------------------------------------------------
    c.check(
        "检索本身没有开关，只保留「允许外部工具」",
        not any(i in html_ids for i in ("r-mech", "r-mech-calls", "r-mech-web", "c-mech"))
        and all(i in html_ids for i in ("r-mech-ext", "br-mech-ext", "c-mech-ext"))
        and JS.count("mechanism_retrieval_external:") == 3,
    )
    c.check(
        "渲染检索块：工具调用次数 + 用到哪些工具 + 证据字符数",
        "生成前机制证据检索" in JS
        and all(k in JS for k in ("mr.n_tool_calls", "mr.tools_used", "mr.evidence_chars")),
    )

    # 批量推理页必须和单问题页用同一套参数。少一个选项就会让两页跑出不同口径的结果，
    # 而且从界面上看不出来 —— 这类"选项不全"只能靠测试挡。
    from web.schemas import ReasoningBatchRequest, ReasoningRequest

    c.check(
        "批量推理页与单问题页的选项一致",
        all(i in html_ids for i in ("br-mech-ext", "br-surprise", "br-surprise-n", "br-compare"))
        and "mechanism_retrieval_external: $('#br-mech-ext').checked" in JS
        and "surprise: $('#br-surprise').checked" in JS
        and "surprise_samples: Number($('#br-surprise-n').value)" in JS,
    )
    c.check(
        "批量推理接口接受与单问题相同的参数",
        all(
            f in ReasoningBatchRequest.model_fields
            for f in ("surprise", "surprise_samples", "mechanism_retrieval_external")
        )
        and all(
            f in ReasoningRequest.model_fields
            for f in ("surprise", "surprise_samples", "mechanism_retrieval_external")
        ),
    )

    # 单条断言核验：二元与超边二选一。两组输入框同时摆在页面上时，
    # 用户不知道该填哪一组，也看不出"填了超边实体就会按超边核验"这条隐含规则。
    c.check(
        "断言核验页按类型二选一切换输入框",
        all(
            i in html_ids
            for i in ("v-kind-binary", "v-kind-hyper", "v-binary-fields", "v-hyper-fields")
        )
        and "function syncAssertionKind(" in JS
        and 'input[name="v-kind"]' in JS
        and "$('#v-hyper-fields').style.display" in JS
        and "超边至少需要 3 个成员实体" in JS,
    )
    c.check(
        "检索原文默认折叠（证据上万字符，展开会把结果页撑爆）",
        'details class="mech-raw"' in JS and ".mech-raw" in css and "max-height: 320px" in css,
    )

    # ------------------------------------------------------------------
    # 防呆：从属参数不该在主开关关闭时还能填
    #
    # 用户踩过的情况：勾了「贝叶斯惊奇度」却没勾任何核验 —— 证据来自核验结果，
    # 两侧都没开时这一轮只会返回一句"没有可用结果"，白等。所以主开关关闭时从属
    # 控件必须灰掉，惊奇度还要在核验被取消时自动取消。
    # ------------------------------------------------------------------
    c.check(
        "定义了从属参数联动表并在启动时同步一次",
        "const DEPENDENT_FIELDS" in JS
        and "function syncFormState(" in JS
        and JS.index("restoreForm();") < JS.index("syncFormState();"),
    )
    c.check(
        "从属参数覆盖惊奇度采样与 LLM 条数",
        all(f"'{i}'" in JS for i in ("r-surprise-n", "b-maxval", "b-llmcount", "c-surprise-n")),
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
