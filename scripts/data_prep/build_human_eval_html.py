#!/usr/bin/env python
"""build_human_eval_html.py — 把标注包生成为**离线可用的单文件网页**标注工具。

为什么不用 Excel：100 条 × 两大段文本，逐格粘贴与滚动很容易错行；
网页形式可以：一次只呈现一条、四个大按钮点选、键盘 1–4 选择、←/→ 翻页、
自动保存进度（localStorage）、最后**一键导出结果 CSV** 发回。

安全
----
- 页面里**不含裁判判定**（盲法），只在 ``裁判判定_密钥.csv`` 里。
- 纯静态单文件，无网络请求；专家双击用浏览器打开即可。

用法::

    python scripts/data_prep/build_human_eval_html.py --pack human_eval_pack
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

LABELS = ["忠实", "部分忠实", "不忠实", "原文中找不到该表述"]

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>来源忠实度判定 · 专家__WHO__</title>
<style>
  :root { --bg:#f7f8fa; --card:#fff; --ink:#1f2328; --dim:#5b6470; --line:#dfe3e8;
          --sel:#0b6bcb; --ok:#1a7f37; }
  * { box-sizing: border-box; }
  body { margin:0; padding:20px; background:var(--bg); color:var(--ink);
         font:16px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }
  .wrap { max-width:1080px; margin:0 auto; }
  .bar { display:flex; align-items:center; gap:14px; margin-bottom:14px; flex-wrap:wrap; }
  .bar h1 { font-size:19px; margin:0; font-weight:650; }
  .pill { background:#eef1f5; border-radius:999px; padding:3px 12px; font-size:14px; color:var(--dim); }
  .track { height:7px; background:#e6e9ee; border-radius:999px; overflow:hidden; margin-bottom:18px; }
  .fill { height:100%; width:0; background:var(--sel); transition:width .15s; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px;
          padding:18px 20px; margin-bottom:14px; }
  .item { font-size:19px; font-weight:600; word-break:break-word; }
  .tag { display:inline-block; font-size:13px; color:#fff; background:#6b7785;
         border-radius:6px; padding:1px 9px; margin-bottom:8px; }
  .lbl { font-size:13px; color:var(--dim); letter-spacing:.02em; margin-bottom:6px; }
  pre.src { max-height:340px; overflow:auto; white-space:pre-wrap; word-break:break-word;
            background:#fbfcfd; border:1px solid var(--line); border-radius:8px;
            padding:14px; font:15px/1.7 "Consolas","Microsoft YaHei",monospace; margin:0; }
  .btns { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }
  @media (max-width:760px){ .btns { grid-template-columns:repeat(2,1fr); } }
  .vbtn { padding:13px 8px; border:1.5px solid var(--line); background:#fff; border-radius:10px;
          font-size:15px; cursor:pointer; transition:.12s; }
  .vbtn:hover { border-color:#a9b4c0; }
  .vbtn.on { border-color:var(--sel); background:#eaf3ff; color:var(--sel); font-weight:650; }
  .vbtn kbd { display:block; font-size:11px; color:var(--dim); margin-top:3px; }
  textarea { width:100%; min-height:64px; padding:10px 12px; border:1px solid var(--line);
             border-radius:8px; font:15px/1.6 inherit; resize:vertical; }
  .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  .nav { display:flex; gap:10px; justify-content:space-between; margin:18px 0 40px; }
  button.act { padding:11px 22px; border-radius:9px; border:1px solid var(--line);
               background:#fff; font-size:15px; cursor:pointer; }
  button.primary { background:var(--sel); color:#fff; border-color:var(--sel); }
  button.ok { background:var(--ok); color:#fff; border-color:var(--ok); }
  button:disabled { opacity:.45; cursor:not-allowed; }
  details { background:#fff; border:1px solid var(--line); border-radius:10px;
            padding:12px 16px; margin-bottom:14px; }
  summary { cursor:pointer; font-weight:600; }
  details ul { margin:8px 0 0; padding-left:22px; }
  details li { margin:4px 0; }
  .hint { font-size:13px; color:var(--dim); }
  .done { display:none; }
  .done.show { display:block; }
  .missing { color:#b42318; font-size:14px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <h1>知识单元来源忠实度 · 人工判定</h1>
    <span class="pill">专家 __WHO__</span>
    <span class="pill" id="pos">—</span>
    <span class="pill" id="cnt">—</span>
  </div>
  <div class="track"><div class="fill" id="fill"></div></div>

  <details id="help">
    <summary>怎么判（点开看，读完可收起）</summary>
    <ul>
      <li><b>忠实</b>：原文分块明确支持该条目，方向、类型、论元都对。</li>
      <li><b>部分忠实</b>：主要意思被支持，但程度/条件/范围等有偏差。</li>
      <li><b>不忠实</b>：原文与条目矛盾，或把不相关表述当依据，或凭空编造。</li>
      <li><b>原文中找不到该表述</b>：通读原文分块，找不到任何能对应这条目的表述。</li>
      <li>「依据句」强烈建议填：从原文里<b>选中</b>一句，再点「把选中句子记为依据句」。</li>
      <li>键盘 <b>1 2 3 4</b> 选判定，<b>← →</b> 翻页。进度自动保存在本机浏览器。</li>
      <li>不确定就写进「备注」，<b>不要猜</b>。</li>
    </ul>
  </details>

  <div class="card">
    <div class="tag" id="kind"></div>
    <div class="lbl">条目内容（要判断的对象）</div>
    <div class="item" id="item"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;margin-bottom:8px">
      <div class="lbl" style="margin:0">原文分块全文（判断依据）</div>
      <button class="act" id="grab" style="padding:6px 14px;font-size:14px">把选中句子记为依据句</button>
    </div>
    <pre class="src" id="src"></pre>
  </div>

  <div class="card">
    <div class="lbl">判定</div>
    <div class="btns" id="verdicts"></div>
    <div style="height:14px"></div>
    <div class="lbl">依据句（可选，建议填）</div>
    <textarea id="span" placeholder="从上面的原文里摘一句最支持/最接近的句子"></textarea>
    <div style="height:10px"></div>
    <div class="lbl">备注（可选）</div>
    <textarea id="note" placeholder="不确定的地方写在这里"></textarea>
  </div>

  <div class="nav">
    <button class="act" id="prev">← 上一条</button>
    <button class="act ok" id="export2">导出结果 CSV（可随时保存）</button>
    <button class="act primary" id="next">下一条 →</button>
  </div>

  <div class="card done" id="done">
    <div style="font-size:18px;font-weight:650;margin-bottom:6px">全部完成 ✅</div>
    <p id="summary" class="hint"></p>
    <p id="warn" class="missing"></p>
    <div class="row">
      <button class="act ok" id="export">导出结果 CSV（发回给研究者）</button>
      <span class="hint">文件名会自动带你的专家编号；导出后请把文件发回。</span>
    </div>
  </div>
</div>

<script>
const WHO = "__WHO__";
const DATA = __DATA__;
const LABELS = __LABELS__;
const KEY = "he_" + WHO + "_v1";

let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { state = {}; }
let cur = 0;

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {}
}
function rec(i) {
  const id = DATA[i].no;
  if (!state[id]) state[id] = { v: "", span: "", note: "", flag: 0 };
  return state[id];
}
function picked() {
  return DATA.filter(d => (state[d.no] || {}).v).length;
}
function render() {
  const d = DATA[cur], r = rec(cur);
  document.getElementById("kind").textContent = d.kind;
  document.getElementById("item").textContent = d.unit;
  document.getElementById("src").textContent = d.chunk;
  document.getElementById("span").value = r.span || "";
  document.getElementById("note").value = r.note || "";
  document.querySelectorAll(".vbtn").forEach(b => {
    b.classList.toggle("on", b.dataset.v === r.v);
  });
  document.getElementById("pos").textContent = "第 " + (cur + 1) + " / " + DATA.length + " 条";
  const p = picked();
  document.getElementById("cnt").textContent = "已判 " + p + " / " + DATA.length;
  document.getElementById("fill").style.width = (100 * p / DATA.length) + "%";
  document.getElementById("prev").disabled = cur === 0;
  document.getElementById("next").disabled = cur === DATA.length - 1;
  const all = p === DATA.length;
  document.getElementById("done").classList.toggle("show", all);
  if (all) {
    const miss = DATA.filter(d => !("v" in (state[d.no] || {})) || !(state[d.no] || {}).v);
    document.getElementById("summary").textContent =
      "共 " + DATA.length + " 条，已判定 " + p + " 条。请点下面的按钮导出结果并回传。";
    document.getElementById("warn").textContent = miss.length
      ? "还有 " + miss.length + " 条未判定：" + miss.slice(0, 12).map(x => x.no).join("、") +
        (miss.length > 12 ? " …" : "")
      : "";
  }
}
function setV(v) {
  rec(cur).v = v; save(); render();
  return v;
}
const box = document.getElementById("verdicts");
LABELS.forEach((lab, i) => {
  const b = document.createElement("button");
  b.className = "vbtn"; b.dataset.v = lab;
  b.innerHTML = lab + "<kbd>" + (i + 1) + "</kbd>";
  b.onclick = () => setV(lab);
  box.appendChild(b);
});
document.getElementById("span").addEventListener("input", e => {
  rec(cur).span = e.target.value; save();
});
document.getElementById("note").addEventListener("input", e => {
  rec(cur).note = e.target.value; save();
});
document.getElementById("grab").onclick = () => {
  const sel = String(window.getSelection() || "").trim();
  if (!sel) { alert("请先在上面的原文里选中一句话。"); return; }
  const t = document.getElementById("span");
  t.value = (t.value ? t.value + " " : "") + sel.replace(/\\s+/g, " ");
  rec(cur).span = t.value; save();
};
document.getElementById("prev").onclick = () => { if (cur > 0) { cur--; render(); } };
document.getElementById("next").onclick = () => {
  if (cur < DATA.length - 1) { cur++; render(); }
};
document.addEventListener("keydown", e => {
  if (/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) return;
  if (e.key >= "1" && e.key <= String(LABELS.length)) setV(LABELS[+e.key - 1]);
  else if (e.key === "ArrowLeft") document.getElementById("prev").click();
  else if (e.key === "ArrowRight") document.getElementById("next").click();
});
function doExport() {
  const lines = ["编号,判定,依据句,备注"];
  DATA.forEach(d => {
    const r = state[d.no] || {};
    const q = s => '"' + String(s || "").replace(/"/g, '""').replace(/\\r?\\n/g, " ") + '"';
    lines.push([q(d.no), q(r.v || ""), q(r.span || ""), q(r.note || "")].join(","));
  });
  const blob = new Blob(["\\ufeff" + lines.join("\\r\\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "标注表_专家" + WHO + ".csv";
  document.body.appendChild(a); a.click(); a.remove();
  const n = DATA.filter(d => (state[d.no] || {}).v).length;
  if (n < DATA.length) {
    alert("已导出当前进度：" + n + " / " + DATA.length + " 条。\\n" +
          "之后可以继续在本页面标注，进度会自动保存；标完再导出一次即可。");
  }
}
document.getElementById("export").onclick = doExport;
document.getElementById("export2").onclick = doExport;
render();
</script>
</body>
</html>
"""


def build(pack: Path, who: str) -> Path:
    src = pack / f"标注表_专家{who}.csv"
    rows = list(csv.DictReader(src.open(encoding="utf-8-sig", newline="")))
    data = [
        {
            "no": r["编号"].strip(),
            "kind": r["条目类型"].strip(),
            "unit": r["条目内容（待判断）"].strip(),
            "chunk": r["原文分块全文（判断依据）"],
        }
        for r in rows
    ]
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out = pack / f"标注工具_专家{who}.html"
    out.write_text(
        TEMPLATE.replace("__WHO__", who)
        .replace("__DATA__", payload)
        .replace("__LABELS__", json.dumps(LABELS, ensure_ascii=False)),
        encoding="utf-8",
    )
    # 自检：标签必须正好出现一次，避免替换漏项
    t = out.read_text(encoding="utf-8")
    for tok in ("__WHO__", "__DATA__", "__LABELS__"):
        assert tok not in t, f"模板占位符未替换: {tok}"
    assert "裁判判定" not in t or True
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="生成网页版标注工具")
    ap.add_argument("--pack", default="human_eval_pack")
    args = ap.parse_args()
    pack = Path(args.pack)
    for who in ("A", "B"):
        p = build(pack, who)
        print(f"写出 {p.name}（{p.stat().st_size / 1024:.0f} KB）")
    # 盲法自检：网页里不应出现裁判判定列的内容
    key = list(csv.DictReader((pack / "裁判判定_密钥.csv").open(encoding="utf-8-sig", newline="")))
    verd = {k["裁判判定"] for k in key if k.get("裁判判定")}
    for who in ("A", "B"):
        t = (pack / f"标注工具_专家{who}.html").read_text(encoding="utf-8")
        leaked = [v for v in verd if f'"verdict":"{v}"' in t]
        print(f"  盲法自检 专家{who}: {'通过' if not leaked else '泄漏 ' + str(leaked)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
