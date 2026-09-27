"""安全的 .docx 编辑器：只动 run 级文本与段落样式，绝不重写整段。

背景：以前用 `paragraph.text = ...` 改稿，会清空该段**所有** run，
连带删掉行内 OMML 公式、加粗、上标引用 —— 这是"改一次格式乱一次"的根因。
本工具的两条铁律：
  1. 改样式只写 `w:pStyle`，不碰任何 run；
  2. 改文本时把目标串在"拼接后的段落文本"里定位，只把新文本写回**第一个**受影响的
     run，其余受影响的 run 置空 —— 未受影响的 run（公式、粗体、上标）原样保留。

用法：
  python _docx_edit.py <docx> plans.json [--dry-run]
plans.json 是操作数组，支持：
  {"op": "set_style", "para": 245, "style": "Normal"}
  {"op": "replace",   "para": 275, "old": "抽取并发（4）", "new": "抽取并发（2）"}
  {"op": "set_text",  "para": 275, "text": "整段重写（仅当该段没有公式时才用）"}
"""
import json
import sys
from pathlib import Path

from docx import Document


def para_runs_text(par):
    """段落中所有 run 的文本按顺序拼起来，以及每个 run 的起止偏移。"""
    spans = []
    pos = 0
    for r in par.runs:
        t = r.text or ""
        spans.append((pos, pos + len(t), r))
        pos += len(t)
    return "".join(s[2].text or "" for s in spans), spans


def resolve_para(doc, plan):
    """定位目标段落：优先用 find_para（唯一子串），否则用 para（0 基索引）。

    用子串定位是为了避免手抄段号出错 —— 改稿时最贵的错误就是改错段。
    """
    if "find_para" in plan:
        needle = plan["find_para"]
        hits = [i for i, p in enumerate(doc.paragraphs) if needle in (p.text or "")]
        if len(hits) != 1:
            raise ValueError(f"find_para 命中 {len(hits)} 段（要求恰好 1 段）：{needle[:50]!r}")
        return hits[0]
    return plan["para"]


def op_set_style(doc, plan, dry):
    i = resolve_para(doc, plan)
    par = doc.paragraphs[i]
    old = par.style.name if par.style is not None else "?"
    if old == plan["style"]:
        return f"[{i}] 样式已是 {old}，跳过"
    if not dry:
        par.style = doc.styles[plan["style"]]
    return f"[{i}] 样式 {old} -> {plan['style']}"


def op_replace(doc, plan, dry):
    i = resolve_para(doc, plan)
    par = doc.paragraphs[i]
    text, spans = para_runs_text(par)
    old, new = plan["old"], plan["new"]
    n = text.count(old)
    if n != 1:
        return f"[{i}] !! 目标串出现 {n} 次（要求恰好 1 次），跳过：{old[:60]!r}"
    s = text.index(old)
    e = s + len(old)
    hit = [(a, b, r) for (a, b, r) in spans if a < e and b > s and (r.text or "")]
    if not hit:
        return f"[{i}] !! 定位到文本但落在空 run 上，跳过"
    if dry:
        return f"[{i}] {old[:34]!r} -> {new[:34]!r}（命中 {len(hit)} run）"
    # 目标串可能横跨多个 run（Word 会按拼写/语言/格式切 run）。跨 run 时：
    #   第一个受影响 run 保留匹配点**之前**的文本 + 新文本；
    #   中间的 run 整段清空；
    #   最后一个受影响 run 只保留匹配点**之后**的文本。
    # 早期版本把后续 run 一律清空，会连带丢掉匹配点之后的正文 —— 那是会毁段的。
    if len(hit) == 1:
        a, b, r = hit[0]
        t = r.text or ""
        r.text = t[: s - a] + new + t[e - a:]
    else:
        af, bf, rf = hit[0]
        rf.text = (rf.text or "")[: s - af] + new
        for (a, b, r) in hit[1:-1]:
            r.text = ""
        al, bl, rl = hit[-1]
        rl.text = (rl.text or "")[e - al:]
    return f"[{i}] {old[:34]!r} -> {new[:34]!r}"


def op_set_text(doc, plan, dry):
    i = resolve_para(doc, plan)
    par = doc.paragraphs[i]
    if any(el.tag.endswith("}oMath") or el.tag.endswith("}oMathPara")
           for el in par._p.iter()):
        return f"[{i}] !! 该段含公式，拒绝 set_text（会毁掉公式），请用 replace"
    if dry:
        return f"[{i}] set_text（{len(plan['text'])} 字符）"
    runs = par.runs
    if not runs:
        return f"[{i}] !! 该段没有 run，跳过"
    runs[0].text = plan["text"]
    for r in runs[1:]:
        r.text = ""
    return f"[{i}] set_text 完成"


OPS = {"set_style": op_set_style, "replace": op_replace, "set_text": op_set_text}


def op_add_table_row(doc, plan, dry):
    """追加一行：深拷末行的 XML 以继承单元格格式，再改写文字。"""
    import copy
    t = doc.tables[plan["table"]]
    src = t.rows[plan.get("copy_from", len(t.rows) - 1)]
    cells = plan["cells"]
    if dry:
        return f"表{plan['table']} 由第 {plan.get('copy_from', len(t.rows)-1)} 行复制并追加 {cells}"
    t._tbl.append(copy.deepcopy(src._tr))
    row = t.rows[-1]
    for i, v in enumerate(cells):
        if i >= len(row.cells):
            break
        cell = row.cells[i]
        for extra in cell.paragraphs[1:]:          # 只留第一段
            extra._p.getparent().remove(extra._p)
        par = cell.paragraphs[0]
        runs = par.runs
        if runs:
            for r in runs[1:]:                      # 只留第一个 run 承载文本
                r._element.getparent().remove(r._element)
            runs[0].text = v
        else:
            par.add_run(v)
    return f"表{plan['table']} 追加行 {cells}"


OPS["add_table_row"] = op_add_table_row


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv
    docx, plan_file = args[0], args[1]
    plans = json.loads(Path(plan_file).read_text(encoding="utf-8"))

    doc = Document(docx)
    print(f"段落 {len(doc.paragraphs)}  表格 {len(doc.tables)}  模式={'DRY-RUN' if dry else 'WRITE'}")
    for n, plan in enumerate(plans, 1):
        fn = OPS.get(plan.get("op"))
        if fn is None:
            print(f"  {n:3}. !! 未知操作 {plan.get('op')}")
            continue
        try:
            print(f"  {n:3}. {fn(doc, plan, dry)}")
        except Exception as exc:
            print(f"  {n:3}. !! {plan.get('op')} 失败: {type(exc).__name__}: {exc}")

    if not dry:
        doc.save(docx)
        print(f"已保存 {docx}")


if __name__ == "__main__":
    sys.exit(main() or 0)
