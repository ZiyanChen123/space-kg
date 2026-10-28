# -*- coding: utf-8 -*-
"""append_supplement.py — 给补充材料追加 S2–S5（对应正文新增的 §3.2 / §4.5 / §4.6）。

原文件不动，产物是 ``补充材料_修改稿.docx``。

追加内容：
  S2  HyperGraphRAG 基线：实现细节与对上游默认设置的偏离（正文 §3.2 承诺的"附录说明"）
  S3  人工核验的材料与协议（正文 §4.5）
  S4  计算成本与时延的采集方法（正文 §4.6）
  S5  复现流程（代码版本、运行顺序、人工环节）

用法::

    python paper_revision/append_supplement.py
"""
from __future__ import annotations

from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "补充材料.docx"
DST = ROOT / "补充材料_修改稿.docx"

S2 = [
    ("p", "本文把 HyperGraphRAG 作为与自身表示最接近的公开工作纳入解释侧对比。为使两者之间的差异只来自检索结构，"
          "其索引所用的语料（同一 100 篇子集）、抽取骨干（Qwen3.5-9B，4 bit）与嵌入模型（BAAI/bge-m3）"
          "与本文完全一致；索引建成后只取其检索上下文，生成与审计沿用本文统一的提示与审计器，"
          "记录字段与 LightRAG 臂同构。上游实现中，实体抽取提示把实体类型列表注释掉、采用开放类型；"
          "本文使用 12 类生物医学类型约束抽取，这一约束对本文更严格。"),
]

S2_TABLE = {
    "caption": "Table S2. 对上游 HyperGraphRAG 默认设置的偏离及其影响方向。",
    "header": ["项目", "上游默认", "本文使用", "原因", "对结论的影响方向"],
    "rows": [
        ["多轮补采（gleaning）轮数", "2", "0",
         "本地 9B 单轮抽取即可能达到输出上限；两轮会使 100 篇建索引时间增至三倍", "不利于基线"],
        ["单次生成上限", "无", "6,000 token，并以 <|COMPLETE|> 为停止序列",
         "不封顶时单个分块会生成至上下文上限（实测 2,000+ token 仍不停止）", "中性，仅截断异常输出"],
        ["分块大小", "1,200 token", "1,800 token",
         "把 100 篇建索引压缩到可接受时长", "有利于基线（其每次抽取看到的上下文约为本文的 2.4 倍）"],
        ["实体类型约束", "开放类型（提示中已注释）", "12 类生物医学类型",
         "与本文构建侧保持同一类型体系", "不利于本文（对以精确率为口径的指标）"],
    ],
    "note": "注：本文流水线按 3,000 字符（约 750 token）分块。为适配本地骨干而必须关闭思考模式"
            "（reasoning_effort=none）一项，本文与所有基线一致，不构成方法间差异。",
}

S3 = [
    ("p", "正文 §4.5 报告的人工核验共四项任务，材料包、标注工具与统计脚本随代码仓库发布，"
          "抽样使用固定随机种子（20261027），两位标注者独立完成、分歧条目经讨论后仲裁。"
          "各任务的规模、标签体系与对应指标如下（表 S3）。其中“来源忠实度”沿用正文表 4 的口径，"
          "“审计判定”把机器判定的“有据/无据”与人工判定对齐后计算精确率、召回率与 F1，"
          "“超边语义”回答的是“这些实体在原文中是否确实构成同一机制单元”，"
          "与来源忠实度互不替代；题目质量与端到端盲评面向读者，分别回答“题目本身是否成立”"
          "与“解释是否对研究者有用”。"),
]

S3_TABLE = {
    "caption": "Table S3. 人工核验任务、标签体系与对应指标。",
    "header": ["任务", "抽样规模", "标签体系", "对应指标"],
    "rows": [
        ["来源忠实度", "100 条（Q1/Q8 × 二元关系/超边各 25 条）",
         "忠实 / 部分忠实 / 不忠实 / 原文中找不到对应表述", "专家间一致率与 κ；裁判与专家的一致率与 κ"],
        ["审计判定", "100 条断言（80 条判为有据、20 条判为无据，混排）",
         "足以支持 / 部分支持 / 不足以支持 / 无法判断", "以人工为金标准的精确率、召回率、F1 与 κ"],
        ["超边语义", "100 条超边（跨 12 篇图谱）",
         "是 / 部分 / 否 / 原文不足（并记录把握程度）", "超边语义正确率；与来源忠实度并列报告"],
        ["题目质量", "40 道机制问题",
         "是否多元机制 / 能否作答 / 保留或改写或删除", "题目层面的专家间一致率与 κ"],
        ["端到端盲评", "15 题 × 4 方法（A–D 随机排序）",
         "机制链条完整性、可检验性、总体可用性（1–5 分）", "各方法盲评均分、排序与标注者间一致性"],
    ],
    "note": "注：标注材料仅包含评测语料内的原文分块与生成阶段检索到的材料，不含外部知识；"
            "标注者不得查看机器判定（密钥文件单独保存，只供分析阶段使用）。",
}

S4 = [
    ("p", "正文 §4.6 的成本与时延数据采集自新跑的批次，采集点位于每次 LLM 调用的出口，"
          "记录模型、接入点、端到端时延、输入/输出 token 与成败标记，写入 JSONL 日志，"
          "由聚合脚本统计为每篇文献的调用次数、token 消耗与墙钟时间。"),
    ("p", "两处技术细节需要说明。其一，流水线中相当一部分调用走结构化输出，"
          "返回值里不含 usage，因此采集以回调（callback）方式挂在底层请求上，而不是在调用包装层读取返回值；"
          "其二，关系抽取使用流式调用，而流式接口默认不在数据块中返回 usage，"
          "必须显式要求 include_usage 才能拿到 token 统计——加上这一项之前，采集覆盖率约为 53%，"
          "之后为 99.7%。为避免命中缓存导致调用被跳过而丢失 token 记录，"
          "所有被测批次均使用全新的输出目录后缀，强制重算。"),
    ("p", "早期消融批次未采集 token（客户端未回传 usage），因此正文只报告新采集批次的数据，"
          "不对历史批次做估算。墙钟时间取整批次的起止时间戳，包含排队与其它作业的机器级争用，"
          "因此跨系统的绝对秒数只作参考，正文强调每篇文献的相对成本比。"),
]

S4_TABLE = {
    "caption": "Table S4. 成本与时延的采集字段与口径。",
    "header": ["字段", "含义", "来源"],
    "rows": [
        ["prompt_tokens / completion_tokens / total_tokens", "单次调用的输入、输出与合计 token",
         "接口返回的 usage（流式调用显式要求 include_usage）"],
        ["elapsed_ms", "单次调用的端到端耗时，含排队", "客户端计时"],
        ["model / base_url", "本次调用使用的骨干与接入点", "客户端记录"],
        ["ok / error", "调用是否成功及异常信息", "客户端记录"],
        ["每篇墙钟", "整批次的起止时间戳差", "运行脚本写入的时间戳"],
    ],
    "note": "注：所有被测系统使用同一 5 篇文献子集、同一骨干模型与同一嵌入模型；"
            "四个构建系统的采集入口一致（本文与单智能体经流水线内建的采集点，KARMA 与 kg-gen 经同一透明代理）。",
}

S5 = [
    ("p", "复现顺序如下：先在本地完成代码版本冻结并同步到集群（同步脚本只推送代码，不触碰集群的 config/.env、"
          "data/、output/、cache/ 与 logs/），再在集群按以下顺序运行："
          "（1）12 组消融配置构建图谱；（2）外部来源核验与事后重复/冲突统计；"
          "（3）解释侧七种方法的 125 题采集与统一审计；（4）成本与时延采集；"
          "（5）人工核验材料的生成与标注回收。"
          "第（3）步的 HyperGraphRAG 臂需要先建索引（scripts/data_prep/build_hypergraphrag_index.py），"
          "再采集（scripts/collect_hypergraphrag.py）；"
          "第（5）步的材料由 scripts/figures/build_human_packs.py 生成，"
          "标注回收后由 scripts/figures/human_eval_report.py 统计一致率。"),
    ("p", "计算环境与论文一致：Qwen3.5-9B（4 bit）、两块 Tesla P100（各 16 GB）、"
          "Ollama 提供 OpenAI 兼容接口、上下文长度 32,768 tokens、嵌入使用 BAAI/bge-m3。"
          "所有随机过程均固定种子，抽取与评估温度为 0.0、摘要 0.1。"),
]


def add_heading(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    return p


def add_body(doc, text):
    p = doc.add_paragraph()
    p.add_run(text)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(text)
    return p


def add_note(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(9)
    return p


def add_table(doc, spec):
    table = doc.add_table(rows=len(spec["rows"]) + 1, cols=len(spec["header"]))
    table.style = doc.styles["Table Grid"]
    table.alignment = 1
    for j, h in enumerate(spec["header"]):
        cell = table.cell(0, j)
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
    for i, row in enumerate(spec["rows"], start=1):
        for j, v in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            run = cell.paragraphs[0].add_run(v)
            run.font.size = Pt(9)
    return table


def main() -> int:
    doc = docx.Document(str(SRC))

    add_heading(doc, "S2  HyperGraphRAG 基线：实现细节与对上游默认设置的偏离")
    for kind, text in S2:
        add_body(doc, text)
    add_caption(doc, S2_TABLE["caption"])
    add_table(doc, S2_TABLE)
    add_note(doc, S2_TABLE["note"])

    add_heading(doc, "S3  人工核验的材料与协议")
    for kind, text in S3:
        add_body(doc, text)
    add_caption(doc, S3_TABLE["caption"])
    add_table(doc, S3_TABLE)
    add_note(doc, S3_TABLE["note"])

    add_heading(doc, "S4  计算成本与时延的采集方法")
    for kind, text in S4:
        add_body(doc, text)
    add_caption(doc, S4_TABLE["caption"])
    add_table(doc, S4_TABLE)
    add_note(doc, S4_TABLE["note"])

    add_heading(doc, "S5  复现流程")
    for kind, text in S5:
        add_body(doc, text)

    doc.save(str(DST))
    print(f"saved {DST}（段落 {len(doc.paragraphs)}，表 {len(doc.tables)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
