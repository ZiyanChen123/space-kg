#!/usr/bin/env python
"""generate_query_set.py — 用 persona–task 方案从语料自动生成评测问题集。

方法来源：Edge 等（GraphRAG）的 question generation，LightRAG 论文 4.1 节沿用同一套
（persona → task → 需要理解整个语料才能回答的高层问题；原文 5×5×5 = 125 题）。原文同时说明
为什么这样出题：这类高层语义问题**没有标准答案**，所以评测用 LLM 多维成对比较，而不是对错打分。

**只有一种口径：从语料出题。**

上下文只含语料原文，不含任何一方的图谱、实体清单或图谱关联。依据是 LightRAG 官方复现脚本
``reproduce/Step_2.py``（它把每篇原文截前 1000 + 后 1000 token 拼成 "description of a dataset"
交给 LLM）。这样做是为了让"给谁出题"与"谁的系统"无关：题目锚在**语料**上，而不是锚在某一家的
图上，各方法才可比。

**为什么删掉了原来的「图谱锚定」模式**：那条路径用自研知识超图出题（把图谱的实体清单与已确认
关系喂给 LLM，并要求问题的观察实体必须命中自研实体表、且在自研图里 k 跳可达）。实测这样出的题
对基线系统性不利 —— 题目的三实体组合在 LightRAG 索引里只有 **2%** 能原样出现（KARMA / kg-gen
各约 74% / 78%），等于按"自研图答得了"筛题。该模式已删除，不要再加回来；自研内部消融（如纯二元
vs 完整超图）同样用本脚本出的语料题集，两臂拿到的是同一批题。

**两个实现注意点**

1. 取文方式用 ``--doc-view abstract``（默认）：只取 ``## Abstract`` 段。**不要用 ``headtail``** ——
   这些 .md 的头部是作者块、尾部是参考文献表，实测会让 LLM 照着引用串出题（"as reported by
   X et al."），题目退化成文献指认而不是机制整合。
2. 语料覆盖统计（术语命中篇数、同篇共现）**默认只报告不丢弃**：LLM 会改写术语，按"必须逐字命中"
   硬筛会误杀好题（实测 125 题里 85 题有非逐字术语，但术语平均命中 8 篇）。要过滤加 ``--strict-terms``。

用法::

    # 只看提示词、不调 LLM
    python scripts/data_prep/generate_query_set.py --corpus data/raw/md --dry-run

    # 正式生成（不占 GPU；走 OpenAI 兼容口，可指硅基流动的 DeepSeek）
    python scripts/data_prep/generate_query_set.py --corpus data/raw/md \
        --base-url https://api.siliconflow.cn/v1 --api-key $KEY \
        --model deepseek-ai/DeepSeek-V4-Flash \
        --users 5 --tasks-per-user 5 --questions-per-task 5 \
        --out queries.txt --json output/query_set/query_set.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # E402: 入口脚本先补 sys.path 再导入 agent

from agent.json_utils import extract_json_object  # noqa: E402
from agent.llm_factory import LLMFactory, add_llm_cli_args, endpoint_from_args  # noqa: E402


# ----------------------------------------------------------------------
# 一、从语料出题（方法中立）
# ----------------------------------------------------------------------
# 依据 LightRAG 官方复现脚本 ``reproduce/Step_2.py``：出题上下文**只有语料**，不含任何一方
# 的索引（它把每篇原文截前 1000 + 后 1000 token 拼成 "description of a dataset" 交给 LLM）。
# 这么做是为了让"给谁出题"这件事与"谁的系统"无关：题目锚在语料上，而不是锚在某一家的图上。
#
# 与原文的两点差异（论文里要写明）：
#   1. 原文不分词，这里按**字符**截（比例相同：前 2/3、后 1/3），避免引入分词依赖；
#   2. 原文出完题直接用（它用 LLM 多维成对比较），我们的表 6 要算**断言支持率**，所以额外
#      记录每道题的关键术语在语料里的命中与共现情况 —— **默认只报告不丢弃**（``--strict-terms``
#      才按它过滤）。

PERSONA_PROMPT_CORPUS = """You are designing an evaluation question set for a corpus of space biology papers.

Dataset description:
{dataset}

Identify {n_users} potential users who would engage with this dataset. Each must have a distinct
professional background and a distinct reason to consult this corpus, so that together they cover
different sides of it (for example: a flight surgeon monitoring crew health in orbit, a molecular
biologist working on bone metabolism, a radiation protection engineer, a researcher doing microbiome
quality control, a pharmacologist screening anti-osteoporosis drugs).

Requirements:
- the {n_users} users must not overlap; their professional perspectives must be distinguishable;
- give each user a 2-3 sentence description (background + why they would use this dataset).

Output JSON only, no explanation:
{{"users": [{{"id": "U1", "role": "...", "profile": "..."}}, ...]}}
"""

TASK_PROMPT_CORPUS = """You are designing an evaluation question set for a corpus of space biology papers.

User ({user_id}):
- role: {role}
- profile: {profile}

Dataset description:
{dataset}

List {n_tasks} tasks this user would perform with this dataset: real needs that require integrating
knowledge across several papers (for example "assess the multi-pathway effect of an intervention on
bone mineral density", "work out the fluid-shift mechanism behind a symptom").

Requirements:
- one sentence per task, grounded in the dataset above; do not write vague statements such as
  "review some topic";
- the {n_tasks} tasks must cover different directions.

Output JSON only:
{{"tasks": [{{"id": "{user_id}-T1", "task": "..."}}, ...]}}
"""

QUESTION_PROMPT_CORPUS = """You are designing an evaluation question set for a corpus of space biology papers.

User: {role} ({profile})
Task the user needs to perform: {task}

Dataset description:
{dataset}

Generate {n_questions} questions that require a **high-level understanding of the entire dataset**,
not the lookup of a single fact. For each question:

1. name 3-8 **key terms** the question revolves around, written the way the literature writes them
   (recorded as `key_terms`; these are metadata for the analysis, not a constraint);
2. ask about a **mechanism** (why / how / what happens), not "what is X";
3. the question must be answerable in principle from the corpus above, and must not be answerable
   from a single sentence of a single paper;
4. the question must read as a complete English sentence ending with a question mark.

Output JSON only:
{{"questions": [{{"id": "{prefix}-Q1", "question": "...", "key_terms": ["...", "...", "..."]}}, ...]}}
"""


def _flatten(text: str) -> str:
    """把正文压成单行（比对术语命中时不希望换行/连字符断词干扰）。"""
    return re.sub(r"\s+", " ", text or "").strip()


_ABSTRACT_RE = re.compile(r"^[ \t]*#{0,3}[ \t]*abstract\b", re.I | re.M)


def doc_view(text: str, mode: str, doc_chars: int) -> str:
    """把一篇文档压成喂给 LLM 的一段文本。

    ``headtail``：LightRAG ``reproduce/Step_2.py`` 的原做法（前段 + 后段）。**实测有问题**：
    这些 .md 的头部是作者/单位块、尾部是参考文献表，结果 LLM 会照着引用串出题（"as reported by
    X et al."），题目退化成文献指认而不是机制整合。

    ``abstract``（默认）：只取「标题 + 摘要」区，把作者块与参考文献表排除掉。找不到 Abstract
    标记时才退回前 N 字符。取法对所有方法一致，仍然是方法中立的。
    """
    flat = _flatten(text)
    if mode != "abstract":
        head = int(doc_chars * 2 / 3)
        tail = doc_chars - head
        if len(flat) <= doc_chars:
            return flat
        return flat[:head] + " … " + (flat[-tail:] if tail > 0 else "")
    m = _ABSTRACT_RE.search(text or "")
    if not m:
        return flat[:doc_chars]
    seg = (text or "")[m.end() :]
    nxt = re.search(r"\n[ \t]*#{1,3}[ \t]+\S", seg)  # 摘要到下一个标题为止
    seg = seg[: nxt.start()] if nxt else seg[: doc_chars * 2]
    # 不拼标题：有些 .md 把标题与作者写在同一行（"…Their Recovery Brandon R. Macias, PhD; …"），
    # 拼上去等于把作者名喂给 LLM，会诱导出"as reported by X et al."式的文献指认题。
    # 每篇已经有 [paper_id] 作标签，摘要首句本身也会点明主题。
    return _flatten(seg)[:doc_chars]


def _corpus_files(corpus_dir: Path, file_list: Optional[str]) -> List[Path]:
    """语料清单：优先按 file_list（每行一个 .md 文件名），否则取目录下全部 .md。"""
    if file_list:
        fl = Path(file_list)
        if not fl.is_absolute():
            fl = ROOT / fl
        if fl.exists():
            names = [
                ln.strip()
                for ln in fl.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")
            ]
            out = []
            for n in names:
                p = corpus_dir / (n if n.endswith(".md") else f"{n}.md")
                if p.exists():
                    out.append(p)
            print(f"[corpus] 按清单 {fl.name} 取到 {len(out)}/{len(names)} 篇", flush=True)
            return sorted(out)
        print(f"[WARN] 清单不存在：{fl}，改为取目录下全部 .md", flush=True)
    return sorted(corpus_dir.glob("*.md"))


def build_dataset_description(
    files: Sequence[Path], doc_chars: int, max_chars: int, view: str = "abstract"
) -> Tuple[str, Dict[str, Any]]:
    """拼「数据集描述」：每篇取一段，保证**每一篇都露面**（否则题目会集中在被截到的少数几篇上）。

    取文方式见 :func:`doc_view`。整份语料超出 ``max_chars`` 时按篇数均摊。
    """
    n = max(1, len(files))
    per_doc = max(200, min(int(doc_chars), int(max_chars) // n))
    blocks = []
    for p in files:
        # **不要给每篇加 [论文编号] 前缀**：实测加了之后 LLM 会照着编号写任务（"integrate findings
        # from 10.1001_jama... and 10.1038_s41433..."），题目随之退化成"比较这几篇文献"的文献指认题。
        # 只用空行分隔，与 LightRAG Step_2.py 一致。
        blocks.append(doc_view(p.read_text(encoding="utf-8", errors="ignore"), view, per_doc))
    desc = "\n\n".join(blocks)
    return desc, {
        "docs": len(files),
        "per_doc_chars": per_doc,
        "view": view,
        "total_chars": len(desc),
    }


def term_doc_hits(term: str, doc_texts: Dict[str, str]) -> List[str]:
    """该术语逐字出现在哪些篇里（大小写不敏感）。方法中立的判据：只看语料原文。"""
    t = _flatten(term).lower()
    if not t:
        return []
    return [name for name, txt in doc_texts.items() if t in txt.lower()]


def corpus_term_stats(
    terms: Sequence[str], doc_texts: Dict[str, str], cooccur_min: int = 2
) -> Dict[str, Any]:
    """一道题的关键术语在语料里的覆盖情况：逐术语命中篇数 + 是否有篇同时含 ``cooccur_min`` 个。"""
    per_term = {t: term_doc_hits(t, doc_texts) for t in terms if str(t).strip()}
    co_docs = []
    for name, txt in doc_texts.items():
        low = txt.lower()
        cnt = sum(1 for t in per_term if _flatten(t).lower() in low)
        if cnt >= cooccur_min:
            co_docs.append(name)
    return {
        "per_term_docs": {t: len(v) for t, v in per_term.items()},
        "n_terms_in_corpus": sum(1 for v in per_term.values() if v),
        "cooccur_docs": co_docs,
        "cooccur_ok": bool(co_docs),
    }


def write_corpus_review_sheet(
    records: Sequence[Dict[str, Any]],
    doc_texts: Dict[str, str],
    out_path: Path,
    title: str = "Query set candidates (corpus mode) - review sheet",
) -> Path:
    """人看的审阅表：每题一行，附「这些关键术语在语料里出现在几篇里、有没有同篇共现」。

    这是回答"题目是不是语料支撑得住的"的东西 —— 与 GL 图无关，任何方法都能查。
    """
    lines = [
        f"# {title}",
        "",
        f"{len(records)} questions. `Corpus coverage` lists, for each key term, how many of "
        "the documents contain it verbatim; `co-occurrence` names the documents where at "
        "least two key terms appear together. Both are computed on the raw corpus only, so "
        "they are independent of any system's index.",
        "",
    ]
    for i, r in enumerate(records, 1):
        lines.append(f"## {i}. {r.get('id') or '(no id)'}")
        lines.append(f"- **User**: {r.get('role') or ''} ({r.get('user')})")
        lines.append(f"- **Task**: {r.get('task') or ''}")
        lines.append(f"- **Question**: {r.get('question') or ''}")
        st = r.get("corpus_stats") or {}
        pt = st.get("per_term_docs") or {}
        lines.append(
            "- **Key terms** (documents containing it / %d): %s"
            % (len(doc_texts), ", ".join(f"{k} ({v})" for k, v in pt.items()))
        )
        co = st.get("cooccur_docs") or []
        lines.append(
            "- **Co-occurrence**: "
            + (
                f"{len(co)} docs, e.g. {', '.join(co[:3])}"
                if co
                else "**none** (no document contains two of these terms)"
            )
        )
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _chat(llm, prompt: str) -> Optional[Dict[str, Any]]:
    """一次 LLM 调用 + 鲁棒 JSON 解析；失败返回 None（调用方决定是否跳过）。"""
    response = llm.invoke(prompt)
    text = getattr(response, "content", None) or str(response)
    if isinstance(text, list):  # 某些客户端返回分块
        text = "".join(str(x) for x in text)
    try:
        return extract_json_object(text)
    except Exception:
        return None


def _run_corpus_mode(args) -> int:
    """语料出题模式：上下文只有语料，不读任何一方的图谱。"""
    corpus_dir = Path(args.corpus)
    if not corpus_dir.is_absolute():
        corpus_dir = ROOT / corpus_dir
    if not corpus_dir.is_dir():
        print(f"[ERR] 语料目录不存在：{corpus_dir}")
        return 1

    files = _corpus_files(corpus_dir, args.corpus_file_list)
    if not files:
        print(f"[ERR] {corpus_dir} 下没有取到任何 .md")
        return 1

    doc_texts = {p.stem: _flatten(p.read_text(encoding="utf-8", errors="ignore")) for p in files}
    dataset, info = build_dataset_description(
        files, args.doc_chars, args.max_chars, view=args.doc_view
    )
    print(
        f"[corpus] {info['docs']} 篇；每篇取 {info['per_doc_chars']} 字符（view={info['view']}）；"
        f"数据集描述共 {info['total_chars']} 字符（粗估 ≈{info['total_chars'] // 4} tokens）",
        flush=True,
    )
    print(
        "[mode] 语料出题（方法中立）：上下文只含语料，不含任何一方的图谱、实体清单或关联",
        flush=True,
    )

    plan = (
        f"{args.users} 用户 × {args.tasks_per_user} 任务 × "
        f"{args.questions_per_task} 题 = "
        f"{args.users * args.tasks_per_user * args.questions_per_task} 道候选"
    )
    print(f"[plan] {plan}（LightRAG 原文 5×5×5=125）", flush=True)

    if args.dry_run:
        print("\n" + "=" * 70 + "\n[数据集描述 节选]\n" + "=" * 70)
        print(dataset[:2500])
        print("\n" + "=" * 70 + "\n[persona 提示词]\n" + "=" * 70)
        print(PERSONA_PROMPT_CORPUS.format(dataset="<同上>", n_users=args.users))
        print("\n" + "=" * 70 + "\n[question 提示词模板]\n" + "=" * 70)
        print(QUESTION_PROMPT_CORPUS)
        print("\n[--dry-run] 未调用 LLM、未写盘。")
        return 0

    factory = LLMFactory(endpoint=endpoint_from_args(args))
    llm = factory.create(temperature=args.temperature)

    # --- 1) personas ---
    data = _chat(llm, PERSONA_PROMPT_CORPUS.format(dataset=dataset, n_users=args.users))
    users = (data or {}).get("users") or []
    if not users:
        print("[ERR] 第一步就失败了：没拿到 users（LLM 输出无法解析或为空）", flush=True)
        return 1
    print(f"[1/3] 生成使用者 {len(users)} 类", flush=True)

    # --- 2) tasks ---
    tasks_by_user: Dict[str, List[Dict[str, Any]]] = {}
    for u in users:
        uid = str(u.get("id") or f"U{len(tasks_by_user) + 1}")
        d = _chat(
            llm,
            TASK_PROMPT_CORPUS.format(
                user_id=uid,
                role=u.get("role", ""),
                profile=u.get("profile", ""),
                dataset=dataset,
                n_tasks=args.tasks_per_user,
            ),
        )
        tasks_by_user[uid] = (d or {}).get("tasks") or []
        print(
            f"      {uid} {str(u.get('role', ''))[:26]:<28} → {len(tasks_by_user[uid])} 项任务",
            flush=True,
        )
    if not sum(len(v) for v in tasks_by_user.values()):
        print("[ERR] 第二步失败：没拿到任何任务", flush=True)
        return 1
    print(f"[2/3] 共 {sum(len(v) for v in tasks_by_user.values())} 项任务", flush=True)

    # --- 3) questions ---
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for u in users:
        uid = str(u.get("id") or "")
        for t in tasks_by_user.get(uid, []):
            tid = str(t.get("id") or "")
            d = _chat(
                llm,
                QUESTION_PROMPT_CORPUS.format(
                    role=u.get("role", ""),
                    profile=u.get("profile", ""),
                    task=t.get("task", ""),
                    dataset=dataset,
                    n_questions=args.questions_per_task,
                    prefix=tid or uid,
                ),
            )
            for q in (d or {}).get("questions") or []:
                text = str(q.get("question") or "").strip()
                if not text:
                    continue
                terms = [str(x).strip() for x in (q.get("key_terms") or []) if str(x).strip()]
                stats = corpus_term_stats(terms, doc_texts)
                rec = {
                    "id": str(q.get("id") or ""),
                    "user": uid,
                    "role": u.get("role", ""),
                    "task": t.get("task", ""),
                    "question": text,
                    "key_terms": terms,
                    "corpus_stats": stats,
                }
                # 默认只报告不丢弃：过滤会不会误杀，先看数据再决定（--strict-terms 才真丢）
                if args.strict_terms and not stats["cooccur_ok"]:
                    rec["drop_reason"] = (
                        "no document contains two key terms together (corpus co-occurrence check)"
                    )
                    dropped.append(rec)
                else:
                    kept.append(rec)
            print(f"      {tid:<8} 累计保留 {len(kept)} / 丢弃 {len(dropped)}", flush=True)

    if args.max_samples and len(kept) > args.max_samples:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for r in kept:
            buckets.setdefault(r["user"], []).append(r)
        picked: List[Dict[str, Any]] = []
        while len(picked) < args.max_samples and any(buckets.values()):
            for uid in list(buckets):
                if buckets[uid]:
                    picked.append(buckets[uid].pop(0))
                    if len(picked) >= args.max_samples:
                        break
        print(f"[cap] 轮转取样保留 {len(picked)} 题（共筛出 {len(kept)} 题）", flush=True)
        kept = picked

    if not kept:
        print("[ERR] 一道题都没通过校验。可去掉 --strict-terms 看看。", flush=True)
        return 1

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(r["question"] for r in kept) + "\n", encoding="utf-8")

    print(f"\n[3/3] 完成：保留 {len(kept)} 题 → {out_path}")
    if dropped:
        print(f"      丢弃 {len(dropped)} 题（--strict-terms 生效）")
    miss = sum(1 for r in kept if r["corpus_stats"]["n_terms_in_corpus"] < len(r["key_terms"]))
    noc = sum(1 for r in kept if not r["corpus_stats"]["cooccur_ok"])
    print(
        f"      [诊断，仅报告不丢弃] 有术语未在语料逐字命中的题 {miss}/{len(kept)}；"
        f"无同篇共现的题 {noc}/{len(kept)}"
    )

    if args.json:
        jp = Path(args.json)
        if not jp.is_absolute():
            jp = ROOT / jp
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(
            json.dumps(
                {
                    "method": "corpus-based persona-task question generation "
                    "(following LightRAG reproduce/Step_2.py; context = raw corpus only)",
                    "corpus": {"dir": str(corpus_dir), "file_list": args.corpus_file_list, **info},
                    "params": {
                        "users": args.users,
                        "tasks_per_user": args.tasks_per_user,
                        "questions_per_task": args.questions_per_task,
                        "strict_terms": args.strict_terms,
                    },
                    "users": users,
                    "tasks": tasks_by_user,
                    "kept": kept,
                    "dropped": dropped,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"      明细（含语料命中诊断）→ {jp}")

    if args.review_sheet:
        rp = Path(args.review_sheet)
        if not rp.is_absolute():
            rp = ROOT / rp
        write_corpus_review_sheet(kept, doc_texts, rp)
        print(f"      审阅表（每题附语料覆盖）→ {rp}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="用 persona–task 方案从语料生成评测问题集（方法中立口径）"
    )
    ap.add_argument(
        "--corpus",
        required=True,
        help="语料目录（如 data/raw/md）。上下文只含语料，不含任何一方的图谱",
    )
    ap.add_argument(
        "--corpus-file-list",
        dest="corpus_file_list",
        default="config/subset100.txt",
        help="语料清单（每行一个 .md 文件名）；不存在则取目录下全部 .md",
    )
    ap.add_argument(
        "--doc-view",
        dest="doc_view",
        choices=("abstract", "headtail"),
        default="abstract",
        help="每篇取哪一段：abstract=标题+摘要（默认，避开作者块与参考文献）；"
        "headtail=前段+后段（实测会诱导出「某 et al.」式的文献指认题）",
    )
    ap.add_argument("--doc-chars", type=int, default=600, help="每篇取多少字符，默认 600")
    ap.add_argument(
        "--max-chars",
        type=int,
        default=60000,
        help="数据集描述的总字符上限（超出则按篇数均摊，保证每篇露面）",
    )
    ap.add_argument("--out", default="queries.txt", help="输出「一行一题」的查询集（英文）")
    ap.add_argument("--json", default="", help="另存含语料命中诊断的 JSON")
    ap.add_argument(
        "--review-sheet",
        default="",
        dest="review_sheet",
        help="另存人看的审阅表（Markdown）：每题附语料覆盖",
    )
    ap.add_argument("--users", type=int, default=5, help="生成几类使用者（LightRAG 原文 5）")
    ap.add_argument("--tasks-per-user", type=int, default=5, help="每人几项任务（原文 5）")
    ap.add_argument("--questions-per-task", type=int, default=5, help="每任务几道题（原文 5）")
    ap.add_argument(
        "--strict-terms",
        dest="strict_terms",
        action="store_true",
        help="按「关键术语需在同一篇文献里共现」丢弃题目。**默认只报告不丢弃**："
        "LLM 会改写术语，硬筛会误杀好题",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="最多保留几道题（0=不截断）；按使用者轮转取样，不是顺序截断",
    )
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--dry-run", action="store_true", help="只打印提示词，不调 LLM")
    add_llm_cli_args(ap)
    args = ap.parse_args()
    return _run_corpus_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
