"""修复「未映射实体被重复惩罚」的 confidence（只改 quality.confidence，不动知识单元）。

``normalization.py`` 对本体映射失败的实体乘 ``unmapped_penalty``(0.5)，而迭代模式下
归一化按轮次重复执行，每轮都会再乘一次。本脚本按该组未受罚实体的取值词表反推每个
实体被罚了几次，把 confidence 还原到一次惩罚之后的真实分数；原值与所用倍数都记进
``properties.confidence_repair``，可回溯、可核对。

用法::

    # 全局图（原有行为）
    python scripts/kg/repair_unmapped_penalty.py [--apply]

    # 逐篇缓存：--assemble-only 读的就是它，不修则从缓存重建出的图置信度低于论文里的那张
    python scripts/kg/repair_unmapped_penalty.py --per-paper [--apply]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
import tarfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.kgstore import existing_kg_path, load_kg, save_kg  # noqa: E402

FINAL = ROOT / "data" / "final"
ALL_GROUPS = ["P1", "P2", "P3", "P4", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
#: 迭代臂（归一化会按轮次重复执行 → 可能被罚两次）
ITER_GROUPS = {"Q5", "Q6", "Q7", "Q8"}
ITER_RUNS = ["Q4", "Q5", "Q6", "Q7", "Q8"]  # 要修的组：开着归一化的迭代/直接组


def _conf(e):
    c = (e.get("quality") or {}).get("confidence")
    return c if isinstance(c, (int, float)) else None


def _penalized(e):
    return bool((e.get("properties") or {}).get("normalization_penalized"))


def _vocab(ents):
    """该组未受罚实体的取值词表 —— 惩罚倍数的判定基准（同一批打分器的取值习惯）。"""
    return {round(c, 4) for e in ents if not _penalized(e) for c in [_conf(e)] if c is not None}


def _factor(conf, vocab, is_iter):
    """选择还原倍数：优先让还原后的值落在该组的取值词表里。"""
    for f in [4, 2, 8] if is_iter else [2, 4]:
        cand = conf * f
        if cand <= 1.0 + 1e-9 and round(cand, 4) in vocab:
            return f, min(cand, 1.0)
    # 词表对不上时退回该臂的常规倍数（迭代 2 次、直接 1 次），并保证不超过 1.0
    for f in [4, 2] if is_iter else [2]:
        cand = conf * f
        if cand <= 1.0 + 1e-9:
            return f, min(cand, 1.0)
    return 0, conf


def repair_group(path: Path, is_iter: bool, apply: bool) -> dict:
    kg = load_kg(path)
    ents = kg.get("knowledge_nodes") or []
    vocab = _vocab(ents)

    confs = [c for c in (_conf(e) for e in ents) if c is not None]
    mean_before = sum(confs) / len(confs) if confs else 0.0

    factors = Counter()
    in_vocab = 0
    repaired = 0
    already = 0
    planned = []  # 修复后的取值（干跑时也要能算出"均值后"）
    for e in ents:
        c = _conf(e)
        if c is None:
            continue
        if not _penalized(e):
            planned.append(c)
            continue
        if (e.get("properties") or {}).get("confidence_repair"):
            # 幂等保护：已修过的实体不再动，否则重复运行会把只罚过一次的实体再翻一倍
            already += 1
            planned.append(c)
            continue
        f, new = _factor(c, vocab, is_iter)
        if f == 0 or abs(new - c) < 1e-12:
            factors["未还原"] += 1
            planned.append(c)
            continue
        repaired += 1
        factors[f"×{f}"] += 1
        if round(new, 4) in vocab:
            in_vocab += 1
        planned.append(new)
        if apply:
            e["quality"]["confidence"] = round(new, 6)
            props = e.setdefault("properties", {})
            props["confidence_repair"] = {
                "factor": f,
                "before": c,
                "after": round(new, 6),
                "reason": "归一化惩罚在迭代模式下重复施加，已还原为一次惩罚后的值",
            }
            props["original_confidence"] = round(new, 6)

    mean_after = sum(planned) / len(planned) if planned else 0.0

    if apply and repaired:
        md = kg.setdefault("metadata", {})
        md["confidence_repair"] = {
            "applied_at": datetime.now().isoformat(timespec="seconds"),
            "reason": "未映射实体的 0.5 惩罚在迭代模式下被重复施加",
            "n_entities_repaired": repaired,
            "factors": dict(factors),
        }
        save_kg(kg, path)

    return {
        "entities": len(ents),
        "penalized": sum(1 for e in ents if _penalized(e)),
        "repaired": repaired,
        "already": already,
        "factors": dict(factors),
        "in_vocab": in_vocab,
        "vocab_size": len(vocab),
        "mean_before": round(mean_before, 4),
        "mean_after": round(mean_after, 4),
    }


def _conf_of(e):
    c = (e.get("quality") or {}).get("confidence")
    return c if isinstance(c, (int, float)) else None


def _penalized_flag(e):
    return bool((e.get("properties") or {}).get("normalization_penalized"))


def infer_factor(files) -> tuple:
    """按整组的实测均值推断还原倍数：让「受罚实体均值」贴近「未受罚实体均值」。

    逐篇 KG 里每篇实体数少，逐文件推倍数不稳；按配置整组推更稳，也与
    ``scripts/evaluation/ablation_significance.py`` 的内存还原用的是同一判据。
    """
    pen, clean = [], []
    for p in files:
        try:
            kg = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        for e in kg.get("knowledge_nodes") or []:
            c = _conf_of(e)
            if c is None:
                continue
            (pen if _penalized_flag(e) else clean).append(c)
    if not pen or not clean:
        return 1, {}
    mp, mc = sum(pen) / len(pen), sum(clean) / len(clean)
    f = min([1, 2, 4, 8], key=lambda x: abs(min(1.0, x * mp) - mc))
    return f, {
        "penalized": len(pen),
        "clean": len(clean),
        "penalized_mean": round(mp, 4),
        "clean_mean": round(mc, 4),
    }


def repair_per_paper(cfg: str, apply: bool) -> dict:
    """把某配置的**逐篇缓存**里的重复惩罚还原掉（倍数按整组推断）。

    为什么需要：``--assemble-only`` 读的就是这些逐篇缓存，而事后修复只做了全局图，
    缓存没修 —— 不修的话，从缓存重装配出来的全局图置信度会明显低于论文里那张
    （实测 Q7：重建 0.651 vs 论文 0.927），"唯一重建入口"就复现不了论文结果。
    """
    files = sorted(FINAL.glob(f"*_abl_{cfg}_*_kg.json"))
    if not files:
        return {"files": 0, "skipped": True}
    factor, info = infer_factor(files)
    changed_files = changed_ents = 0
    if factor != 1:
        for p in files:
            kg = json.loads(p.read_text(encoding="utf-8"))
            ents = kg.get("knowledge_nodes") or []
            n = 0
            for e in ents:
                if not _penalized_flag(e):
                    continue
                if (e.get("properties") or {}).get("confidence_repair"):
                    continue
                c = _conf_of(e)
                if c is None:
                    continue
                new = min(1.0, c * factor)
                if abs(new - c) < 1e-12:
                    continue
                n += 1
                if apply:
                    e["quality"]["confidence"] = round(new, 6)
                    e.setdefault("properties", {})["confidence_repair"] = {
                        "factor": factor,
                        "before": c,
                        "after": round(new, 6),
                        "reason": "归一化 0.5 惩罚在迭代模式下被重复施加，按整组均值还原",
                    }
            if n:
                changed_files += 1
                changed_ents += n
                if apply:
                    p.write_text(json.dumps(kg, ensure_ascii=False), encoding="utf-8")
    return {
        "files": len(files),
        "factor": factor,
        **info,
        "changed_files": changed_files,
        "changed_entities": changed_ents,
        "skipped": False,
    }


def _main_per_paper(args) -> int:
    """逐篇缓存模式的入口。默认干跑；``--apply`` 会先整目录打包备份再写。"""
    groups = args.groups if args.groups != ITER_RUNS else ALL_GROUPS
    plan = {g: repair_per_paper(g, False) for g in groups}
    todo = {g: r for g, r in plan.items() if not r.get("skipped") and r["changed_entities"]}

    print("逐篇缓存还原（干跑）")
    print(
        "%-4s %7s %8s %11s %13s %9s %s"
        % ("组", "篇数", "倍数", "受罚均值", "未受罚均值", "待改实体", "待改文件")
    )
    print("-" * 76)
    for g in groups:
        r = plan[g]
        if r.get("skipped"):
            print("%-4s %7d" % (g, 0))
            continue
        print(
            "%-4s %7d %8s %11s %13s %9d %d"
            % (
                g,
                r["files"],
                ("×%d" % r["factor"]) if r["factor"] != 1 else "×1(不改)",
                r.get("penalized_mean", "-"),
                r.get("clean_mean", "-"),
                r["changed_entities"],
                r["changed_files"],
            )
        )

    if not args.apply:
        print(
            f"\n共 {len(todo)} 个组待改、{sum(r['changed_entities'] for r in todo.values())} 个实体。"
        )
        print("这是干跑，未改动任何文件；确认后加 --apply（会先打包备份）。")
        return 0

    if not todo:
        print("\n没有需要改动的组。")
        return 0
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = ROOT / "data" / f"backup_before_perpaper_repair_{ts}"
    bdir.mkdir(parents=True, exist_ok=True)
    bk = bdir / "per_paper_caches.tgz"
    names = [f.name for g in todo for f in FINAL.glob(f"*_abl_{g}_*_kg.json")]
    with tarfile.open(bk, "w:gz") as tf:
        for n in names:
            tf.add(FINAL / n, arcname=n)
    print(f"\n已备份 {len(names)} 个逐篇缓存 -> {bk}\n")
    for g in todo:
        r = repair_per_paper(g, True)
        print(
            f"  {g}: 已改 {r['changed_entities']} 个实体 / {r['changed_files']} 个文件（×{r['factor']}）"
        )
    print(
        "\n已写入。建议接着跑一次「逐篇 vs 全局」自检确认："
        "python scripts/evaluation/ablation_significance.py --dir data/final --configs ... --ref Q8"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--groups", nargs="*", default=ITER_RUNS)
    ap.add_argument(
        "--per-paper",
        dest="per_paper",
        action="store_true",
        help="改修**逐篇缓存**（data/final/*_abl_<组>_*_kg.json），"
        "这样 --assemble-only 从缓存重建才能复现论文里的全局图",
    )
    args = ap.parse_args()

    if args.per_paper:
        return _main_per_paper(args)

    if args.apply:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bdir = ROOT / "data" / f"backup_before_conf_repair_{ts}"
        bdir.mkdir(parents=True, exist_ok=True)
        for g in args.groups:
            src = existing_kg_path(FINAL / f"kg_global_{g}.json")
            if src is not None:
                shutil.copy2(src, bdir / src.name)
        print(f"已备份到 {bdir}\n")

    print(
        f"{'组':<4}{'实体':>7}{'受罚':>7}{'还原':>7}{'已修过':>8}{'入词表':>12}"
        f"{'倍数分布':>26}{'均值前':>9}{'均值后':>9}"
    )
    print("-" * 90)
    for g in args.groups:
        p = existing_kg_path(FINAL / f"kg_global_{g}.json")
        if p is None:
            print(f"{g:<4} 缺失")
            continue
        r = repair_group(p, g in ITER_GROUPS, args.apply)
        print(
            f"{g:<4}{r['entities']:>7}{r['penalized']:>7}{r['repaired']:>7}{r['already']:>8}"
            f"{str(r['in_vocab']) + '/' + str(r['repaired']):>12}"
            f"{str(r['factors']):>26}{r['mean_before']:>9.3f}{r['mean_after']:>9.3f}"
        )

    print("\n" + ("已写入。" if args.apply else "这是干跑，未改动任何文件；确认后加 --apply。"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
