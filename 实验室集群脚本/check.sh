#!/bin/bash
# check.sh — 唯一的进度查看脚本（用法: ~/check.sh）
#
# 进度只看两个数字，都写进 kg_global_<组>.json 的邻居文件里：
#   * 单篇 KG 缓存 data/final/*_<后缀>_kg.json  = 真正跑完的论文（只增不减）
#   * 全局 KG 覆盖篇数                          = 已并入全局图谱的论文
# 不要看 output/abl_<组>/*_result.json 的个数：命中单篇 KG 缓存时
# run_pipeline 直接 return、不写 result.json，那个数字会永远停在旧值。
#
# 耗时取自**单篇 KG 里的** statistics.processing_time_seconds —— 那是每篇论文
# 真正花掉的流水线时间，逐篇相加就是这一组的净计算量（不含排队/跳过/空闲）。
HR="────────────────────────────────────────────────────────"
A_GROUPS="P1 P3 Q3 Q5 Q7"
B_GROUPS="P2 P4 Q1 Q2 Q4 Q6 Q8"
ALL_GROUPS="P1 P2 P3 P4 Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8"

check_group() {
    local title="$1" log="$2" groups="$3"
    echo ""
    echo "$HR"
    echo "  $title"
    echo "$HR"
    tail -3 "$log" 2>/dev/null || echo "  (无日志)"
    echo ""
    echo "  当前论文："
    for g in $groups; do
        f=~/ablation_logs/$g.log
        [ -f "$f" ] || continue
        # 用最后一个 START/DONE 标记判断这组是否已收工：只看 "有没有 DONE"
        # 会把"上一轮跑完、这一轮重跑"误判成已完成。
        LAST=$(grep -E "^===== \[$g\] (START|DONE)" "$log" 2>/dev/null | tail -1)
        case "$LAST" in
            *DONE*)
                echo "    [$g] ✅ 已完成"
                continue
                ;;
        esac
        # 只取 "[N/100] 文件名" 那一段：旧日志里 tqdm 的进度条和日志行
        # 粘在同一行（\r 在文件里不会擦除），直接打印会带出一堆乱码。
        L=$(grep -E "\[[0-9]+/100\]" "$f" 2>/dev/null | tail -1 \
            | sed 's/.*\[\([0-9]\+\)\/\([0-9]\+\)\]/[\1\/\2]/')
        if [ -n "$L" ]; then
            echo "    [$g] $L"
        else
            echo "    [$g] (还没有已完成的论文)"
        fi
    done
    echo ""
    echo "  各组失败 chunk 数："
    for g in $groups; do
        f=~/ablation_logs/$g.log
        if [ -f "$f" ]; then
            CNT=$(grep -c "failed after" "$f" 2>/dev/null)
            if [ "$CNT" -gt 0 ]; then
                echo "    $g: $CNT  ⚠"
            else
                echo "    $g: 0"
            fi
        fi
    done
}

check_group "A 组（GPU 0, 端口 11434）" ~/ablation_a.log "$A_GROUPS"
check_group "B 组（GPU 1, 端口 11435）" ~/ablation_b.log "$B_GROUPS"

echo ""
echo "$HR"
echo "  GPU"
echo "$HR"
ssh gpu01 "nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader" 2>/dev/null
ssh gpu01 "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader" 2>/dev/null | head -5

echo ""
echo "$HR"
echo "  进程与磁盘"
echo "$HR"
echo "  A 主脚本（应1）：    $(pgrep -cf run_ablation_a)"
echo "  B 主脚本（应1）：    $(pgrep -cf run_ablation_b)"
echo "  pipeline（应2）：    $(pgrep -cf 'pipeline.py')"
df -h ~ | tail -1

echo ""
echo "$HR"
echo "  进度（只信这两列）"
echo "$HR"
cd ~/space_kg || exit 1
python3 - <<'PY'
import glob, json, os
from pathlib import Path

# 缓存后缀语法: {输出目录名}_{direct|agent}[_nosum][_noann][_nocr][_noconf][_nodedup]
MODES = {
    "P1": "abl_P1_direct_nosum_noann_noconf_nodedup",
    "P2": "abl_P2_direct_noann_noconf_nodedup",
    "P3": "abl_P3_direct_nosum_noconf_nodedup",
    "P4": "abl_P4_direct_noconf_nodedup",
    "Q1": "abl_Q1_direct_noconf_nodedup",
    "Q2": "abl_Q2_direct_nodedup",
    "Q3": "abl_Q3_direct_noconf",
    "Q4": "abl_Q4_direct",
    "Q5": "abl_Q5_agent_noconf_nodedup",
    "Q6": "abl_Q6_agent_nodedup",
    "Q7": "abl_Q7_agent_noconf",
    "Q8": "abl_Q8_agent",
}


def sources(item):
    out = set()
    sf = item.get("source_files")
    if isinstance(sf, list):
        for e in sf:
            f = e.get("file") if isinstance(e, dict) else e
            if f:
                out.add(str(f))
    for e in (item.get("provenance") or []):
        if isinstance(e, dict) and e.get("source_file"):
            out.add(str(e["source_file"]))
    if item.get("source_file"):
        out.add(str(item["source_file"]))
    return out


print(f"  {'组':<4}{'单篇KG(已完成)':<16}{'全局KG覆盖':<12}{'大小':<8}最后更新")
for g, sfx in MODES.items():
    done = len(glob.glob(f"data/final/*_{sfx}_kg.json"))
    f = Path(f"data/final/kg_global_{g}.json")
    cov, size, when = "-", "-", "(未开始)"
    if f.exists():
        size = f"{f.stat().st_size / 1024 / 1024:.1f}M"
        import datetime
        when = datetime.datetime.fromtimestamp(f.stat().st_mtime).strftime("%m-%d %H:%M")
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            files = set()
            for b in ("knowledge_nodes", "binary_relations", "hyperedges"):
                for it in d.get(b) or []:
                    files |= sources(it)
            cov = str(len(files))
        except Exception:
            cov = "?"
    if done or cov != "-":
        print(f"  {g:<4}{done:<16}{cov:<12}{size:<8}{when}")
PY

echo ""
echo "$HR"
echo "  论文耗时（单篇 statistics.processing_time_seconds 逐篇相加）"
echo "$HR"
python3 - <<'PY'
import datetime
import glob
import json
import re
from pathlib import Path

HOME = Path.home()
MODES = {
    "P1": "abl_P1_direct_nosum_noann_noconf_nodedup",
    "P2": "abl_P2_direct_noann_noconf_nodedup",
    "P3": "abl_P3_direct_nosum_noconf_nodedup",
    "P4": "abl_P4_direct_noconf_nodedup",
    "Q1": "abl_Q1_direct_noconf_nodedup",
    "Q2": "abl_Q2_direct_nodedup",
    "Q3": "abl_Q3_direct_noconf",
    "Q4": "abl_Q4_direct",
    "Q5": "abl_Q5_agent_noconf_nodedup",
    "Q6": "abl_Q6_agent_nodedup",
    "Q7": "abl_Q7_agent_noconf",
    "Q8": "abl_Q8_agent",
}
LOG_OF = {}
for _g in "P1 P3 Q3 Q5 Q7".split():
    LOG_OF[_g] = HOME / "ablation_a.log"
for _g in "P2 P4 Q1 Q2 Q4 Q6 Q8".split():
    LOG_OF[_g] = HOME / "ablation_b.log"
TARGET = 100

# 只抓这一个字段，不做 json.load：97 个文件全解析要好几秒，正则 0.2s。
# 已确认每个文件里 processing_time_seconds 只出现一次。
TIME_RE = re.compile(r'"processing_time_seconds"\s*:\s*([0-9.eE+-]+)')
TOKEN_RE = re.compile(r'"tokens"\s*:\s*\{[^}]*?"total"\s*:\s*(\d+)')
MARK_RE = re.compile(r"^===== \[(\w+)\] (START|DONE rc=(\d+)) (.+?) =====\s*$")


def hms(seconds):
    s = int(max(0.0, seconds))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d:
        return f"{d}d{h:02d}h{m:02d}m"
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def parse_ts(text):
    # "Mon Sep 21 14:20:28 CST 2026"：%Z 对 CST 不一定认，去掉时区再解析
    parts = text.split()
    if len(parts) == 6:
        text = " ".join(parts[:4] + [parts[5]])
    try:
        return datetime.datetime.strptime(text, "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return None


# ---- 墙钟：取最后一次 START，以及它之后的 DONE ----
marks = {}
for path in set(LOG_OF.values()):
    if not path.exists():
        continue
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = MARK_RE.match(line)
        if not m:
            continue
        g, kind, rc, ts = m.group(1), m.group(2), m.group(3), m.group(4)
        st = parse_ts(ts)
        if st is None:
            continue
        rec = marks.setdefault(g, {"start": None, "done": None, "rc": None})
        if kind == "START":
            rec["start"] = st          # 覆盖：重启时以最后一次 START 为准
            rec["done"] = None
        else:
            rec["done"] = st
            rec["rc"] = int(rc) if rc else None

now = datetime.datetime.now()

print(f"  {'组':<4}{'已计/目标':<12}{'单篇累计':<12}{'平均/篇':<11}"
      f"{'中位/篇':<11}{'最长':<9}{'墙钟':<14}状态")
rows = []
for g, sfx in MODES.items():
    files = glob.glob(f"data/final/*_{sfx}_kg.json")
    times, tokens = [], 0
    for fp in files:
        try:
            text = Path(fp).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = TIME_RE.search(text)
        if m:
            try:
                times.append(float(m.group(1)))
            except ValueError:
                pass
        tokens += sum(int(x) for x in TOKEN_RE.findall(text))
    if not times and g not in marks:
        continue

    n = len(times)
    total = sum(times)
    mean = total / n if n else 0.0
    srt = sorted(times)
    median = srt[n // 2] if n else 0.0
    longest = srt[-1] if n else 0.0

    rec = marks.get(g, {})
    wall, state = "", ""
    if rec.get("start"):
        end = rec.get("done") or now
        wall = hms((end - rec["start"]).total_seconds())
        if rec.get("done"):
            state = f"✅ rc={rec.get('rc')}"
        else:
            left = max(0, TARGET - n)
            eta = mean * left
            state = f"⏳ 运行中，剩 {left} 篇 ≈ {hms(eta)}" if n else "⏳ 运行中"
    else:
        wall, state = "-", "(无 START 标记)"

    rows.append((g, n, total, mean, median, longest, wall, state, tokens))
    print(f"  {g:<4}{f'{n}/{TARGET}':<12}{hms(total):<12}{f'{mean/60:.1f}min':<11}"
          f"{f'{median/60:.1f}min':<11}{hms(longest):<9}{wall:<14}{state}")

if rows:
    tn = sum(r[1] for r in rows)
    tt = sum(r[2] for r in rows)
    print()
    print(f"  合计：{tn} 篇已计，单篇累计 {hms(tt)}"
          + (f"，平均 {tt/tn/60:.1f} min/篇" if tn else ""))
    toks = sum(r[8] for r in rows)
    if toks:
        print(f"  token：{toks:,}")
    else:
        print("  token：未采集（所有单篇 KG 里的 tokens 都是 0 —— "
              "客户端没有把 usage 回传，不是没消耗）")
PY

echo ""
echo "$HR"
echo "  错误日志"
echo "$HR"
HAS_ERR=0
for g in $ALL_GROUPS; do
    f=~/ablation_logs/$g.log
    if [ -f "$f" ]; then
        ERRS=$(grep -E " (ERR|CRT) |Traceback|FAILED:" "$f" 2>/dev/null | tail -3)
        if [ -n "$ERRS" ]; then
            HAS_ERR=1
            echo ""
            echo "  ── $g ──"
            echo "$ERRS" | sed 's/^/    /'
        fi
    fi
done
if [ "$HAS_ERR" -eq 0 ]; then
    echo "  ✅ 无 ERR/CRT 级别日志"
fi
echo ""
