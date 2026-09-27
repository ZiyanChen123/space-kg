#!/bin/bash
# 补跑失败论文并自动合并进全局 KG
# 用法: ~/rerun_failed.sh           # 处理所有有失败的组
#       ~/rerun_failed.sh P1 P2     # 只处理指定组
#
# 注意：合并走 scripts/merge_paper_into_global.py，与 pipeline.merge_paper_to_global
# 是**同一份实现**。旧版本把合并逻辑内联复制在 bash 里，那份副本只并 source_files、
# 不并分块索引，会让补跑过的论文来源配对损坏。

cd ~/space_kg
source ~/miniconda3/etc/profile.d/conda.sh
conda activate langgraph_env

GROUPS="${@:-P1 P2 P3 P4 Q2 Q3 Q4 Q5 Q6 Q7 Q8}"

declare -A MODES=(
  [P1]="--direct --no-conflict --no-dedup --no-summarizer --no-annotator"
  [P2]="--direct --no-conflict --no-dedup --no-annotator"
  [P3]="--direct --no-conflict --no-dedup --no-summarizer"
  [P4]="--direct --no-conflict --no-dedup"
  [Q1]="--direct --no-conflict --no-dedup"
  [Q2]="--direct --no-dedup"
  [Q3]="--direct --no-conflict"
  [Q4]="--direct"
  [Q5]="--iterative --no-conflict --no-dedup"
  [Q6]="--iterative --no-dedup"
  [Q7]="--iterative --no-conflict"
  [Q8]="--iterative"
)

for g in $GROUPS; do
  summary="output/abl_${g}/batch_summary.json"
  [ ! -f "$summary" ] && { echo "[$g] 无 summary，跳过"; continue; }

  fails=$(python3 -c "
import json
d = json.load(open('$summary'))
for p in d.get('failed_papers', []):
    print(p['file'])
")

  [ -z "$fails" ] && { echo "[$g] 无失败论文"; continue; }

  n=$(echo "$fails" | wc -l | tr -d ' ')
  echo "[$g] 有 $n 篇失败论文，开始补跑"
  mode="${MODES[$g]}"

  for file in $fails; do
    echo "  → $file"
    # 补跑必须使用与整组一致的后缀，否则会生成一套新的分块/摘要缓存，
    # 与全局 KG 记录的 metadata.cache_suffix 不一致，原文回溯会指向别的缓存。
    python pipeline.py --direct --force \
        -i "data/raw/md/$file" \
        -o "output/abl_${g}/${file%.md}_result.json" \
        $mode 2>&1 | tail -2

    python scripts/merge_paper_into_global.py \
        --global-kg "data/final/kg_global_${g}.json" \
        --paper-result "output/abl_${g}/${file%.md}_result.json"
  done
done

echo "补跑完成"
echo "提示：补跑改变了全局 KG，建议重跑一次全局去重以统一来源字段与 metadata："
echo "  python pipeline.py --dedup --kg-global-path data/final/kg_global_<组>.json"
