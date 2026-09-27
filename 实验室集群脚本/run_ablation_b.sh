#!/bin/bash
cd ~/space_kg
source ~/miniconda3/etc/profile.d/conda.sh
conda activate langgraph_env

# 关键：走 GPU 1 上的 Ollama
export LOCAL_BASE_URL="http://gpu01:11435/v1"

SUBSET=config/subset100.txt
LOGDIR=~/ablation_logs
mkdir -p $LOGDIR

run_one() {
  local NAME=$1
  local MODE=$2
  shift 2
  echo "===== [$NAME] START $(date) =====" | tee -a ~/ablation_b.log
  python pipeline.py --batch \
      -i data/raw/md/ --file-list $SUBSET \
      -o "output/abl_${NAME}/" \
      $MODE "$@" \
      --timeout 14400 \
      --kg-global-path "data/final/kg_global_${NAME}.json" \
      > $LOGDIR/$NAME.log 2>&1
  echo "===== [$NAME] DONE rc=$? $(date) =====" | tee -a ~/ablation_b.log
}

run_one P2 --direct --no-conflict --no-dedup --no-annotator
run_one P4 --direct --no-conflict --no-dedup

# Q1 与 P4 配置相同，直接复制
if [ -f "data/final/kg_global_P4.json" ] && [ ! -f "data/final/kg_global_Q1.json" ]; then
  cp data/final/kg_global_P4.json data/final/kg_global_Q1.json
  echo "===== [Q1] COPIED from P4 $(date) =====" | tee -a ~/ablation_b.log
fi

run_one Q2 --direct --no-dedup
run_one Q4 --direct
run_one Q6 --iterative --no-dedup
run_one Q8 --iterative

echo "===== B BATCH DONE $(date) =====" | tee -a ~/ablation_b.log
