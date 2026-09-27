#!/bin/bash
cd ~/space_kg
source ~/miniconda3/etc/profile.d/conda.sh
conda activate langgraph_env

SUBSET=config/subset100.txt
LOGDIR=~/ablation_logs
mkdir -p $LOGDIR

run_one() {
  local NAME=$1
  local MODE=$2
  shift 2
  echo "===== [$NAME] START $(date) =====" | tee -a ~/ablation_a.log
  python pipeline.py --batch \
      -i data/raw/md/ --file-list $SUBSET \
      -o "output/abl_${NAME}/" \
      $MODE "$@" \
      --timeout 14400 \
      --kg-global-path "data/final/kg_global_${NAME}.json" \
      > $LOGDIR/$NAME.log 2>&1
  echo "===== [$NAME] DONE rc=$? $(date) =====" | tee -a ~/ablation_a.log
}

run_one P1 --direct --no-conflict --no-dedup --no-summarizer --no-annotator
run_one P3 --direct --no-conflict --no-dedup --no-summarizer
run_one Q3 --direct --no-conflict
run_one Q5 --iterative --no-conflict --no-dedup
run_one Q7 --iterative --no-conflict

echo "===== A BATCH DONE $(date) =====" | tee -a ~/ablation_a.log
