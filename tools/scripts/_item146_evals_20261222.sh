#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 146, W->L_40 (the user's choice, 2026-12-22 ~02:45 JST; design fixed in T05 before any
# score): the Waymo oracle O2 (31624 / 31811, epoch 7) scored on Lyft-40 val (O_L40's val block, SHIFT_COOR by rule G), stats
# `none` (as trained) and `target` (full AdaBN on 1,000 strided frames of Lyft-40's TRAIN split, eval-mode view, no labels),
# inside one 1-GPU allocation. Rows, twin and tags from analysis/make_item146_configs.py --rows; the first three rows are the
# procedure checks (O2 s666 on nuScenes, 26.5782; O_L40 s667 on its own Lyft-40 val, 76.6579; O_L40 s666 under AdaBN on
# Lyft-64, 66.6991). Each row resolves its checkpoint from the training job's log
# (analysis/ckpt_of_job.sh), logs its exit status, and the next row runs regardless; exit 1 if any row failed.
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
H="Item 146 (T05 §5 item 146), labelled ANALYSIS, eval-only, nothing trained"
declare -A ST=([none]="with its own BN statistics (as trained)" \
               [target]="after full AdaBN, statistics from 1000 strided frames of the target's TRAIN split in the eval-mode view, no labels")
F=0
row() {  # tag cfg job epoch stats
  echo "=== item146 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4), for the held-out pair W->L_40, ${ST[$5]}; readings fixed in T05 item 146." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
rows=$(python3 analysis/make_item146_configs.py --rows) || { echo "item146: no rows"; exit 2; }
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  row "$tag" "$cfg" "$job" "$epoch" "$stats"
done <<< "$rows"
echo "=== item146 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
