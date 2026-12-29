#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 136 (design fixed in T05 before any score): the Waymo oracle O2 (31624 / 31811, 2 GPUs x 3,
# epoch 7) scored on KITTI and Lyft-64 val, stats `none` (as trained) and `target` (full AdaBN on 1,000 strided frames of the
# target's TRAIN split, eval-mode view, no labels), inside one 1-GPU allocation. Rows, twins and tags from
# analysis/make_item136_configs.py --rows; the first three rows are the procedure checks (31624 on nuScenes, item 84's 26.5782;
# 25743 under AdaBN on KITTI, item 39 B1's 65.2630; O_L64 s666 on its own val, 62.3439).
# Each row resolves its checkpoint from the training job's log (analysis/ckpt_of_job.sh), logs its exit status, and the next
# row runs regardless; exit 1 if any row failed. Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
H="Item 136 (T05 §5 item 136), labelled ANALYSIS, eval-only, nothing trained"
declare -A ST=([none]="with its own BN statistics (as trained)" \
               [target]="after full AdaBN, statistics from 1000 strided frames of the same target's TRAIN split in the eval-mode view, no labels")
F=0
row() {  # tag cfg job epoch stats
  echo "=== item136 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4), the Waymo oracle on another target for Fig. 3 (dense -> dense), ${ST[$5]}; d = AdaBN - as trained by seed, readings fixed in T05 item 136." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
rows=$(python3 analysis/make_item136_configs.py --rows) || { echo "item136: no rows"; exit 2; }
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  row "$tag" "$cfg" "$job" "$epoch" "$stats"
done <<< "$rows"
echo "=== item136 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
