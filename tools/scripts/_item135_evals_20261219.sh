#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 135 (design fixed in T05 before any score): the Lyft oracles O_L40 (31978 / 32128) and
# O_L64 (31976 / 32126), epoch 30, scored on other targets, stats `none` (as trained) and `target` (full AdaBN on 1,000
# strided frames of the target's TRAIN split, eval-mode view, no labels), inside one 1-GPU allocation. Rows, twins and tags
# from analysis/make_item135_configs.py --rows; the first three rows are the procedure checks (O_L40 s667 / O_L64 s666 on their own
# val against their logged 76.6579 / 62.3439, Lyft-40 P 30312 on nuScenes against its logged 31.1454).
# Each row resolves its checkpoint from the training job's log (analysis/ckpt_of_job.sh), logs its exit status, and the next
# row runs regardless; exit 1 if any row failed. Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
H="Item 135 (T05 §5 item 135), labelled ANALYSIS, eval-only, nothing trained"
declare -A ST=([none]="with its own BN statistics (as trained)" \
               [target]="after full AdaBN, statistics from 1000 strided frames of the same target's TRAIN split in the eval-mode view, no labels")
F=0
row() {  # tag cfg job epoch stats
  echo "=== item135 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4), a Lyft oracle on another target for Fig. 3, ${ST[$5]}; d = AdaBN - as trained by seed, readings fixed in T05 item 135." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
rows=$(python3 analysis/make_item135_configs.py --rows) || { echo "item135: no rows"; exit 2; }
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  row "$tag" "$cfg" "$job" "$epoch" "$stats"
done <<< "$rows"
echo "=== item135 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
