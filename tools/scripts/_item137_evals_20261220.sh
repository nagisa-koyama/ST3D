#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 137 A and B (design fixed in T05 2026-12-20 02:02 JST, before any new score): the Lyft
# method rows that already exist, scored on nuScenes val at rule G, as trained (stats `none`), epoch 30, inside one 1-GPU
# allocation: L_40->N lattice P (30312 / 30363) and equal-density L_L40 (32273 / 32274) at 1.98 (height sensitivity; both were
# scored in-run at 1.75), L_64->N lattice P_L64 (39935 / 39939) and equal-density L_L64 (39937 / 39941) at 2.10.
# Rows, twins and tags from analysis/make_item137_configs.py --rows; the first three rows are the procedure checks (P 30312 and
# L_L40 32273 through their own configs against their logged 31.1454 / 28.6154, P_L64 39935 on Lyft-64 val against 32.6834).
# Each row resolves its checkpoint from the training job's log (analysis/ckpt_of_job.sh), logs its exit status, and the next
# row runs regardless; exit 1 if any row failed. Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
H="Item 137 (T05 §5 item 137), labelled ANALYSIS, eval-only, nothing trained"
F=0
row() {  # tag cfg job epoch stats
  echo "=== item137 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4), an existing Lyft method row scored on nuScenes for Fig. 3, with its own BN statistics (as trained); readings fixed in T05 item 137." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
rows=$(python3 analysis/make_item137_configs.py --rows) || { echo "item137: no rows"; exit 2; }
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  row "$tag" "$cfg" "$job" "$epoch" "$stats"
done <<< "$rows"
echo "=== item137 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
