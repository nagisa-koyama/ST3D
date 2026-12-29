#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 146 PART 2, W->L_40: the four trained rows (lattice thinning to Lyft-40's lattice and its
# equal-density control, seeds 666 / 667, epoch 7) scored on Lyft-40 val with the twin (O_L40's val block, SHIFT_COOR by rule
# G, the block that scored O2's R2 rows), stats `none` (as trained) and `target` (full AdaBN on 1,000 strided frames of
# Lyft-40's TRAIN split, eval-mode view, no labels), inside one 1-GPU allocation. Rows from
# analysis/make_item146_configs.py --rows2; the first three rows are part 1's procedure checks (each within 0.05 of its
# a6000 reference, or nothing is read). Each row resolves its checkpoint from the training job's log
# (analysis/ckpt_of_job.sh), logs its exit status, and the next row runs regardless; exit 1 if any row failed.
#   bash scripts/_item146_part2_evals_20261222.sh <lattice s666> <lattice s667> <eq s666> <eq s667>
# Do not edit while a job runs it. The lattice row is a method row (rule M5); the control is ANALYSIS; labels score only.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -eq 4 ] || { echo "usage: $0 <lattice s666> <lattice s667> <eq s666> <eq s667>"; exit 2; }
H="Item 146 part 2 (T05 §5 item 146), eval-only"
declare -A ST=([none]="with its own BN statistics (as trained)" \
               [target]="after full AdaBN, statistics from 1000 strided frames of the target's TRAIN split in the eval-mode view, no labels")
F=0
row() {  # tag cfg job epoch stats
  echo "=== item146p2 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4), W->L_40 on Lyft-40 val, ${ST[$5]}; readings fixed in T05 item 146." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
rows=$(python3 analysis/make_item146_configs.py --rows2 "$1" "$2" "$3" "$4") || { echo "item146p2: no rows"; exit 2; }
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  row "$tag" "$cfg" "$job" "$epoch" "$stats"
done <<< "$rows"
echo "=== item146p2 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
