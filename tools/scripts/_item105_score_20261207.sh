#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 105 (N->K at the rule's depths 22 / 17): KITTI val scoring of one A4 stage-1 teacher, plus the
# procedure check, in one 1-GPU allocation.
#   1. the teacher (29354 seed 666, or 38469 seed 667) at <epoch>, scored with cfgs/da-ieee-access/centerpoint-accum-procdepth-
#      nuscenes2kitti.yaml (27468's file at MAX_SWEEPS 22 / 17; the source depth does not enter a KITTI-val evaluation);
#   2. procedure check: 27468 epoch 20 re-scored with its own config. It must read Car BEV AP_R40 moderate within 0.05 of its
#      in-run 73.7015 (3D 46.8175; W&B o3l96a3p, log_train_20261006-004147.txt). Earlier rescores read 73.7006 / 73.7076.
# Checkpoints resolved at run time from the jobs' logs (analysis/ckpt_of_job.sh). Output under
# output/da-ieee-access/<cfg>/20261207_item105/eval/epoch_<N>/val/<eval_tag>/. Each test.py run makes its own W&B run.
#   bash scripts/_item105_score_20261207.sh <teacher job> <epoch> <s666|s667>      (from ST3D/tools, inside a 1-GPU allocation)
# Exit non-zero if a checkpoint is missing or either scoring fails. Do not edit while a job runs it.
set -u
J=${1:?usage: _item105_score_20261207.sh <teacher job> <epoch> <seed tag>}; EP=${2:?epoch}; T=${3:?seed tag}
cd /home/koyama/code/ST3D/tools
NEW=cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml
OLD=cfgs/da-ieee-access/centerpoint-accum-legaldepth-nuscenes2kitti.yaml
X=20261207_item105
FAIL=0
echo "=== item 105 scoring: teacher job $J epoch $EP ($T); live HEAD $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
CK=$(bash analysis/ckpt_of_job.sh "$J" "$EP") || { echo "no epoch-$EP checkpoint for job $J" >&2; exit 2; }
CK0=$(bash analysis/ckpt_of_job.sh 27468 20) || { echo "no epoch-20 checkpoint for job 27468" >&2; exit 2; }
echo "teacher checkpoint: $CK"
WANDB_NOTES="Item 105 (experiments_md 20261003_05 §5): A4 stage-1 teacher, job $J ($T) epoch $EP, scored on KITTI val with centerpoint-accum-procdepth-nuscenes2kitti.yaml (27468's file at Boston 22 / Singapore 17). Teacher of the item 105 N->K students; read beside 27468 / 27804 (73.19 two-seed mean)." \
  bash analysis/eval_checkpoint.sh "$NEW" "$CK" "item105_teacher_${J}_ep${EP}" "$X"
rc=$?; echo "scoring $J ep$EP exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
WANDB_NOTES="Item 105 procedure check (experiments_md 20261003_05 §5): 27468 epoch 20 re-scored on KITTI val with its own config at HEAD in the same allocation as job $J's scoring; must read Car BEV R40 moderate within 0.05 of 73.7015." \
  bash analysis/eval_checkpoint.sh "$OLD" "$CK0" "item105_check27468_ep20_${T}" "$X"
rc=$?; echo "procedure check exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== Car AP_R40 at 0.70 (easy, moderate, hard) ==="
for d in ../output/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti/$X/eval/epoch_$EP/val/item105_teacher_${J}_ep${EP} \
         ../output/da-ieee-access/centerpoint-accum-legaldepth-nuscenes2kitti/$X/eval/epoch_20/val/item105_check27468_ep20_${T}; do
  f=$(ls -t $d/log_eval_*.txt 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "$d: no log"; continue; }
  echo "$f"
  /usr/bin/grep -A3 "^Car AP_R40@0.70, 0.70, 0.70" "$f" | /usr/bin/grep "bev\|3d"
done
echo "=== item 105 scoring done: $FAIL failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
