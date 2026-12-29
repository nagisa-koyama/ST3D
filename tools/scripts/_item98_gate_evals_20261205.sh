#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 98, phase 1 (c) gate: the x4 Waymo oracle (training job $1, seed 666) scored on Waymo val
# at epoch 7, TWICE (IA-SSD's budget step samples and pads at random), with cfgs/da-ieee-access-analysis/item98/
# iassd-x4-pb-evalonly-on-waymo.yaml (rule PB's eval budget 180,224). Tags i98_W_O_x4_s666_<job>_r<1|2>, extra tag
# 20261205_i98. Then analysis/item98_gate_read.py reads the gate (60.92 / 46.77, 20261011_07 §3).
# Usage (from ST3D/tools, inside a 1-GPU allocation):  bash scripts/_item98_gate_evals_20261205.sh <train job>
# SEED=667 (item 120; default 666) names the training seed in the tags and the note.
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
SEED=${SEED:-666}
cd /home/koyama/code/ST3D/tools
J=${1:?usage: _item98_gate_evals_20261205.sh <train job>}
CFG=cfgs/da-ieee-access-analysis/item98/iassd-x4-pb-evalonly-on-waymo.yaml
C=$(bash analysis/ckpt_of_job.sh "$J" 7) || { echo "item98: no epoch-7 checkpoint for $J" >&2; exit 1; }
F=0
for r in 1 2; do
  tag=i98_W_O_x4_s${SEED}_${J}_r$r
  echo "=== item98 $tag (train job $J, epoch 7, $C) ($(date '+%F %T')) ==="
  WANDB_NOTES="Item 98 phase 1 gate (T05 §5 item 98), ANALYSIS, eval only: the x4 IA-SSD Waymo oracle $J (seed $SEED, 2 x 3 sync BN, rule PB 180,224) scored on Waymo val, scoring $r of 2; bar 60.92 / 46.77." \
    bash analysis/eval_checkpoint.sh "$CFG" "$C" "$tag" 20261205_i98 < /dev/null
  s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
done
echo "=== item98 gate evals done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
