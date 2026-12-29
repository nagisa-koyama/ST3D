#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 123: the evaluation successor of r3 (the LN accumulation detector at 22 / 17), submitted
# `afterany` on it, as item 93's _item93_eval_tacc_20261203.sh for T_acc. Epoch-20 checkpoint of TJOB scored on KITTI val
# (procedure check: within 0.05 of the row's in-run value) and on Waymo val through the 22 / 17 LN twin.
# Output /home/koyama/data/item123/r3_{K,W}.log. Do not edit while a job runs it.
#   bash scripts/_item123_eval_r3_20261213.sh TJOB
set -u
cd /home/koyama/code/ST3D/tools
J=${1:?usage: _item123_eval_r3_20261213.sh TJOB}
OUT=/home/koyama/data/item123
D=cfgs/da-ieee-access-analysis/item123
XT=20261213_item123
mkdir -p $OUT
CK=$(bash analysis/ckpt_of_job.sh $J 20) || { echo "no epoch-20 checkpoint for $J" >&2; exit 1; }
F=0
echo "=== K: $J $CK ($(date '+%F %T'))"
bash analysis/eval_checkpoint.sh $D/centerpoint-item123-t-accum-procdepth-nuscenes2kitti.yaml $CK i123_r3_K $XT > $OUT/r3_K.log 2>&1 || F=$((F+1))
echo "=== W: $J $CK ($(date '+%F %T'))"
bash analysis/eval_checkpoint.sh $D/centerpoint-item123-t-accum-procdepth-nuscenes2waymo.yaml $CK i123_r3_W $XT > $OUT/r3_W.log 2>&1 || F=$((F+1))
echo "=== item123 r3 evaluations done: step failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
