#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93: the evaluation successor of the LN accumulation teacher T_acc, submitted `afterany`
# on it. One 1-GPU allocation, from ST3D/tools, on the host. Epoch-20 checkpoint of TJOB scored on KITTI val (the procedure
# check: it must reproduce the row's in-run value within 0.05) and on Waymo val through the N->W twin (T_acc's N->W value).
# Output /home/koyama/data/item93/tacc_{K,W}.log. Do not edit while a job runs it.
#   bash scripts/_item93_eval_tacc_20261203.sh TJOB
set -u
cd /home/koyama/code/ST3D/tools
J=${1:?usage: _item93_eval_tacc_20261203.sh TJOB}
OUT=/home/koyama/data/item93
D=cfgs/da-ieee-access-analysis/item93
XT=20261203_item93
mkdir -p $OUT
CK=$(bash analysis/ckpt_of_job.sh $J 20) || { echo "no epoch-20 checkpoint for $J" >&2; exit 1; }
F=0
echo "=== K: $J $CK ($(date '+%F %T'))"
bash analysis/eval_checkpoint.sh $D/centerpoint-item93-t-accum-nuscenes2kitti.yaml $CK i93_tacc_K $XT > $OUT/tacc_K.log 2>&1 || F=$((F+1))
echo "=== W: $J $CK ($(date '+%F %T'))"
bash analysis/eval_checkpoint.sh $D/centerpoint-item93-t-accum-nuscenes2waymo.yaml $CK i93_tacc_W $XT > $OUT/tacc_W.log 2>&1 || F=$((F+1))
echo "=== item93 T_acc evaluations done: step failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
