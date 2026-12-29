#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 85 (design fixed before any number): the evaluation successor of the 10-sweep seed-667
# row, submitted `afterany` on it. One 1-GPU allocation on a6000_ada / a6000, from ST3D/tools, on the host. Epoch-20
# checkpoints of 26966 (s666) and NEWJOB (s667): KITTI rescores (procedure checks) and Waymo val as 27182; then
# analysis/item85_read.py. Output /home/koyama/data/item85/. Do not edit while a job runs it.
#   bash scripts/_item85_eval_20261202.sh NEWJOB
set -u
cd /home/koyama/code/ST3D/tools
J=${1:?usage: _item85_eval_20261202.sh NEWJOB}
OUT=/home/koyama/data/item85
mkdir -p $OUT
A=cfgs/da-ieee-access
XT=20261202_item85
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
F=0
for s in "666 26966" "667 $J"; do
  set -- $s; S=$1; JJ=$2
  CK=$(bash analysis/ckpt_of_job.sh $JJ 20) || { echo "no epoch-20 checkpoint for $JJ" >&2; F=$((F+1)); continue; }
  echo "=== K_s$S: $JJ $CK ($(date '+%F %T'))"
  bash analysis/eval_checkpoint.sh $A/centerpoint-accum10-nocomp-nuscenes2kitti.yaml $CK i85_K_s$S $XT > $OUT/K_s$S.log 2>&1 || F=$((F+1))
  echo "=== W_s$S: $JJ ($(date '+%F %T'))"
  bash analysis/eval_checkpoint.sh $A/centerpoint-accum10-nocomp-nuscenes2waymo.yaml $CK i85_W_s$S $XT > $OUT/W_s$S.log 2>&1 || F=$((F+1))
done
echo "=== readings ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage $SIF \
  python3 analysis/item85_read.py $OUT $J $OUT/item85_readings.json > $OUT/item85_read.txt
RD=$?
cat $OUT/item85_read.txt
echo "=== item85 done: step failures $F, readings exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
