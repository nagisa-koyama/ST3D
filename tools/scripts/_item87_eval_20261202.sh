#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 87 (design fixed before any number): the evaluation successor of one with-intensity row,
# submitted `afterany` on it. One 1-GPU allocation on a6000_ada / a6000, from ST3D/tools, on the host. Epoch-20 checkpoint of
# JOB: KITTI rescores raw (B, procedure check), per-ring map (C, the method) and pooled map (G, analysis); for seed 666 also
# 27468 x,y,z (X, procedure check). Then analysis/item87_read.py with every row recorded in /home/koyama/data/item87/row_s*.
# Do not edit while a job runs it.
#   bash scripts/_item87_eval_20261202.sh SEED JOB
set -u
cd /home/koyama/code/ST3D/tools
S=${1:?usage: _item87_eval_20261202.sh SEED JOB}; J=${2:?usage: _item87_eval_20261202.sh SEED JOB}
OUT=/home/koyama/data/item87
mkdir -p $OUT
I=cfgs/da-ieee-access-intensity/centerpoint-xi-accum-legaldepth-nuscenes2kitti
XT=20261202_item87
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
F=0
if [ "$S" = 666 ]; then
  CX=$(bash analysis/ckpt_of_job.sh 27468 20) || { echo "no epoch-20 checkpoint for 27468" >&2; F=$((F+1)); }
  [ -n "${CX:-}" ] && { echo "=== X_s666: 27468 $CX ($(date '+%F %T'))"
    bash analysis/eval_checkpoint.sh cfgs/da-ieee-access/centerpoint-accum-legaldepth-nuscenes2kitti.yaml $CX i87_X_s666 $XT > $OUT/X_s666.log 2>&1 || F=$((F+1)); }
fi
CK=$(bash analysis/ckpt_of_job.sh $J 20) || { echo "no epoch-20 checkpoint for $J" >&2; exit 1; }
for a in "B .yaml" "C -calrings.yaml" "G -calglobal.yaml"; do
  set -- $a
  echo "=== $1_s$S: $J $CK ($(date '+%F %T'))"
  bash analysis/eval_checkpoint.sh $I$2 $CK i87_$1_s$S $XT > $OUT/$1_s$S.log 2>&1 || F=$((F+1))
done
N6=$(cat $OUT/row_s666 2>/dev/null || echo -); N7=$(cat $OUT/row_s667 2>/dev/null || echo -)
echo "=== readings, rows $N6 / $N7 ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage $SIF \
  python3 analysis/item87_read.py $OUT $N6 $N7 $OUT/item87_readings.json > $OUT/item87_read.txt
RD=$?
cat $OUT/item87_read.txt
echo "=== item87 seed $S done: step failures $F, readings exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ]
