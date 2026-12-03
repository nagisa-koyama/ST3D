#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 95 (design fixed before any new cell is scored; evaluation only): W->N and P_s->N scored
# on nuScenes val from existing checkpoints. One 1-GPU allocation on a6000_ada / a6000 (item 84's GPU generation), from
# ST3D/tools, on the host. Per pair and seed: X (the x, y, z control, rescored with item 84's config), B (item 72 O^i, raw
# intensity), T (item 72 swap row: the map in training) and C (B + test-time map, beside); then analysis/item95_read.py.
# Output /home/koyama/data/item95/. Run only after scripts/_item95_checks_20261204.sh passed. Do not edit while a job runs it.
#   bash scripts/_item95_eval_20261204.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item95
mkdir -p $OUT
A=cfgs/da-ieee-access
I=cfgs/da-ieee-access-intensity
XT=20261204_item95
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
# pair|epoch|X config|scoring config (B, T)|test-time twin (C)|X 666 X 667|B 666 B 667|T 666 T 667
PLAN=("w2n|7|$A/centerpoint-sourceonly-waymo.yaml|$I/centerpoint-xi-waymo2nuscenes.yaml|$I/centerpoint-xi-waymo2nuscenes-calrings.yaml|31624 31811|37521 37663|37522 37678"
      "p2n|115|$A/centerpoint-sourceonly-pandaset.yaml|$I/centerpoint-xi-pandaspin2nuscenes.yaml|$I/centerpoint-xi-pandaspin2nuscenes-calrings.yaml|26533 32124|37533 37691|37709 37713")
echo "# item 95, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, $(git log -1 --format=%h)" > $OUT/jobs.txt
F=0
ev() {   # label cfg job epoch
  local CK
  CK=$(bash analysis/ckpt_of_job.sh $3 $4) || { echo "no epoch-$4 checkpoint for $3" | tee -a $OUT/jobs.txt >&2; F=$((F+1)); return; }
  echo "$1 $3 $CK $2" | tee -a $OUT/jobs.txt
  echo "=== $1 ($(date '+%F %T'))"
  bash analysis/eval_checkpoint.sh $2 $CK i95_$1 $XT > $OUT/$1.log 2>&1 || F=$((F+1))
}
for p in "${PLAN[@]}"; do
  IFS='|' read -r P EP CX CI CC JX JB JT <<< "$p"
  read -r X6 X7 <<< "$JX"; read -r B6 B7 <<< "$JB"; read -r T6 T7 <<< "$JT"
  ev ${P}_X_s666 $CX $X6 $EP; ev ${P}_X_s667 $CX $X7 $EP
  ev ${P}_B_s666 $CI $B6 $EP; ev ${P}_B_s667 $CI $B7 $EP
  ev ${P}_T_s666 $CI $T6 $EP; ev ${P}_T_s667 $CI $T7 $EP
  ev ${P}_C_s666 $CC $B6 $EP; ev ${P}_C_s667 $CC $B7 $EP
done
echo "=== readings ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage $SIF \
  python3 analysis/item95_read.py $OUT /home/koyama/data/item84/summary.txt $OUT/item95_readings.json > $OUT/item95_read.txt
RD=$?
cat $OUT/item95_read.txt
echo "=== item95 done: step failures $F, readings exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
