#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 149: one student's epoch-30 checkpoint as trained (`none`, the procedure check against its
# in-run value) and under test-time full AdaBN (`target`: plain BN re-estimated on 1,000 strided nuScenes TRAIN frames, MIX 1),
# as the teacher's 39989. 1 GPU. Usage: bash scripts/_item149_adabn_20261222.sh <student job> <seed>. Do not edit while a job
# runs it.
set -u
cd /home/koyama/code/ST3D/tools
J=${1:?student job}; S=${2:?seed}
CFG=cfgs/da-ieee-access/centerpoint-ringpattern-v2-st3d-lyft2nuscenes.yaml
C=$(bash analysis/ckpt_of_job.sh $J 30) || exit 2
C=${C/#\/home\/koyama\/data\//\/storage\/}
echo "=== item149 student s$S: job $J, $C on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD) ($(date '+%F %T'))"
FAIL=0
for M in none target; do
  bash analysis/adabn_eval.sh $CFG $C $M 1.0 i149_${M}_s${S}_$J --stats_frames 1000 --extra_tag i149_${M}_s${S}_$J \
    --eval_tag i149_${M}_s${S}_$J
  rc=$?; echo "$M exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
done
[ $FAIL -eq 0 ]
