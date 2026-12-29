#!/usr/bin/env bash
# Item 108 (experiments_md 20261003_05 §5 item 108): test-time AdaBN of the W->N thinning + pseudo-labelling student
# (A3's seed-667 row), STUDENT scorings only, as 30301 did for P-PL. `analysis/adabn_eval.sh` on A3's config, epoch 7:
#   none   = the student as saved through the AdaBN path (procedure check: within 0.05 Car BEV of its in-run epoch 7);
#   target = every BN layer re-estimated on 1,000 strided nuScenes TRAIN frames, MIX 1.0 (no labels).
# The teacher 27807 epoch 7 is NOT re-scored: its AdaBN value is on record twice (30171 [phz2kvkk] 35.06; item 47 part B
# 34801 [8dflbuct] 35.0566), as saved 36.12 (87h61vfd). The student's checkpoint is resolved from the row's log at run time.
# Usage (inside a 1-GPU allocation, from ST3D/tools):  bash scripts/_item108_a3_adabn_student_20261207.sh <row job id>
# Do not edit while a job runs it.
set -u -o pipefail
ROW=${1:?usage: _item108_a3_adabn_student_20261207.sh <row job id>}
cd /home/koyama/code/ST3D/tools
echo "=== live HEAD $(git rev-parse --short HEAD) ==="
CFG=cfgs/da-ieee-access/centerpoint-ringpattern-st3d-waymo2nuscenes.yaml
HOSTC=$(bash analysis/ckpt_of_job.sh "$ROW" 7) || { echo "no epoch-7 checkpoint of $ROW"; exit 2; }
echo "student checkpoint: $HOSTC"
rc=0
for arm in none target; do
  WANDB_NOTES="Item 108 (T05 §5): W->N thinning + pseudo-labelling student $ROW epoch 7, test-time AdaBN scoring '$arm' (1,000 strided nuScenes TRAIN frames, MIX 1.0, no labels); analysis." \
    bash analysis/adabn_eval.sh $CFG $HOSTC $arm 1.0 i108_student${ROW}_$arm --extra_tag i108_job${ROW} --eval_tag i108_$arm < /dev/null
  r=$?; echo "student $arm exit $r"; [ $r -eq 0 ] || rc=$r
done
echo "=== done (exit $rc) ==="
exit $rc
