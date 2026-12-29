#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 158 (referee B's R8; N->K without object scaling): KITTI val scoring of one new run at
# epoch 20, plus the procedure check on its reference row, in one 1-GPU allocation. ANALYSIS.
#   S0 (source-only): as trained with centerpoint-sourceonly-nuscenes2kitti.yaml (as 32206 / 32208), and under AdaBN with
#      analysis/adabn_eval.sh ... target 1.0 (1,000 KITTI TRAIN frames, every BN layer; as 32329 / item 39 B1).
#   A0 (accumulation teacher): as trained with centerpoint-accum-procdepth-nuscenes2kitti.yaml (as 38531 / 38533).
#   Procedure check: the reference checkpoint (25743 / 31818, 29354 / 38469 at epoch 20) re-scored the same way at HEAD; it must
#   read Car BEV AP_R40 moderate within 0.05 of the recorded value (checked by the reading, not here).
#   bash scripts/_item158_score_20261225.sh <S0|A0> <666|667> <new training job>     (from ST3D/tools, in a 1-GPU allocation)
# Checkpoints resolved at run time from the jobs' logs (analysis/ckpt_of_job.sh). Exit non-zero if a checkpoint is missing or a
# scoring fails (every scoring still runs). Do not edit while a job runs it.
set -u
ROW=${1:?usage: <S0|A0> <666|667> <job>}; SEED=${2:?seed}; J=${3:?new training job}
cd /home/koyama/code/ST3D/tools
X=20261225_item158
case $ROW in
  S0) SC=cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2kitti.yaml
      if [ "$SEED" = 666 ]; then REF=25743; else REF=31818; fi ;;
  A0) SC=cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml
      if [ "$SEED" = 666 ]; then REF=29354; else REF=38469; fi ;;
  *) echo "unknown row $ROW" >&2; exit 1 ;;
esac
FAIL=0
echo "=== item 158 scoring: $ROW seed $SEED, new job $J, reference $REF; live HEAD $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
CK=$(bash analysis/ckpt_of_job.sh "$J" 20) || { echo "no epoch-20 checkpoint for job $J" >&2; exit 2; }
CR=$(bash analysis/ckpt_of_job.sh "$REF" 20) || { echo "no epoch-20 checkpoint for job $REF" >&2; exit 2; }
echo "new checkpoint: $CK"; echo "reference checkpoint: $CR"
note() { echo "Item 158 (experiments_md 20261003_05 §5; referee B's R8), ANALYSIS: $1"; }
WANDB_NOTES="$(note "$ROW seed $SEED, job $J (no object scaling) epoch 20, KITTI val as trained with $(basename $SC); read against $REF.")" \
  bash analysis/eval_checkpoint.sh "$SC" "$CK" "i158_${ROW}_s${SEED}_new" "$X"
rc=$?; echo "scoring new exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
WANDB_NOTES="$(note "procedure check: reference $REF epoch 20 re-scored at HEAD as trained with $(basename $SC), same allocation as job $J's scoring; must read its recorded Car BEV within 0.05.")" \
  bash analysis/eval_checkpoint.sh "$SC" "$CR" "i158_${ROW}_s${SEED}_ref${REF}" "$X"
rc=$?; echo "scoring reference exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
if [ "$ROW" = S0 ]; then
  T=i158_adabn_S0_s${SEED}_new
  WANDB_NOTES="$(note "S0 seed $SEED, job $J epoch 20, KITTI val under AdaBN (1,000 KITTI TRAIN frames, every BN layer; as item 39 B1); read against $REF under AdaBN.")" \
    bash analysis/adabn_eval.sh "$SC" "$CK" target 1.0 "$T" --extra_tag "$T" --eval_tag "$T"
  rc=$?; echo "AdaBN new exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
  T=i158_adabn_S0_s${SEED}_ref${REF}
  WANDB_NOTES="$(note "procedure check: reference $REF epoch 20 under AdaBN at HEAD (as item 39 B1); must read its recorded Car BEV within 0.05.")" \
    bash analysis/adabn_eval.sh "$SC" "$CR" target 1.0 "$T" --extra_tag "$T" --eval_tag "$T"
  rc=$?; echo "AdaBN reference exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
fi
echo "=== item 158 scoring done: $FAIL failed ($(date '+%F %T')) ==="
exit $FAIL
