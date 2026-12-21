#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 143, analysis 2: score one equal-count control row (EQ) at epoch 20 on KITTI and Waymo,
# as trained (`none`) and under full AdaBN (`target`), through ACC's OWN scoring configs (item 105: KITTI,
# centerpoint-accum-procdepth-nuscenes2kitti.yaml; item 101: Waymo at rule G, centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml),
# so EQ and ACC are scored in one target view. With `check`, first the procedure check: `none` on Waymo through EQ's training
# config, against the row's in-run epoch-20 value (within 0.05).
#   bash scripts/_item143_eq_score_20261221.sh <seed> <train job> [check]
# Each row resolves its checkpoint from the training job's log (analysis/ckpt_of_job.sh), writes its own folder (--extra_tag
# and --eval_tag = the row's tag), logs its exit status, and the next row runs regardless; exit 1 if any row failed.
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
SEED=${1:?usage: _item143_eq_score_20261221.sh <seed> <train job> [check]}
JOB=${2:?usage: _item143_eq_score_20261221.sh <seed> <train job> [check]}
H="Item 143 analysis 2 (T05 §5 item 143), labelled ANALYSIS, eval-only, the equal-count control EQ"
KC=cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml
WC=cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml
TC=cfgs/da-ieee-access-analysis/item143/centerpoint-item143-eq-nuscenes2waymo.yaml
F=0
echo "=== item143 EQ scoring seed $SEED job $JOB at $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
nvidia-smi --query-gpu=name --format=csv,noheader || true
row() {  # tag cfg stats what
  echo "=== item143 $1 (train job $JOB, epoch 20, stats $3, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$JOB" 20) || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $JOB, seed $SEED, epoch 20, stats $3): $4; readings fixed in T05 item 143." \
    bash analysis/adabn_eval.sh "$2" "$C" "$3" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
if [ "${3:-}" = check ]; then
  row i143_w_eq_check_s${SEED}_$JOB $TC none "procedure check, Waymo val through the training config, against the in-run epoch-20 value"
fi
row i143_k_eq_none_s${SEED}_$JOB $KC none "EQ as trained on KITTI val, read against ACC (29354 / 38469) and S"
row i143_k_eq_target_s${SEED}_$JOB $KC target "EQ under full AdaBN on KITTI, bn_gap.json beside S / ACC / STACK"
row i143_w_eq_none_s${SEED}_$JOB $WC none "EQ as trained on Waymo val at rule G, read against ACC and S"
row i143_w_eq_target_s${SEED}_$JOB $WC target "EQ under full AdaBN on Waymo at rule G, bn_gap.json beside S / ACC / STACK"
echo "=== item143 EQ scoring done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
