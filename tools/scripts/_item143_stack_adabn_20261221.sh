#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 143 (design fixed in T05 before any file was read by the tool): the STACK detectors (ten
# stacked nuScenes sweeps without compensation, 26966 seed 666 / 38103 seed 667, epoch 20) under full AdaBN on KITTI and
# Waymo, so their bn_gap.json can be printed beside S, ACC and O. No such scoring existed.
#   bash scripts/_item143_stack_adabn_20261221.sh kitti|w666|w667
# kitti: the check (`none`, 26966, against its in-run 67.5602, within 0.05; trained on node11, a6000) then `target` at both
# seeds. w666 / w667: `target` on Waymo. Each row resolves its checkpoint from the training job's log
# (analysis/ckpt_of_job.sh), writes its own folder (--extra_tag and --eval_tag = the row's tag), logs its exit status, and
# the next row runs regardless; exit 1 if any row failed. Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
PART=${1:?usage: _item143_stack_adabn_20261221.sh kitti|w666|w667}
H="Item 143 (T05 §5 item 143), labelled ANALYSIS, eval-only, nothing trained"
KC=cfgs/da-ieee-access/centerpoint-accum10-nocomp-nuscenes2kitti.yaml
WC=cfgs/da-ieee-access/centerpoint-accum10-nocomp-nuscenes2waymo.yaml
F=0
row() {  # tag cfg job epoch stats what
  echo "=== item143 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4, stats $5): $6; readings fixed in T05 item 143." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
case "$PART" in
  kitti)
    row i143_k_stack_none_s666_26966 $KC 26966 20 none "check, KITTI val as trained, against 26966's in-run 67.5602"
    row i143_k_stack_target_s666_26966 $KC 26966 20 target "STACK under full AdaBN on KITTI, bn_gap.json beside S / ACC"
    row i143_k_stack_target_s667_38103 $KC 38103 20 target "STACK under full AdaBN on KITTI, bn_gap.json beside S / ACC" ;;
  w666)
    row i143_w_stack_target_s666_26966 $WC 26966 20 target "STACK under full AdaBN on Waymo, bn_gap.json beside S / ACC" ;;
  w667)
    row i143_w_stack_target_s667_38103 $WC 38103 20 target "STACK under full AdaBN on Waymo, bn_gap.json beside S / ACC" ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "=== item143 $PART done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
