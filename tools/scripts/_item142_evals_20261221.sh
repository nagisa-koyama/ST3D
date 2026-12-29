#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 142, part B (design fixed in T05 a5b738d, 2026-12-21 08:45 JST, before any score): the
# nuScenes source-only control (25743 / 31818 / 32207, epoch 20) on KITTI and Waymo val thinned to nuScenes' scan pattern,
# `none` and `target` (full AdaBN, 1,000 strided TRAIN frames in the eval-mode view, thinned the same way).
#   bash scripts/_item142_evals_20261221.sh kitti|w666|w667|w668
# kitti: the check (`none`, seed 666, item 39's twin, against 45.0664) then `target` at the three seeds.
# w666: the check (`none`, seed 666, the unthinned control config, against 2.2001) then the thinned twin `none` and `target`.
# w667 / w668: the thinned twin `none` and `target`.
# Each row resolves its checkpoint from the training job's log (analysis/ckpt_of_job.sh), writes its own folder (--extra_tag
# and --eval_tag = the row's tag), logs its exit status, and the next row runs regardless; exit 1 if any row failed.
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
PART=${1:?usage: _item142_evals_20261221.sh kitti|w666|w667|w668}
H="Item 142 part B (T05 §5 item 142), labelled ANALYSIS, eval-only, nothing trained"
K39=cfgs/da-ieee-access-analysis/item39/centerpoint-control-eval-p-pattern.yaml
WFULL=cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml
WPP=cfgs/da-ieee-access-analysis/item142/centerpoint-item142-control-on-waymo-patternhdl32e.yaml
F=0
row() {  # tag cfg job epoch stats what
  echo "=== item142 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4, stats $5): $6; readings fixed in T05 item 142." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
case "$PART" in
  kitti)
    row i142_k_pp_none_s666_25743 $K39 25743 20 none "check, KITTI val thinned to nuScenes' lattice, against 45.0664 (32329)"
    row i142_k_pp_target_s666_25743 $K39 25743 20 target "KITTI val thinned to nuScenes' lattice under full AdaBN"
    row i142_k_pp_target_s667_31818 $K39 31818 20 target "KITTI val thinned to nuScenes' lattice under full AdaBN"
    row i142_k_pp_target_s668_32207 $K39 32207 20 target "KITTI val thinned to nuScenes' lattice under full AdaBN" ;;
  w666)
    row i142_w_full_none_s666_25743 $WFULL 25743 20 none "check, unthinned Waymo val, against 2.2001 (27178)"
    row i142_w_pp_none_s666_25743 $WPP 25743 20 none "Waymo val thinned to nuScenes' lattice"
    row i142_w_pp_target_s666_25743 $WPP 25743 20 target "Waymo val thinned to nuScenes' lattice under full AdaBN" ;;
  w667)
    row i142_w_pp_none_s667_31818 $WPP 31818 20 none "Waymo val thinned to nuScenes' lattice"
    row i142_w_pp_target_s667_31818 $WPP 31818 20 target "Waymo val thinned to nuScenes' lattice under full AdaBN" ;;
  w668)
    row i142_w_pp_none_s668_32207 $WPP 32207 20 none "Waymo val thinned to nuScenes' lattice"
    row i142_w_pp_target_s668_32207 $WPP 32207 20 target "Waymo val thinned to nuScenes' lattice under full AdaBN" ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "=== item142 $PART done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
