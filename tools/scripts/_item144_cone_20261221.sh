#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 144 (the paper session's request of 2026-12-21 ~20:30 JST, relaying its user's 「はい」;
# design fixed in T05 before any number): P_s->P_f with the field of view matched, after item 143. ANALYSIS, no training.
#   check   CPU: POINT_CONE_CROP on the SOURCE block of both configs (S one sweep, ACC two), 40 real Pandar64 TRAIN frames:
#           360 deg is the identity, 60 deg keeps exactly the accumulated points inside PandarGT's cone
#           (analysis/item79_crop_check.py <out> <cfg> src)
#   stats   1 GPU, part 1: per detector (S 26389 / 32124, ACC 41381 / 41382, epoch 115) three re-estimations with
#           --save_stats: srccone (--stats source --stats_point_crop cone), srcfull (--stats source), tgt (--stats target)
#   cone    1 GPU, part 2: none and AdaBN-cone (--stats target --bev_mask cone, item 45) on 32124, 41381, 41382, then rule A
#           in the cone, Car and Pedestrian (analysis/b1_score_rows.sh)
#   read    CPU: analysis/item144_cone_stats.py
# Every scoring writes its own folder (--extra_tag / --eval_tag i144_<arm>_<job>). DRY=1 prints and resolves paths.
#   bash scripts/_item144_cone_20261221.sh <check|stats|cone|read>
# From ST3D/tools. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
MODE=${1:?usage: _item144_cone_20261221.sh <check|stats|cone|read>}
DRY=${DRY:-0}
OUT=/home/koyama/data/item144
EP=115
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
S=cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml
A=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml
declare -A CF=([26389]=$S [32124]=$S [41381]=$A [41382]=$A)
run() { singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }
tag_of() { echo "i144_$1_$2"; }
pkl_of() { local c=${CF[$2]#cfgs/} t; t=$(tag_of $1 $2); echo "/home/koyama/code/ST3D/output/$(dirname $c)/$(basename $c .yaml)/$t/eval/epoch_$EP/$t/result.pkl"; }

ev() {   # ev <label> <command...>: log to $OUT/<label>.log; "label bev 3d exit wandb" (moderate column as scored)
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$? T B Z R
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA}" | tee -a $SUM
}
row() {  # row <arm> <job> <stats> [extra adabn_eval args]
  local ARM=$1 J=$2 ST=$3 K; shift 3
  K=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "item144: no epoch-$EP checkpoint for $J" >&2; exit 1; }
  local T; T=$(tag_of $ARM $J)
  if [ "$DRY" = 1 ]; then echo "bash analysis/adabn_eval.sh ${CF[$J]} $K $ST 1.0 $T --extra_tag $T --eval_tag $T $*"; return; fi
  echo "ckpt $ARM $J $K" >> $SUM
  WANDB_NOTES="Item 144 (T05 §5, labelled ANALYSIS): P_s->P_f with the field of view matched, arm $ARM, checkpoint of $J (epoch $EP), stats $ST $*." \
    ev ${ARM}_$J bash analysis/adabn_eval.sh ${CF[$J]} $K $ST 1.0 $T --extra_tag $T --eval_tag $T "$@"
}
start() { [ "$DRY" = 1 ] && return; mkdir -p $OUT; SUM=$OUT/summary_$MODE.txt
          echo "# item 144 $MODE, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, code $(git -C /home/koyama/code/ST3D rev-parse --short HEAD)" > $SUM; }

case $MODE in
  check)
    start; rc=0
    for k in S A; do
      C=${!k}
      if [ "$DRY" = 1 ]; then echo "python3 analysis/item79_crop_check.py $OUT/crop_check_$k.txt $C src"; continue; fi
      run python3 analysis/item79_crop_check.py $OUT/crop_check_$k.txt $C src | tee -a $SUM || rc=1
    done
    echo "exit $rc check" | tee -a ${SUM:-/dev/null}; exit $rc ;;
  stats)
    start
    for J in 26389 32124 41381 41382; do
      row srccone $J source --stats_point_crop cone --save_stats
      row srcfull $J source --save_stats
      row tgt $J target --save_stats
    done
    [ "$DRY" = 1 ] || echo "=== item144 stats done ($(date '+%F %T'))" | tee -a $SUM ;;
  cone)
    start; SPECS=()
    for J in 32124 41381 41382; do
      row none $J none
      row mask $J target --bev_mask cone
      SPECS+=("none_$J:$(pkl_of none $J):1:1" "mask_$J:$(pkl_of mask $J):1:1")
    done
    if [ "$DRY" = 1 ]; then printf '%s\n' "bash analysis/b1_score_rows.sh $OUT $EP" "${SPECS[@]}"; exit 0; fi
    echo "=== rule A ($(date '+%F %T'))"
    bash analysis/b1_score_rows.sh $OUT $EP "${SPECS[@]}"
    echo "exit $? rule A" | tee -a $SUM
    echo "=== item144 cone done ($(date '+%F %T'))" | tee -a $SUM ;;
  read)
    if [ "$DRY" = 1 ]; then echo "python3 analysis/item144_cone_stats.py --out $OUT"; exit 0; fi
    run python3 analysis/item144_cone_stats.py --out $OUT ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
