#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 107 (the paper session's request of 2026-12-07, relaying its user's
# 「最良の行にAdaBNを足した結果をまずは揃える」; design fixed in T05 before any number): each pair's best row (tab:main)
# scored as trained and under test-time full AdaBN, for the three pairs the records lack. Evaluation only, 1 GPU.
#   l2n: the DSNorm students 38277 / 38278 (tab:main) and 27594 / 28304 (the earlier pair), epoch 30, nuScenes val;
#        arms none (the TARGET set as trained) and plain (the TARGET set re-estimated on 1,000 strided nuScenes TRAIN
#        frames; adabn_utils.reestimate_bn touches only the TARGET set of a DSNorm layer).
#   s2f: accumulation N = 4, 29327 / 29602, epoch 115, PandarGT val; arms none, plain, mask (item 45's --bev_mask cone).
#   f2s: thinning in the cone, 29330 / 29701, epoch 115, Pandar64 val; arms none, plain, mask, and crop (item 79's
#        AdaBN-cone: plain AdaBN on the Pandar64 TRAIN points inside PandarGT's cone).
#   n2w: the A4 student 29511 (tab:main's N->W row since item 106), epoch 20, Waymo val at rule G; arms none and plain.
#   PandaSet rows are then scored by rule A in the cone on CPU (pandaset_eval_protocols.py), Car and Pedestrian.
# Statistics from unlabelled target TRAIN clouds (UDA-legal in operation); the mask / crop arms are labelled ANALYSIS (designed
# after seeing plain AdaBN fail on these pairs). Nothing here is adopted as a method.
#   bash scripts/_item107_best_adabn_20261207.sh <l2n|s2f|f2s|n2w>    (DRY=1 prints the commands and resolves paths)
# From ST3D/tools, inside a 1-GPU allocation. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
PAIR=${1:?usage: _item107_best_adabn_20261207.sh <l2n|s2f|f2s|n2w>}
DRY=${DRY:-0}
OUT=/home/koyama/data/item107/$PAIR
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
declare -A CFG
case $PAIR in
  l2n) JOBS="38277 38278 27594 28304"; EP=30; ARMS="none plain"; DEV=
       CFG=([38277]=cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-labelfreecuts-lyft2nuscenes.yaml
            [38278]=cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-labelfreecuts-lyft2nuscenes.yaml
            [27594]=cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-lyft2nuscenes.yaml
            [28304]=cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-lyft2nuscenes.yaml) ;;
  s2f) JOBS="29327 29602"; EP=115; ARMS="none plain mask"; DEV=1
       CFG=([29327]=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep.yaml
            [29602]=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep.yaml) ;;
  f2s) JOBS="29330 29701"; EP=115; ARMS="none plain mask crop"; DEV=0
       CFG=([29330]=cfgs/da-ieee-access-b1/centerpoint-conecorr-pandaset-flash2spin-115ep.yaml
            [29701]=cfgs/da-ieee-access-b1/centerpoint-conecorr-pandaset-flash2spin-115ep.yaml) ;;
  n2w) JOBS=${N2W_JOBS:-29511}; EP=20; ARMS="none plain"; DEV=     # N2W_JOBS adds the A4 seed-667 student once it exists
       for J in $JOBS; do CFG[$J]=cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml; done ;;
  *) echo "item107: unknown pair $PAIR" >&2; exit 2 ;;
esac
run() { singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }
stats_of() { case $1 in none) echo none ;; *) echo target ;; esac; }        # adabn_eval.sh's third (positional) argument
extra_of() { case $1 in mask) echo "--bev_mask cone" ;; crop) echo "--stats_point_crop cone" ;; esac; }  # after the tags, as item 79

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

if [ "$DRY" = 1 ]; then
  for J in $JOBS; do
    C=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "item107: no epoch-$EP checkpoint for $J" >&2; exit 1; }
    [ -f "${CFG[$J]}" ] || { echo "item107: missing config ${CFG[$J]}" >&2; exit 1; }
    for A in $ARMS; do
      echo "bash analysis/adabn_eval.sh ${CFG[$J]} $C $(stats_of $A) 1.0 i107_${PAIR}_${A}_$J --extra_tag i107_${PAIR}_${A}_$J --eval_tag i107_${PAIR}_${A}_$J $(extra_of $A)"
    done
  done
  exit 0
fi

mkdir -p $OUT
SUM=$OUT/summary.txt
echo "# item 107 $PAIR, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" > $SUM
for J in $JOBS; do
  C=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "item107: no epoch-$EP checkpoint for $J" | tee -a $SUM; continue; }
  echo "ckpt $J $C" >> $SUM
  for A in $ARMS; do
    WANDB_NOTES="Item 107 (T05 §5): best row + test-time AdaBN, pair $PAIR, checkpoint of $J (epoch $EP), arm $A$(case $A in mask|crop) echo ', labelled ANALYSIS' ;; esac)." \
      ev ${A}_$J bash analysis/adabn_eval.sh ${CFG[$J]} $C $(stats_of $A) 1.0 i107_${PAIR}_${A}_$J \
        --extra_tag i107_${PAIR}_${A}_$J --eval_tag i107_${PAIR}_${A}_$J $(extra_of $A)
  done
done
if [ -n "$DEV" ]; then
  { echo "["; first=1
    for J in $JOBS; do c=${CFG[$J]#cfgs/}; for A in $ARMS; do
      L=${A}_$J; P=$(readlink -f ../output/$(dirname $c)/$(basename $c .yaml)/i107_${PAIR}_$L/eval/epoch_$EP/i107_${PAIR}_$L/result.pkl)
      [ $first = 1 ] || echo ","; first=0; printf '["%s", "%s", %d, true]' $L "$P" $DEV
    done; done; echo; echo "]"; } > $OUT/rows.json
  for k in Car Pedestrian; do
    echo "=== rule A $k ($(date '+%F %T'))"
    run python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A --cls $k \
      > $OUT/protocols_$k.txt
    echo "exit $? rule A $k" >> $SUM
  done
fi
echo "=== item107 $PAIR done ($(date '+%F %T'))" | tee -a $SUM
