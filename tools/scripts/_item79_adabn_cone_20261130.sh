#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 79 (user 2026-11-30 「AdaBN-coneを試して欲しい」; design fixed before any number):
# AdaBN in PandarGT's cone on P_f->P_s. Checkpoints: the PandarGT-trained BN controls 29328 (seed 666) and 29603 (667),
# epoch 115, config flash2spin-115ep; scored on Pandar64 val, rule A in the cone (CPU, pandaset_eval_protocols.py).
#   0. crop check on 40 real Pandar64 TRAIN frames (analysis/item79_crop_check.py); if it fails, nothing else runs;
#   1. per seed: none, plain (AdaBN, 1,000 strided 360-degree TRAIN frames), mask (item 45's --bev_mask cone),
#      crop (--stats_point_crop cone: the TRAIN clouds cropped to the cone, then plain AdaBN);
#   2. rule A, Car and Pedestrian; 3. the readings (analysis/item79_read.py).
# UDA-legal in operation (the published 60-degree field of view, unlabelled TRAIN clouds); labelled ANALYSIS, since it
# was designed after seeing AdaBN fail on this pair. One 1-GPU job from ST3D/tools. Do not edit while a job runs it.
#   bash scripts/_item79_adabn_cone_20261130.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item79
mkdir -p $OUT
SUM=$OUT/summary.txt
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
CFG=cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml
W=/home/koyama/data/wandb
EP=115
declare -A CK=([666]=$W/run-20261017_211636-tmjprck9/files/ckpt/checkpoint_epoch_115.pth
               [667]=$W/run-20261019_123346-ac1rgzvw/files/ckpt/checkpoint_epoch_115.pth)
run() { singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }

ev() {   # ev <label> <command...>: log to $OUT/<label>.log; "label bev 3d exit wandb" (as scored, moderate column)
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
ab() {   # ab <arm> <seed> <stats> [extra]
  local A=$1 S=$2 ST=$3; shift 3
  WANDB_NOTES="Item 79 (T05 §5): AdaBN in PandarGT's cone on P_f->P_s, arm $A, BN control seed $S (epoch $EP), Pandar64 val; rule A in the cone on CPU. Labelled analysis." \
    ev ${A}_s$S bash analysis/adabn_eval.sh $CFG ${CK[$S]} $ST 1.0 i79_${A}_s$S --extra_tag i79_${A}_s$S --eval_tag i79_${A}_s$S "$@"
}

echo "# item 79 summary, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" > $SUM
echo "=== crop check ($(date '+%F %T'))"
run python3 analysis/item79_crop_check.py $OUT/crop_check.txt || { echo "=== item79: crop check failed, nothing else runs"; exit 1; }
for s in 666 667; do
  ab none $s none
  ab plain $s target
  ab mask $s target --bev_mask cone
  ab crop $s target --stats_point_crop cone
done
c=${CFG#cfgs/}
{ echo "["; first=1
  for a in none plain mask crop; do for s in 666 667; do
    L=${a}_s$s; P=$(readlink -f ../output/$(dirname $c)/$(basename $c .yaml)/i79_$L/eval/epoch_$EP/i79_$L/result.pkl)
    [ $first = 1 ] || echo ","; first=0; printf '["%s", "%s", 0, true]' $L "$P"
  done; done; echo; echo "]"; } > $OUT/rows.json
for k in Car Pedestrian; do
  echo "=== rule A $k ($(date '+%F %T'))"
  run python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A --cls $k \
    > $OUT/protocols_$k.txt
done
echo "=== readings ($(date '+%F %T'))"
run python3 analysis/item79_read.py $SUM $OUT/protocols_Car.txt $OUT/protocols_Pedestrian.txt $OUT/item79_readings.json \
  | tee $OUT/item79_read.txt
echo "=== item79 done ($(date '+%F %T'))"
