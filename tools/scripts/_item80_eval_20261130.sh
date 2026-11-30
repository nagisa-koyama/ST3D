#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 80 (user 2026-11-30, 2 seeds approved; design fixed before any number): evaluation of the
# BN-cone rows (MODEL.BN_CONE, PandarGT -> Pandar64, epoch 115) on Pandar64 val, rule A in PandarGT's cone (CPU, in the job).
#   0. procedure check: the BN control 29328 without adaptation must reproduce item 79's 79.66 (rule A) within 0.05;
#   1. per seed: none, plain (AdaBN on 360-degree TRAIN clouds), cone (AdaBN-cone: item 45's mask, every BatchNorm2d over the
#      cone's cells), conecrop (the TRAIN clouds also cropped to the cone, so the sparse layers see cone voxels only);
#   2. rule A, Car and Pedestrian; 3. the readings (analysis/item80_read.py).
# Successor of both rows (afterany). UDA-legal in operation; labelled ANALYSIS. Do not edit while a job runs it.
#   bash scripts/_item80_eval_20261130.sh <job seed 666> <job seed 667>
set -u
cd /home/koyama/code/ST3D/tools
J666=${1:?usage: _item80_eval_20261130.sh <job 666> <job 667>}; J667=${2:?job 667}
OUT=/home/koyama/data/item80
mkdir -p $OUT
SUM=$OUT/summary.txt
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
CFG=cfgs/da-ieee-access-analysis/item80/centerpoint-item80-flash2spin-bncone.yaml
CTRL=cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml
PC=/home/koyama/data/wandb/run-20261017_211636-tmjprck9/files/ckpt/checkpoint_epoch_115.pth
EP=115
run() { singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }

ev() {   # ev <label> <command...>: log to $OUT/<label>.log; "label bev 3d exit wandb bncone" (as scored, moderate column)
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$? T B Z R N
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(sed -n 's/.*\[bn_cone\] \([0-9][0-9]*\) BatchNorm2d layers.*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $SUM
}
ab() {   # ab <label> <cfg> <ckpt> <stats> [extra]
  local L=$1 C=$2 K=$3 ST=$4; shift 4
  WANDB_NOTES="Item 80 (T05 §5): BN-cone on P_f->P_s, evaluation $L on Pandar64 val; rule A in the cone on CPU. Labelled analysis." \
    ev $L bash analysis/adabn_eval.sh $C $K $ST 1.0 i80_$L --extra_tag i80_$L --eval_tag i80_$L "$@"
}

echo "# item 80 summary, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}; rows $J666 (666), $J667 (667)" > $SUM
ROWS=()
add() {  # add <label> <result.pkl>: a rule-A row, if the evaluation wrote its predictions
  if [ -f "$2" ]; then ROWS+=("[\"$1\", \"$(readlink -f "$2")\", 0, true]"); else echo "# $1: no result.pkl at $2" >> $SUM; fi
}
ab pc_none $CTRL $PC none
add pc_none ../output/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep/i80_pc_none/eval/epoch_$EP/i80_pc_none/result.pkl
for s in 666 667; do
  J=$([ $s = 666 ] && echo $J666 || echo $J667)
  K=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "no epoch-$EP checkpoint for job $J (seed $s)"; echo "# seed $s: no checkpoint (job $J)" >> $SUM; continue; }
  echo "# seed $s checkpoint: $K" >> $SUM
  ab none_s$s $CFG $K none
  ab plain_s$s $CFG $K target
  ab cone_s$s $CFG $K target --bev_mask cone
  ab conecrop_s$s $CFG $K target --bev_mask cone --stats_point_crop cone
  for a in none plain cone conecrop; do
    L=${a}_s$s
    add $L ../output/da-ieee-access-analysis/item80/centerpoint-item80-flash2spin-bncone/i80_$L/eval/epoch_$EP/i80_$L/result.pkl
  done
done
{ echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
for k in Car Pedestrian; do
  echo "=== rule A $k ($(date '+%F %T'))"
  run python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A --cls $k \
    > $OUT/protocols_$k.txt
done
echo "=== readings ($(date '+%F %T'))"
run python3 analysis/item80_read.py $SUM $OUT/protocols_Car.txt $OUT/protocols_Pedestrian.txt $OUT/item80_readings.json \
  | tee $OUT/item80_read.txt
echo "=== item80 done ($(date '+%F %T'))"
