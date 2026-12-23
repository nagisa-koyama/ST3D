#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 151: scoring of one EQ row on P_s->P_f (the single-sweep-density control), epoch 115.
# ANALYSIS; target labels only score. One 1-GPU job `afterany` on the row, a6000_ada / a6000 (the accumulation rows' GPU
# generation). Through the accumulation row's own config (same model, classes and target block; tests/test_item151_configs.py):
#   none   analysis/adabn_eval.sh ... none 1.0      (the procedure check against the row's in-run predictions)
#   plain  analysis/adabn_eval.sh ... target 1.0    (full AdaBN, item 141's procedure: 1,000 strided PandarGT TRAIN frames)
#   mask   analysis/adabn_eval.sh ... target 1.0 --bev_mask cone   (AdaBN-cone, item 144 part 2 / item 45)
# then rule A in PandarGT's cone on CPU (analysis/b1_score_rows.sh, Car 0.7 / 0.5 and Pedestrian) for the row's in-run
# predictions (`asT`, the as-trained value, as 41519 / 41520 scored the accumulation rows) and the three scorings.
# Tags i151_<scoring>_<job>. DRY=1 prints and resolves paths.
#   bash scripts/_item151_score_20261224.sh <seed> <EQ job>
# From ST3D/tools. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SEED=${1:?usage: _item151_score_20261224.sh <seed> <job>}; J=${2:?usage: _item151_score_20261224.sh <seed> <job>}
DRY=${DRY:-0}
OUT=/home/koyama/data/item151/score_s$SEED
EP=115
C=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml
tag_of() { echo "i151_$1_$J"; }
pkl_of() { local c=${C#cfgs/} t; t=$(tag_of $1); echo "/home/koyama/code/ST3D/output/$(dirname $c)/$(basename $c .yaml)/$t/eval/epoch_$EP/$t/result.pkl"; }
K=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "item151: no epoch-$EP checkpoint for $J" >&2; exit 1; }
if [ "$DRY" != 1 ]; then
  mkdir -p $OUT; SUM=$OUT/summary.txt
  echo "# item 151 scoring seed $SEED job $J ckpt $K, started $(date '+%F %T') on $(hostname), slurm ${SLURM_JOB_ID:-none}, code $(git -C /home/koyama/code/ST3D rev-parse --short HEAD)" > $SUM
fi
ev() {   # ev <scoring> <stats> [extra adabn_eval args]: log to $OUT/<scoring>.log; "scoring bev 3d exit wandb" (as scored)
  local L=$1 ST=$2 T; shift 2; T=$(tag_of $L)
  if [ "$DRY" = 1 ]; then echo "bash analysis/adabn_eval.sh $C $K $ST 1.0 $T --extra_tag $T --eval_tag $T $*"; return; fi
  echo "=== $L ($(date '+%F %T'))"
  WANDB_NOTES="Item 151 (T05 §5, labelled ANALYSIS): P_s->P_f single-sweep-density control EQ, seed $SEED, checkpoint of $J (epoch $EP), scoring $L ($ST $*)." \
    bash analysis/adabn_eval.sh $C $K $ST 1.0 $T --extra_tag $T --eval_tag $T "$@" > $OUT/$L.log 2>&1
  local rc=$? X B Z R
  X=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$X" | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$X" | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA}" | tee -a $SUM
  [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
}
FAIL=0
ev none none
ev plain target
ev mask target --bev_mask cone
SPECS=("asT_$J:$J:1:1" "none_$J:$(pkl_of none):1:1" "plain_$J:$(pkl_of plain):1:1" "mask_$J:$(pkl_of mask):1:1")
if [ "$DRY" = 1 ]; then printf '%s\n' "bash analysis/b1_score_rows.sh $OUT $EP" "${SPECS[@]}"; exit 0; fi
echo "=== rule A ($(date '+%F %T'))"
bash analysis/b1_score_rows.sh $OUT $EP "${SPECS[@]}"
rc=$?; echo "exit $rc rule A" | tee -a $SUM; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== item151 scoring seed $SEED job $J done: failures $FAIL ($(date '+%F %T'))" | tee -a $SUM
[ $FAIL -eq 0 ]
