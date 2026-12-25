#!/usr/bin/env bash
# experiments_md 20261003_05 §5 items 160b and 164: scoring of one finished IA-SSD x4 run on its own sensor's validation set with
# item 145's fixed draw (--workers 0 --eval_seed 1024), as trained (`none`) and with the target's statistics (`target`, 1,000 strided
# TRAIN frames, no labels). Evaluation only, 1 GPU (the training's own job runs it after training).
#   bash scripts/_item160b_164_evals.sh <W|P64|L64> <P|L> <666|667> <training job>     DRY=1 prints the commands (from ST3D/tools)
# L64 at seed 666, row P, first repeats item 145's as-trained scoring of the x4 Lyft-64 oracle 38490 (62.9054 / 44.9767, within 0.05).
# Logs and summary.txt in /home/koyama/data/item16{0,4}/x4_<target>_<row>_s<seed>/. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
U="usage: _item160b_164_evals.sh <W|P64|L64> <P|L> <666|667> <training job>"
TGT=${1:?$U}; ROW=${2:?$U}; SEED=${3:?$U}; J=${4:?$U}
DRY=${DRY:-0}
A=cfgs/da-ieee-access-analysis
case $SEED in 666|667) ;; *) echo "$U" >&2; exit 2 ;; esac
case $TGT$ROW in
  WP)   IT=160; EP=7;   CFG=$A/item98/iassd-x4-pb-evalonly-on-waymo.yaml ;;
  P64P) IT=160; EP=115; CFG=$A/item98/iassd-x4-pb-evalonly-on-pandar64.yaml ;;
  L64P) IT=164; EP=30;  CFG=$A/item164/iassd-x4-ringpattern-pb-lyft64.yaml ;;
  L64L) IT=164; EP=30;  CFG=$A/item164/iassd-x4-latcount-pb-lyft64.yaml ;;
  *) echo "$U" >&2; exit 2 ;;
esac
OUT=/home/koyama/data/item$IT/x4_${TGT}_${ROW}_s$SEED
SUM=$OUT/summary.txt
FAILS=0
SPECS=()
if [ "$DRY" != 1 ]; then
  mkdir -p $OUT
  { echo "# item $IT $TGT $ROW seed $SEED, training job $J, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, GPU" \
         "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '_'), ST3D HEAD $(git -C .. log -1 --format=%h)"
    echo "# columns: label car_bev car_3d ped_bev@0.5 ped_3d@0.5 exit wandb statistics_frames"; } >> $SUM
fi
score() {   # score <row> <job> <cfg> <none|target>
  local L=${1}_${4}_$2 T C K c rc N R B Z PB PZ
  T=i${IT}b_${TGT}_${L}_s$SEED; c=${3#cfgs/}
  if [ "$DRY" = 1 ] && [ "$2" = 0 ]; then C=/path/of/the/new/checkpoint_epoch_$EP.pth
  else C=$(bash analysis/ckpt_of_job.sh $2 $EP) || { echo "$L SKIPPED: no checkpoint" | tee -a $SUM; FAILS=$((FAILS + 1)); return; }; fi
  local CMD=(bash analysis/adabn_eval.sh $3 $C $4 1.0 $T --extra_tag $T --eval_tag $T --workers 0 --eval_seed 1024)
  if [ "$DRY" = 1 ]; then echo "$L: ${CMD[*]}"; else
    echo "=== $L ($(date '+%F %T'))"
    WANDB_NOTES="Item $IT (T05 §5, ANALYSIS): IA-SSD x4 $TGT row $1 seed $SEED (job $2, epoch $EP), scoring $4, fixed test-time draw." \
      "${CMD[@]}" > $OUT/$L.log 2>&1 < /dev/null
    rc=$?
    ap() { tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -a -A3 "$1" | tail -4 | sed -n "s/^$2 *AP:[0-9.]*, \([0-9.]*\),.*/\1/p" | tail -1; }
    B=$(ap 'Car AP_R40@0.70, 0.70, 0.70:' bev); Z=$(ap 'Car AP_R40@0.70, 0.70, 0.70:' 3d)
    PB=$(ap 'Pedestrian AP_R40@0.50, 0.50, 0.50:' bev); PZ=$(ap 'Pedestrian AP_R40@0.50, 0.50, 0.50:' 3d)
    R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
    N=$(tr '\r' '\n' < $OUT/$L.log | sed -n 's/.*\[adabn\] statistics from \([0-9]* of [0-9]*\) \([a-z]*\) frames.*/\1_\2/p' | head -1 | tr ' ' '_')
    echo "$L ${B:-NA} ${Z:-NA} ${PB:-NA} ${PZ:-NA} $rc ${R:-NA} ${N:-no_reestimation}" | tee -a $SUM
    { [ $rc -eq 0 ] && [ -n "$B" ]; } || FAILS=$((FAILS + 1))
  fi
  [ $TGT = P64 ] && SPECS+=("$L:/home/koyama/code/ST3D/output/$(dirname $c)/$(basename $c .yaml)/$T/eval/epoch_$EP/$T/result.pkl:0:0")
  return 0
}
[ $TGT$ROW$SEED = L64P666 ] && score O 38490 $A/item98/iassd-x4-oracle-pb-lyft64.yaml none
score $ROW $J $CFG none
score $ROW $J $CFG target
if [ ${#SPECS[@]} -gt 0 ]; then
  if [ "$DRY" = 1 ]; then echo "rule A: bash analysis/b1_score_rows.sh $OUT $EP ${SPECS[*]}"
  else bash analysis/b1_score_rows.sh $OUT $EP "${SPECS[@]}"; r=$?; echo "# exit $r rule A" | tee -a $SUM; [ $r -eq 0 ] || FAILS=$((FAILS + 1)); fi
fi
[ "$DRY" = 1 ] || echo "=== item $IT $TGT $ROW s$SEED done, failed scorings: $FAILS ($(date '+%F %T'))" | tee -a $SUM
exit $((FAILS > 0))
