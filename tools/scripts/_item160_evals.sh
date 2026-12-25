#!/usr/bin/env bash
# experiments_md 20261003_05 §5 items 160a and 161 (designs fixed in T05 before any job). Evaluation only, 1 GPU, no training.
#   160a (ANALYSIS): IA-SSD's x1 scan-pattern runs at L's budget (Pn, item 156), the earlier ones (Po) and the random-downsampling
#     control (L) scored on their own sensor's validation set, each as trained (`none`) and under full AdaBN (`target`, 1,000
#     strided TRAIN frames, no labels) with item 145's fixed draw (--workers 0 --eval_seed 1024). Seed 666 first repeats item
#     145's as-trained scoring of Table 3's x4 scan-pattern run (X4: 38482 / 38612), the procedure check (within 0.05).
#   161 (comparison row): GBlobs' second nuScenes detector 27656 on Waymo val, after its first one 27263 (the check: 42.0703 /
#     24.2108 of job 27442, within 0.05).
#   bash scripts/_item160_evals.sh <W|P64> <666|667>     bash scripts/_item160_evals.sh GB      DRY=1 prints the commands
# From ST3D/tools, inside a 1-GPU allocation on a6000_ada / a6000. Logs and summary.txt in /home/koyama/data/item160/.
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
TGT=${1:?usage: _item160_evals.sh <W|P64> <666|667> | GB}
SEED=${2:-666}
DRY=${DRY:-0}
A=cfgs/da-ieee-access-analysis
case $SEED in 666|667) ;; *) echo "item160: seed must be 666 or 667" >&2; exit 2 ;; esac
declare -A JOB
case $TGT in
  W)   EP=7; CFG=$A/item97/iassd-pb-evalonly-on-waymo.yaml; CFG4=$A/item98/iassd-x4-pb-evalonly-on-waymo.yaml; X4=38482; DEV=""
       if [ $SEED = 666 ]; then JOB=([Pn]=42811 [Po]=30413 [L]=38634); else JOB=([Pn]=42812 [Po]=40092 [L]=40093); fi ;;
  P64) EP=115; CFG=$A/item160/iassd-pb-evalonly-on-pandar64.yaml; CFG4=$A/item98/iassd-x4-pb-evalonly-on-pandar64.yaml; X4=38612; DEV=0
       if [ $SEED = 666 ]; then JOB=([Pn]=42813 [Po]=30445 [L]=38635); else JOB=([Pn]=42814 [Po]=40094 [L]=40098); fi ;;
  GB)  ;;
  *) echo "item160: unknown target $TGT" >&2; exit 2 ;;
esac
OUT=/home/koyama/data/item160/$([ $TGT = GB ] && echo GB || echo ${TGT}_s$SEED)
SUM=$OUT/summary.txt
FAILS=0

ev() {   # ev <label> <command...>: log to $OUT/<label>.log and one summary line
  local L=$1; shift
  if [ "$DRY" = 1 ]; then echo "$L: $*"; return 0; fi
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1 < /dev/null
  local rc=$? C P R N
  C=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -a -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  P=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -a -A3 'Pedestrian AP_R40@0.50, 0.50, 0.50:' | tail -4)
  ap() { printf '%s\n' "$1" | sed -n "s/^$2 *AP:[0-9.]*, \([0-9.]*\),.*/\1/p" | tail -1; }
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(tr '\r' '\n' < $OUT/$L.log | sed -n 's/.*\[adabn\] statistics from \([0-9]* of [0-9]*\) \([a-z]*\) frames.*/\1_\2/p' | head -1 | tr ' ' '_')
  local B Z PB PZ; B=$(ap "$C" bev); Z=$(ap "$C" 3d); PB=$(ap "$P" bev); PZ=$(ap "$P" 3d)
  echo "$L ${B:-NA} ${Z:-NA} ${PB:-NA} ${PZ:-NA} $rc ${R:-NA} ${N:-no_reestimation}" | tee -a $SUM
  { [ $rc -eq 0 ] && [ -n "$B" ]; } || FAILS=$((FAILS + 1))
}
if [ "$DRY" != 1 ]; then
  mkdir -p $OUT
  { echo "# item 160/161 $TGT seed $SEED, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, GPU" \
         "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '_'), ST3D HEAD $(git -C .. log -1 --format=%h)"
    echo "# columns: label car_bev car_3d ped_bev@0.5 ped_3d@0.5 exit wandb statistics_frames"; } >> $SUM
fi

if [ $TGT = GB ]; then
  for J in 27263 27656; do
    C=$(bash analysis/ckpt_of_job.sh $J 20) || exit 1
    WANDB_NOTES="Item 161 (T05 §5): GBlobs' nuScenes detector $J epoch 20 on Waymo val, as job 27442 scored 27263." \
      ev GB_$J bash analysis/eval_checkpoint.sh cfgs/da-ieee-access/centerpoint-gblobs-sourceonly-nuscenes2waymo.yaml $C i161_GB_$J i161
  done
  [ "$DRY" = 1 ] || echo "=== item161 done, failed scorings: $FAILS ($(date '+%F %T'))" | tee -a $SUM
  exit $((FAILS > 0))
fi

SPECS=()
score() {   # score <row> <job> <cfg> <stats>
  local C T L=${1}_${4}_$2; T=i160_${TGT}_${L}_s$SEED
  C=$(bash analysis/ckpt_of_job.sh $2 $EP) || { echo "$L SKIPPED: no checkpoint" | tee -a $SUM; FAILS=$((FAILS + 1)); return; }
  WANDB_NOTES="Item 160a (T05 §5, ANALYSIS): IA-SSD $TGT row $1 seed $SEED (job $2, epoch $EP), scoring $4, fixed test-time draw." \
    ev $L bash analysis/adabn_eval.sh $3 $C $4 1.0 $T --extra_tag $T --eval_tag $T --workers 0 --eval_seed 1024
  local c=${3#cfgs/}
  [ -n "$DEV" ] && SPECS+=("$L:/home/koyama/code/ST3D/output/$(dirname $c)/$(basename $c .yaml)/$T/eval/epoch_$EP/$T/result.pkl:$DEV:0")
}
[ $SEED = 666 ] && score X4 $X4 $CFG4 none
for R in Pn L Po; do score $R ${JOB[$R]} $CFG none; done
for R in Pn L Po; do score $R ${JOB[$R]} $CFG target; done
if [ ${#SPECS[@]} -gt 0 ]; then
  if [ "$DRY" = 1 ]; then echo "rule A: bash analysis/b1_score_rows.sh $OUT $EP ${SPECS[*]}"
  else bash analysis/b1_score_rows.sh $OUT $EP "${SPECS[@]}"; r=$?; echo "# exit $r rule A" | tee -a $SUM; [ $r -eq 0 ] || FAILS=$((FAILS + 1)); fi
fi
[ "$DRY" = 1 ] || echo "=== item160 $TGT s$SEED done, failed scorings: $FAILS ($(date '+%F %T'))" | tee -a $SUM
exit $((FAILS > 0))
