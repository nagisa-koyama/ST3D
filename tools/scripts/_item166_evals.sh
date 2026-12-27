#!/usr/bin/env bash
# experiments_md 20261003_05 §5 items 165 (beside), 166 and 167: IA-SSD scorings, designs fixed in T05 before any of them. Evaluation
# only, 1 GPU, no training. Each checkpoint is scored as trained (`none`) and with the target's BN statistics (`target`, 1,000 strided
# TRAIN frames, no labels) with item 145's fixed draw (--workers 0 --eval_seed 1024), so the two take the same points.
#   M   <seed>          item 166: W->N and P_s->N, the scan-pattern runs at their control's budget (P) and the controls (L), nuScenes val
#   A1R <seed>          items 165 beside and 167: source-only (A1) and accumulation (R) on cropped KITTI val and on Waymo val (rule G)
#   EQ  <seed> [job]    the same for item 165's single-sweep-density control; job defaults to /home/koyama/data/item165/jobs.tsv
#   DRY=1 prints the commands.   From ST3D/tools, inside a 1-GPU allocation on a6000_ada / a6000. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
MODE=${1:?usage: _item166_evals.sh <M|A1R|EQ> <666|667> [job]}; SEED=${2:?seed}; DRY=${DRY:-0}
case $SEED in 666|667) ;; *) echo "seed must be 666 or 667" >&2; exit 2 ;; esac
A=cfgs/da-ieee-access-analysis; PC=cfgs/da-ieee-access-pointrcnn
KITTI=$PC/iassd-sourceonly-recount-pb-nuscenes2kitti-fovtar.yaml; WAYMO=$A/item167/iassd-pb-evalonly-n2w.yaml
OUT=/home/koyama/data/item166/${MODE}_s$SEED; SUM=$OUT/summary.txt; FAILS=0
# row:job:epoch:config
case $MODE$SEED in
  M666) ROWS="W_P:42811:7:$A/item156/iassd-ringpattern-pb20480-waymo2nuscenes.yaml W_L:38634:7:$A/item112/iassd-latcount-pb-waymo2nuscenes.yaml
              Ps_P:42813:115:$A/item156/iassd-ringpattern-pb24576-pandaset2nuscenes.yaml Ps_L:38635:115:$A/item112/iassd-latcount-pb-pandaset2nuscenes.yaml" ;;
  M667) ROWS="W_P:42812:7:$A/item156/iassd-ringpattern-pb20480-waymo2nuscenes.yaml W_L:40093:7:$A/item112/iassd-latcount-pb-waymo2nuscenes.yaml
              Ps_P:42814:115:$A/item156/iassd-ringpattern-pb24576-pandaset2nuscenes.yaml Ps_L:40098:115:$A/item112/iassd-latcount-pb-pandaset2nuscenes.yaml" ;;
  A1R666) ROWS="K_A1:30422:20:$KITTI K_R:40374:20:$KITTI W_A1:30422:20:$WAYMO W_R:40374:20:$WAYMO" ;;
  A1R667) ROWS="K_A1:30491:20:$KITTI K_R:40375:20:$KITTI W_A1:30491:20:$WAYMO W_R:40375:20:$WAYMO" ;;
  EQ*) J=${3:-$(awk -v s=$SEED '$1 == s {print $2}' /home/koyama/data/item165/jobs.tsv | tail -1)}; [ -n "$J" ] || { echo "no EQ job" >&2; exit 2; }
       ROWS="K_EQ:$J:20:$KITTI W_EQ:$J:20:$WAYMO" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
if [ "$DRY" != 1 ]; then
  mkdir -p $OUT
  { echo "# item 166 runner, $MODE seed $SEED, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, GPU" \
         "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '_'), ST3D HEAD $(git -C .. log -1 --format=%h)"
    echo "# columns: label car_bev car_3d ped_bev@0.5 ped_3d@0.5 exit wandb statistics_frames"; } >> $SUM
fi
for R in $ROWS; do
  IFS=: read -r ROW JOB EP CFG <<< "$R"
  C=$(bash analysis/ckpt_of_job.sh $JOB $EP) || { echo "${ROW}_$JOB SKIPPED: no checkpoint" | tee -a $SUM; FAILS=$((FAILS + 1)); continue; }
  for ST in none target; do
    L=${ROW}_${ST}_$JOB; T=i166_${MODE}_${L}_s$SEED
    CMD=(bash analysis/adabn_eval.sh $CFG $C $ST 1.0 $T --extra_tag $T --eval_tag $T --workers 0 --eval_seed 1024)
    if [ "$DRY" = 1 ]; then echo "$L: ${CMD[*]}"; continue; fi
    echo "=== $L ($(date '+%F %T'))"
    WANDB_NOTES="Items 165-167 (T05 §5): IA-SSD $MODE row $ROW seed $SEED (job $JOB, epoch $EP), scoring $ST, fixed test-time draw." \
      "${CMD[@]}" > $OUT/$L.log 2>&1 < /dev/null
    rc=$?
    ap() { tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -a -A3 "$1" | tail -4 | sed -n "s/^$2 *AP:[0-9.]*, \([0-9.]*\),.*/\1/p" | tail -1; }
    B=$(ap 'Car AP_R40@0.70, 0.70, 0.70:' bev); Z=$(ap 'Car AP_R40@0.70, 0.70, 0.70:' 3d)
    PB=$(ap 'Pedestrian AP_R40@0.50, 0.50, 0.50:' bev); PZ=$(ap 'Pedestrian AP_R40@0.50, 0.50, 0.50:' 3d)
    W=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
    N=$(tr '\r' '\n' < $OUT/$L.log | sed -n 's/.*\[adabn\] statistics from \([0-9]* of [0-9]*\) \([a-z]*\) frames.*/\1_\2/p' | head -1 | tr ' ' '_')
    echo "$L ${B:-NA} ${Z:-NA} ${PB:-NA} ${PZ:-NA} $rc ${W:-NA} ${N:-no_reestimation}" | tee -a $SUM
    { [ $rc -eq 0 ] && [ -n "$B" ]; } || FAILS=$((FAILS + 1))
  done
done
[ "$DRY" = 1 ] || echo "=== item166 $MODE s$SEED done, failed scorings: $FAILS ($(date '+%F %T'))" | tee -a $SUM
exit $((FAILS > 0))
