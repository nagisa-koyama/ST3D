#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 109 (proposed 2026-12-07; the design is fixed in T05 before any number): item 98's x4
# IA-SSD rows O, P, L, C1 (seed 666) scored as trained (`none`) and under test-time full AdaBN (`target`: every BatchNorm layer,
# 35 in this network, re-estimated on 1,000 strided frames of the target's TRAIN split in the eval-mode view, MIX 1.0, no
# labels), each with the config that scored the row in item 98. Evaluation only, 1 GPU. ANALYSIS: the rows trained on target
# labels (item 98); the statistics read no label.
#   waymo : O 38380, P 38482, L 38486, C1 38483, epoch 7; Waymo val (every 5th frame), item98/iassd-x4-pb-evalonly-on-waymo.yaml
#           (eval budget 180,224), as scripts/_item98_gate_evals_20261205.sh / _item98_waymo_scorings_20261206.sh scored them.
#   kitti : O 38484, P 38538, L 38541, C1 38544, epoch 152; cropped KITTI val, moderate column; each row's own config (its
#           DATA_CONFIG_TAR is 38484's, budget 20,480), as its in-run scoring and its re-scoring.
#   lyft40: O 38489 with its own config, P 38545, L 38546, C1 38547 with item98/iassd-x4-pb-evalonly-on-lyft40.yaml, epoch 30;
#           Lyft-40 val, KITTI metric, all objects, budget 69,632, as scripts/_item98_lyft40_scorings_20261207.sh.
# Each scoring: bash analysis/adabn_eval.sh <cfg> <ckpt> none|target 1.0 i109_<target>_<row>_<scoring>_<job>
#   --extra_tag <same> --eval_tag <same>. A checkpoint is resolved at run time (analysis/ckpt_of_job.sh, host path); a row whose
#   checkpoint is missing (38547 until it ends) or whose training log names another config is reported and skipped.
#   Per-scoring logs and summary.txt (appended, one header per job) in /home/koyama/data/item109/<target>/.
#   bash scripts/_item109_iassd_adabn_20261207.sh <waymo|kitti|lyft40>   ROWS="O P" scores a subset of rows, SCORINGS=none one
#   scoring; SUFFIX=_d2 appends to the tags (a second `none` draw after a procedure-check miss writes beside the first, never
#   over it); DRY=1 prints the commands (exit 3 if a checkpoint is missing).
#   JOBS="P=<job> L=<job>" SEED=667 OUT_ROOT=/home/koyama/data/item118/adabn (item 118) scores other training jobs of the same
#   configs: every row in ROWS must then be named in JOBS, so a seed-666 checkpoint is never scored under another seed's name.
# From ST3D/tools, inside a 1-GPU allocation on a6000_ada / a6000 (the GPU generation of the recorded scorings). Do not edit
# while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
TGT=${1:?usage: _item109_iassd_adabn_20261207.sh <waymo|kitti|lyft40>}
DRY=${DRY:-0}
ROWS=${ROWS:-O P L C1}
SCORINGS=${SCORINGS:-none target}
SUFFIX=${SUFFIX:-}
SEED=${SEED:-666}
JOBS=${JOBS:-}
OUT=${OUT_ROOT:-/home/koyama/data/item109}/$TGT
A=cfgs/da-ieee-access-analysis/item98
declare -A JOB CFG TRAIN
case $TGT in
  waymo)  EP=7
          JOB=([O]=38380 [P]=38482 [L]=38486 [C1]=38483)
          TRAIN=([O]=$A/iassd-x4-sourceonly-pb-waymo2nuscenes.yaml [P]=$A/iassd-x4-ringpattern-pb-waymo2nuscenes.yaml
                 [L]=$A/iassd-x4-latcount-pb-waymo2nuscenes.yaml [C1]=$A/iassd-x4-global-toponly-recount-pb-waymo2nuscenes.yaml)
          for R in O P L C1; do CFG[$R]=$A/iassd-x4-pb-evalonly-on-waymo.yaml; done ;;
  kitti)  EP=152
          JOB=([O]=38484 [P]=38538 [L]=38541 [C1]=38544)
          TRAIN=([O]=$A/iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml
                 [P]=$A/iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml
                 [L]=$A/iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml
                 [C1]=$A/iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml)
          for R in O P L C1; do CFG[$R]=${TRAIN[$R]}; done ;;
  lyft40) EP=30
          JOB=([O]=38489 [P]=38545 [L]=38546 [C1]=38547)
          TRAIN=([O]=$A/iassd-x4-oracle-pb-lyft40.yaml [P]=$A/iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes.yaml
                 [L]=$A/iassd-x4-latcount-pb-lyft40-lyft2nuscenes.yaml [C1]=$A/iassd-x4-global-recount-pb-lyft40-lyft2nuscenes.yaml)
          CFG=([O]=$A/iassd-x4-oracle-pb-lyft40.yaml [P]=$A/iassd-x4-pb-evalonly-on-lyft40.yaml
               [L]=$A/iassd-x4-pb-evalonly-on-lyft40.yaml [C1]=$A/iassd-x4-pb-evalonly-on-lyft40.yaml) ;;
  *) echo "item109: unknown target $TGT (waymo, kitti, lyft40)" >&2; exit 2 ;;
esac
if [ -n "$JOBS" ]; then
  JOB=()
  for kv in $JOBS; do JOB[${kv%%=*}]=${kv#*=}; done
elif [ "$SEED" != 666 ]; then
  echo "item109: SEED=$SEED needs JOBS" >&2; exit 2
fi
for R in $ROWS; do [ -n "${JOB[$R]:-}" ] || { echo "item109: unknown row $R (O, P, L, C1)" >&2; exit 2; }; done
for S in $SCORINGS; do case $S in none|target) ;; *) echo "item109: unknown scoring $S (none, target)" >&2; exit 2 ;; esac; done
case $SUFFIX in ''|_[a-z0-9]*) ;; *) echo "item109: SUFFIX must be empty or _<letters/digits>" >&2; exit 2 ;; esac

train_cfg_of() {   # the config the training job logged first (train.py's cfg_file line)
  local L; L=$(ls logs/error_"$1"_*.txt 2>/dev/null | head -n 1)
  [ -n "$L" ] || return 1
  tr '\r' '\n' < "$L" | /usr/bin/grep -a -m 1 -o 'cfg_file *cfgs/[^ ]*' | awk '{print $2}'
}
resolve() {        # resolve <row>: prints the checkpoint, or a reason on stderr and returns 1
  local R=$1 J=${JOB[$1]} T C
  [ -f "${CFG[$R]}" ] || { echo "missing scoring config ${CFG[$R]}" >&2; return 1; }
  T=$(train_cfg_of $J) || { echo "no training log for $J" >&2; return 1; }
  [ "$T" = "${TRAIN[$R]}" ] || { echo "job $J trained $T, expected ${TRAIN[$R]}" >&2; return 1; }
  C=$(bash analysis/ckpt_of_job.sh $J $EP 2>&1) || { echo "$C" >&2; return 1; }
  echo "$C"
}
tag_of() { echo "i109_${TGT}_${1}_${2}${SUFFIX}_${JOB[$1]}"; }    # tag_of <row> <scoring>

if [ "$DRY" = 1 ]; then
  MISS=0
  for R in $ROWS; do
    C=$(resolve $R 2>&1) || { echo "# row $R (job ${JOB[$R]}): NOT RUNNABLE: $C"; MISS=1; continue; }
    for S in $SCORINGS; do
      T=$(tag_of $R $S)
      echo "bash analysis/adabn_eval.sh ${CFG[$R]} $C $S 1.0 $T --extra_tag $T --eval_tag $T"
    done
  done
  exit $(( MISS ? 3 : 0 ))
fi

ev() {   # ev <label> <command...>: log to $OUT/<label>.log; summary "label car_bev car_3d ped_bev ped_3d exit wandb stats"
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$? C P B Z PB PZ R N
  C=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -a -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  P=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -a -A3 'Pedestrian AP_R40@0.50, 0.50, 0.50:' | tail -4)
  B=$(printf '%s\n' "$C" | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)    # moderate column (KITTI); the
  Z=$(printf '%s\n' "$C" | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)    # three columns are equal elsewhere
  PB=$(printf '%s\n' "$P" | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  PZ=$(printf '%s\n' "$P" | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(tr '\r' '\n' < $OUT/$L.log | sed -n 's/.*\[adabn\] statistics from \([0-9]* of [0-9]*\) \([a-z]*\) frames.*/\1_\2/p' | head -1 | tr ' ' '_')
  echo "$L ${B:-NA} ${Z:-NA} ${PB:-NA} ${PZ:-NA} $rc ${R:-NA} ${N:-no_reestimation}" | tee -a $SUM
}

mkdir -p $OUT
SUM=$OUT/summary.txt
{ echo "# item 109 $TGT rows [$ROWS] scorings [$SCORINGS]${SUFFIX:+ suffix $SUFFIX}, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, GPU" \
       "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '_'), ST3D HEAD" \
       "$(git -C /home/koyama/code/ST3D log -1 --format=%h)"
  echo "# columns: row_scoring_job car_bev car_3d ped_bev@0.5 ped_3d@0.5 exit wandb statistics_frames"; } >> $SUM
for R in $ROWS; do
  J=${JOB[$R]}
  C=$(resolve $R 2>&1) || { echo "# row $R (job $J): SKIPPED: $C" | tee -a $SUM; continue; }
  echo "# ckpt $R $J $C cfg ${CFG[$R]}" >> $SUM
  for S in $SCORINGS; do
    T=$(tag_of $R $S)
    WANDB_NOTES="Item 109 (T05 §5), ANALYSIS, eval only: the x4 IA-SSD $TGT row $R of item 98 (training job $J, seed $SEED, epoch $EP), scoring $S ($([ $S = none ] && echo 'as trained, procedure check' || echo 'full AdaBN on 1,000 strided target TRAIN frames, no labels'))." \
      ev ${R}_${S}${SUFFIX}_$J bash analysis/adabn_eval.sh ${CFG[$R]} $C $S 1.0 $T --extra_tag $T --eval_tag $T
  done
done
echo "=== item109 $TGT rows [$ROWS] done ($(date '+%F %T'))" | tee -a $SUM
