#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 145 (the paper session's request, 2026-12-22; design fixed in T05 before any job):
# IA-SSD's lattice (L - P) and density (O - C1) terms under test-time full AdaBN on all six targets at seeds 666 and 667.
# Evaluation only, 1 GPU. ANALYSIS: the rows trained on target labels (items 98 / 118 / 120); the statistics read no label.
# Each checkpoint is scored twice with adabn_eval.py --workers 0 --eval_seed 1024 (the test-time point draw fixed, so the
# two scorings of a row evaluate the same points; item 111): `none` (as trained) and `target` (every BatchNorm layer, 35 in
# this network, re-estimated on 1,000 strided frames of the target's TRAIN split in the eval-mode view, MIX 1.0, no labels).
# Scoring configs and epochs are item 98's (as item 109): Waymo, Lyft-40 rows P / L / C1 and Pandar64 with their eval-only
# configs, KITTI, Lyft-64, PandarGT and Lyft-40 O with each row's own config.
#   bash scripts/_item145_iassd_adabn_20261222.sh <W|K|L40|L64|P64|PGT> <666|667>   ROWS="O P" scores a subset
#   bash scripts/_item145_iassd_adabn_20261222.sh smoke                             check c0 (KITTI P 38538 three times)
# DRY=1 prints the commands (exit 3 if a checkpoint is missing). Per-scoring logs and summary.txt (appended) in
# /home/koyama/data/item145/<T>_s<seed>/; PandaSet targets end with rule A on CPU (analysis/b1_score_rows.sh: Pandar64
# device 0 over 360 deg, PandarGT device 1 in the 60-deg cone, as item 98 reads them).
# From ST3D/tools, inside a 1-GPU allocation on a6000_ada / a6000. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
TGT=${1:?usage: _item145_iassd_adabn_20261222.sh <W|K|L40|L64|P64|PGT|smoke> <666|667>}
SEED=${2:-666}
DRY=${DRY:-0}
EVAL_SEED=1024
A=cfgs/da-ieee-access-analysis/item98
declare -A JOB CFG TRAIN
SMOKE=0
if [ "$TGT" = smoke ]; then SMOKE=1; TGT=K; SEED=666; fi
case $SEED in 666|667) ;; *) echo "item145: seed must be 666 or 667" >&2; exit 2 ;; esac
case $TGT in
  W)   EP=7; RALL="O P L C1"
       TRAIN=([O]=$A/iassd-x4-sourceonly-pb-waymo2nuscenes.yaml [P]=$A/iassd-x4-ringpattern-pb-waymo2nuscenes.yaml
              [L]=$A/iassd-x4-latcount-pb-waymo2nuscenes.yaml [C1]=$A/iassd-x4-global-toponly-recount-pb-waymo2nuscenes.yaml)
       for R in $RALL; do CFG[$R]=$A/iassd-x4-pb-evalonly-on-waymo.yaml; done
       if [ $SEED = 666 ]; then JOB=([O]=38380 [P]=38482 [L]=38486 [C1]=38483); else JOB=([O]=39781 [P]=39299 [L]=39300 [C1]=39785); fi ;;
  K)   EP=152; RALL="O P L C1"
       TRAIN=([O]=$A/iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml
              [P]=$A/iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml
              [L]=$A/iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml
              [C1]=$A/iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml)
       for R in $RALL; do CFG[$R]=${TRAIN[$R]}; done
       if [ $SEED = 666 ]; then JOB=([O]=38484 [P]=38538 [L]=38541 [C1]=38544); else JOB=([O]=39788 [P]=39306 [L]=39307 [C1]=39791); fi ;;
  L40) EP=30; RALL="O P L C1"
       TRAIN=([O]=$A/iassd-x4-oracle-pb-lyft40.yaml [P]=$A/iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes.yaml
              [L]=$A/iassd-x4-latcount-pb-lyft40-lyft2nuscenes.yaml [C1]=$A/iassd-x4-global-recount-pb-lyft40-lyft2nuscenes.yaml)
       CFG=([O]=${TRAIN[O]} [P]=$A/iassd-x4-pb-evalonly-on-lyft40.yaml [L]=$A/iassd-x4-pb-evalonly-on-lyft40.yaml
            [C1]=$A/iassd-x4-pb-evalonly-on-lyft40.yaml)
       if [ $SEED = 666 ]; then JOB=([O]=38489 [P]=38545 [L]=38546 [C1]=38547); else JOB=([O]=39797 [P]=39302 [L]=39303 [C1]=39789); fi ;;
  L64) EP=30; RALL="O C1"     # Lyft-64 has no IA-SSD lattice row (Table 4 prints "--")
       TRAIN=([O]=$A/iassd-x4-oracle-pb-lyft64.yaml [C1]=$A/iassd-x4-global-recount-pb-lyft64.yaml)
       for R in $RALL; do CFG[$R]=${TRAIN[$R]}; done
       if [ $SEED = 666 ]; then JOB=([O]=38490 [C1]=38522); else JOB=([O]=39809 [C1]=39804); fi ;;
  P64) EP=115; RALL="O P L C1"; DEV=0; CONE=0
       TRAIN=([O]=$A/iassd-x4-oracle-pb-pandar64.yaml [P]=$A/iassd-x4-ringpattern-pb-pandaset2nuscenes.yaml
              [L]=$A/iassd-x4-latcount-pb-pandaset2nuscenes.yaml [C1]=$A/iassd-x4-global-fovcut-recount-pb-pandaset2nuscenes.yaml)
       for R in $RALL; do CFG[$R]=$A/iassd-x4-pb-evalonly-on-pandar64.yaml; done
       if [ $SEED = 666 ]; then JOB=([O]=38487 [P]=38612 [L]=38611 [C1]=38610); else JOB=([O]=39783 [P]=39301 [L]=39298 [C1]=39786); fi ;;
  PGT) EP=115; RALL="O P L C1"; DEV=1; CONE=1
       TRAIN=([O]=$A/iassd-x4-oracle-pb-pandargt.yaml [P]=$A/iassd-x4-lattice-pb-pandargt.yaml
              [L]=$A/iassd-x4-latcount-pb-pandargt.yaml [C1]=$A/iassd-x4-density-pb-pandargt.yaml)
       for R in $RALL; do CFG[$R]=${TRAIN[$R]}; done
       if [ $SEED = 666 ]; then JOB=([O]=38488 [P]=38581 [L]=38582 [C1]=38585); else JOB=([O]=39784 [P]=39304 [L]=39305 [C1]=39790); fi ;;
  *) echo "item145: unknown target $TGT (W, K, L40, L64, P64, PGT, smoke)" >&2; exit 2 ;;
esac
ROWS=${ROWS:-$RALL}
[ $SMOKE = 1 ] && ROWS=P
for R in $ROWS; do [ -n "${JOB[$R]:-}" ] || { echo "item145: target $TGT has no row $R (rows: $RALL)" >&2; exit 2; }; done
OUT=/home/koyama/data/item145/$([ $SMOKE = 1 ] && echo smoke || echo ${TGT}_s$SEED)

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
tag_of() { echo "i145_${TGT}_${1}_${2}_s${SEED}_${JOB[$1]}"; }    # tag_of <row> <scoring label>
pkl_of() { local c=${CFG[$1]#cfgs/} t; t=$(tag_of $1 $2); echo "/home/koyama/code/ST3D/output/$(dirname $c)/$(basename $c .yaml)/$t/eval/epoch_$EP/$t/result.pkl"; }
cmd_of() {         # cmd_of <row> <ckpt> <stats> <label>
  local T; T=$(tag_of $1 $4)
  echo "bash analysis/adabn_eval.sh ${CFG[$1]} $2 $3 1.0 $T --extra_tag $T --eval_tag $T --workers 0 --eval_seed $EVAL_SEED"
}
LABELS="none target"; [ $SMOKE = 1 ] && LABELS="none none_r2 target"
stats_of() { case $1 in none*) echo none ;; *) echo target ;; esac; }

if [ "$DRY" = 1 ]; then
  MISS=0
  for R in $ROWS; do
    C=$(resolve $R 2>&1) || { echo "# $TGT s$SEED row $R (job ${JOB[$R]}): NOT RUNNABLE: $C"; MISS=1; continue; }
    for S in $LABELS; do cmd_of $R $C $(stats_of $S) $S; done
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
{ echo "# item 145 $TGT seed $SEED rows [$ROWS] scorings [$LABELS] eval_seed $EVAL_SEED workers 0, started $(date '+%F %T') on" \
       "$(hostname), job ${SLURM_JOB_ID:-none}, GPU $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '_')," \
       "ST3D HEAD $(git -C /home/koyama/code/ST3D log -1 --format=%h)"
  echo "# columns: row_scoring_job car_bev car_3d ped_bev@0.5 ped_3d@0.5 exit wandb statistics_frames"; } >> $SUM
SPECS=()
for R in $ROWS; do
  J=${JOB[$R]}
  C=$(resolve $R 2>&1) || { echo "# row $R (job $J): SKIPPED: $C" | tee -a $SUM; continue; }
  echo "# ckpt $R $J $C cfg ${CFG[$R]}" >> $SUM
  for S in $LABELS; do
    WANDB_NOTES="Item 145 (T05 §5, labelled ANALYSIS): IA-SSD $TGT row $R seed $SEED (job $J, epoch $EP), scoring $S, test-time point draw fixed (workers 0, eval seed $EVAL_SEED)." \
      ev ${R}_${S}_$J $(cmd_of $R $C $(stats_of $S) $S)
    [ -n "${DEV:-}" ] && SPECS+=("${R}_${S}_$J:$(pkl_of $R $S):$DEV:$CONE")
  done
done
if [ ${#SPECS[@]} -gt 0 ]; then
  echo "=== rule A ($(date '+%F %T'))"
  bash analysis/b1_score_rows.sh $OUT $EP "${SPECS[@]}"
  echo "# exit $? rule A" | tee -a $SUM
fi
if [ $SMOKE = 1 ]; then   # c0: the two `none` scorings of one checkpoint must agree exactly (item 111: bitwise identical)
  C0=$(python3 - "$SUM" <<'EOF'
import sys
rows = {l.split()[0]: l.split() for l in open(sys.argv[1]) if not l.startswith('#') and len(l.split()) >= 8}
a, b = rows.get('P_none_38538'), rows.get('P_none_r2_38538')
if not a or not b or 'NA' in (a[1], a[2], b[1], b[2]) or a[5] != '0' or b[5] != '0':
    print('c0 FAIL: a `none` scoring is missing or failed'); sys.exit(1)
d = max(abs(float(a[1]) - float(b[1])), abs(float(a[2]) - float(b[2])))
print('c0 %s: none %s / %s, none_r2 %s / %s, |difference| %.4f; beside, item 111 fixed draw 67.4889 / 51.4413: %s'
      % ('PASS' if d <= 1e-4 else 'FAIL', a[1], a[2], b[1], b[2], d,
         'same' if abs(float(a[1]) - 67.4889) <= 1e-4 and abs(float(a[2]) - 51.4413) <= 1e-4 else 'another draw'))
sys.exit(0 if d <= 1e-4 else 1)
EOF
)
  rc=$?; echo "# $C0" | tee -a $SUM; echo "# exit $rc c0" >> $SUM; exit $rc
fi
echo "=== item145 $TGT s$SEED done ($(date '+%F %T'))" | tee -a $SUM
