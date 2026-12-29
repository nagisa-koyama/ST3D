#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 83 (design fixed before any row; ANALYSIS): the evaluation successor of one target's eight
# LN rows, submitted `afterany` on them. In one 1-GPU allocation on a6000_ada / a6000, from ST3D/tools, on the host (the steps
# call singularity):
#   1. each row's final checkpoint (ckpt_of_job.sh, resolved now) scored with eval_checkpoint.sh: KITTI with the row's own
#      training config (KITTI val, moderate, camera-FOV filter, as the BN rows' in-run evaluation); Pandar64 with the BN rows'
#      eval-only twins plus the swap (Pandar64 val), then rule A, 360 deg (device 0) through pandaset_eval_protocols.py;
#   2. analysis/item83_read.py on the summary.
# Output /home/koyama/data/item83/<kitti|pandar64>/. Do not edit while a job runs it.
#   bash scripts/_item83_eval_20261202.sh <kitti|pandar64> O_666=<job> P_666=<job> ... C1_667=<job>   (all eight)
set -u
cd /home/koyama/code/ST3D/tools
T=${1:?usage: _item83_eval_20261202.sh <kitti|pandar64> KEY_SEED=JOB ...}; shift
OUT=/home/koyama/data/item83/$T
mkdir -p $OUT
RAW=$OUT/raw.txt
D=cfgs/da-ieee-access-analysis/item83
XT=20261202_item83
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
case $T in
  kitti)    EP=152; NAME=KITTI
            cfg() { echo $D/centerpoint-item83-kitti-$(echo $1 | tr 'A-Z' 'a-z')-ln.yaml; };;
  pandar64) EP=115; NAME=Pandar64
            cfg() { if [ $1 = O ]; then echo cfgs/da-ieee-access-analysis/item74/centerpoint-item74-spin2spin-ln.yaml
                    else echo $D/centerpoint-item83-pandar64-$(echo $1 | tr 'A-Z' 'a-z')-ln-on-spin.yaml; fi; };;
  *) echo "target must be kitti or pandar64" >&2; exit 2;;
esac
[ $# -eq 8 ] || { echo "need eight KEY_SEED=JOB arguments, got $#" >&2; exit 2; }
res() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$XT/eval/epoch_$EP/val/$2/result.pkl"; }

echo "# item 83 $T raw, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}; rows $*" > $RAW
F=0
ROWS=()
for spec in "$@"; do
  KS=${spec%%=*}; J=${spec#*=}; K=${KS%_*}; S=${KS#*_}; L=${K}_s$S; C=$(cfg $K); TAG=i83_${T}_$L
  CK=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "no epoch-$EP checkpoint for $L (job $J)" | tee -a $RAW >&2; F=$((F+1)); continue; }
  echo "=== $L: job $J $CK on $C ($(date '+%F %T'))"
  bash analysis/eval_checkpoint.sh $C $CK $TAG $XT > $OUT/$L.log 2>&1
  rc=$?
  TB=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$TB" | sed -n 's/^bev  AP:[0-9.]*, *\([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$TB" | sed -n 's/^3d   AP:[0-9.]*, *\([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(sed -n 's/.* \([0-9][0-9]*\) BatchNorm layers replaced.*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $RAW
  [ $rc -eq 0 ] || F=$((F+1))
  P=$(res $C $TAG)
  [ -f "$P" ] && ROWS+=("[\"$L\", \"$(readlink -f $P)\", 0, false]") || { echo "no result.pkl for $L at $P" >&2; F=$((F+1)); }
done
if [ $T = kitti ]; then
  cp $RAW $OUT/summary.txt
else
  { echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
  echo "=== rule A ($(date '+%F %T'))"
  singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
    python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A \
    > $OUT/protocols_Car.txt || F=$((F+1))
  cat $OUT/protocols_Car.txt
  { /usr/bin/grep '^#' $RAW
    /usr/bin/grep -v '^#' $RAW | while read -r L B Z RC R N; do
      RA=$(awk -v l="$L" '$1 == l { print $(NF-2), $NF }' $OUT/protocols_Car.txt | tail -1)
      echo "$L ${RA:-NA NA} $RC $R $N"
    done; } > $OUT/summary.txt
fi
cat $OUT/summary.txt
echo "=== readings ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage $SIF \
  python3 analysis/item83_read.py $NAME $OUT/summary.txt $OUT/item83_readings.json > $OUT/item83_read.txt
RD=$?
cat $OUT/item83_read.txt
echo "=== item83 $T done: step failures $F, readings exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
