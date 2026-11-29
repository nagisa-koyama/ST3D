#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 74c (design fixed 2026-11-29 before any number; user 「1で、74bのGNコーン版の次に」):
# the evaluation successor of one frame-LN row (GroupNorm with one group, seed 666), submitted `afterany` on it. One 1-GPU
# allocation on a6000_ada / a6000, from ST3D/tools, on the host. As _item74b_eval_20261129.sh, for one arm:
#   1. the procedure check: the BN control re-scored on today's code must reproduce its design value within 0.05
#      (n2k: 32373 -> 35.4755, under full AdaBN 63.0041; l2n: 25835 -> 23.1743, AdaBN 28.9313; pf2ps: 29328 -> 79.66 rule A);
#   2. pf2ps only: 29328 / 29603 under full AdaBN (no score of them existed before item 74b);
#   3. the row's final checkpoint on the target val (KITTI val for n2k);
#   4. the source check: the row on the source val (nuScenes val; Lyft val with 25835 / 27172; PandarGT val in the cone);
#   5. PandaSet only: rule A in PandarGT's cone (pandaset_eval_protocols.py; spin device 0, flash device 1);
#   6. analysis/item74c_read.py.
# Car BEV is read from the MODERATE column (KITTI's moderate; the three columns are identical on the other targets).
# Output /home/koyama/data/item74c/<pair>/. UDA-LEGAL rows; target labels score only. Do not edit while a job runs it.
#   bash scripts/_item74c_eval_20261129.sh <n2k|l2n|pf2ps> <frame-LN row job>
set -u
cd /home/koyama/code/ST3D/tools
PAIR=${1:?usage: _item74c_eval_20261129.sh <n2k|l2n|pf2ps> <frame-LN job>}
J=${2:?frame-LN job}
OUT=/home/koyama/data/item74c/$PAIR
mkdir -p $OUT
SUM=$OUT/summary.txt
D=cfgs/da-ieee-access-analysis/item74
W=/home/koyama/data/wandb
XT=20261129_item74c
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
SRCBN=
case $PAIR in
  n2k)   CTRL=cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2kitti.yaml; EP=20
         TWC=$D/centerpoint-item74-nuscenes2kitti-fln.yaml; SWC=$D/centerpoint-item74-nuscenes-fln.yaml
         BN666=$W/run-20261109_001646-vviqjz00/files/ckpt/checkpoint_epoch_20.pth;;
  l2n)   CTRL=cfgs/da-ieee-access/centerpoint-sourceonly-lyft.yaml; EP=30
         TWC=$D/centerpoint-item74-lyft2nuscenes-fln.yaml; SWC=$D/centerpoint-item74-lyft2lyft-fln.yaml
         SRCBN=cfgs/da-ieee-access/centerpoint-sourceonly-lyft2lyft.yaml
         BN666=$W/run-20260924_111041-ldb35c2o/files/ckpt/checkpoint_epoch_30.pth
         BN667=$W/run-20261003_005227-n6giwlc8/files/ckpt/checkpoint_epoch_30.pth;;
  pf2ps) CTRL=cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml; EP=115
         TWC=$D/centerpoint-item74-flash2spin-flncone.yaml; SWC=$D/centerpoint-item74-flash2flash-flncone.yaml
         BN666=$W/run-20261017_211636-tmjprck9/files/ckpt/checkpoint_epoch_115.pth
         BN667=$W/run-20261019_123346-ac1rgzvw/files/ckpt/checkpoint_epoch_115.pth;;
  *) echo "pair must be n2k, l2n or pf2ps" >&2; exit 2;;
esac

# ev <label> <command...>: one evaluation into $OUT/<label>.log, then "label bev 3d exit wandb swapped" (Car AP_R40 IoU 0.7,
# moderate column, the log's last block) to $SUM.raw.
ev() {
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$? T B Z R N
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(sed -n 's/.* \([0-9][0-9]*\) BatchNorm layers replaced.*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $SUM.raw
}
res() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$XT/eval/epoch_$EP/val/$2/result.pkl"; }
ares() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$2/eval/epoch_$EP/$2/result.pkl"; }
evc() { ev $1 bash analysis/eval_checkpoint.sh $2 $3 i74c_${PAIR}_$1 $XT; }
eva() { ev $1 bash analysis/adabn_eval.sh $2 $3 target 1.0 i74c_${PAIR}_$1 --extra_tag i74c_${PAIR}_$1 --eval_tag i74c_${PAIR}_$1; }

echo "# item 74c $PAIR summary, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}; frame-LN row $J" > $SUM.raw
F=0
C=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "no frame-LN checkpoint (job $J)" >&2; F=$((F+1)); }
echo "# checkpoint: ${C:-none}" >> $SUM.raw
evc pc_none $CTRL $BN666
case $PAIR in
  n2k|l2n) eva pc_ada $CTRL $BN666;;
  pf2ps)   eva BN_ada_s666 $CTRL $BN666; eva BN_ada_s667 $CTRL $BN667;;
esac
[ -n "${C:-}" ] && evc fLN_s666 $TWC $C
if [ $PAIR = l2n ]; then
  evc src_BN_s666 $SRCBN $BN666
  evc src_BN_s667 $SRCBN $BN667
fi
[ -n "${C:-}" ] && evc src_fLN_s666 $SWC $C

if [ $PAIR != pf2ps ]; then
  cp $SUM.raw $SUM
else
  ROWS=()
  add() { [ -f "$2" ] && ROWS+=("[\"$1\", \"$(readlink -f $2)\", $3, true]") || { echo "no result.pkl for $1 at $2" >&2; F=$((F+1)); }; }
  add pc_none "$(res $CTRL i74c_${PAIR}_pc_none)" 0
  add BN_ada_s666 "$(ares $CTRL i74c_${PAIR}_BN_ada_s666)" 0
  add BN_ada_s667 "$(ares $CTRL i74c_${PAIR}_BN_ada_s667)" 0
  add fLN_s666 "$(res $TWC i74c_${PAIR}_fLN_s666)" 0
  add src_fLN_s666 "$(res $SWC i74c_${PAIR}_src_fLN_s666)" 1
  { echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
  echo "=== rule A ($(date '+%F %T'))"
  singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
    python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A \
    > $OUT/protocols_Car.txt || F=$((F+1))
  cat $OUT/protocols_Car.txt
  { /usr/bin/grep '^#' $SUM.raw
    /usr/bin/grep -v '^#' $SUM.raw | while read -r L B Z RC R N; do
      RA=$(awk -v l="$L" '$1 == l { print $(NF-2), $NF }' $OUT/protocols_Car.txt | tail -1)
      echo "$L ${RA:-NA NA} $RC $R $N"
    done; } > $SUM
fi
cat $SUM
echo "=== readings ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
  python3 analysis/item74c_read.py $PAIR $SUM $OUT/item74c_readings.json > $OUT/item74c_read.txt
R=$?
cat $OUT/item74c_read.txt
echo "=== item74c $PAIR done: step failures $F, readings exit $R ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $R -eq 0 ]
