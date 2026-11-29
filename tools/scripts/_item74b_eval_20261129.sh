#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 74b (design fixed 2026-11-29 before any number; user "A", received before 15:06 JST: LN
# + GN now, L->N and P_f->P_s first): the evaluation successor of one pair's two rows (LN, GN at seed 666), submitted
# `afterany` on them. In one 1-GPU allocation on a6000_ada / a6000 (the controls' GPU generation), from ST3D/tools, on the
# host (the steps call singularity):
#   1. the procedure check: the BN control re-scored on today's code (L->N also under full AdaBN) must reproduce its design
#      value within 0.05 (analysis/item74b_read.py PAIRS), or nothing is read;
#   2. P_f->P_s only: the BN controls 29328 / 29603 under full AdaBN (target, mix 1.0, 1,000 strided Pandar64 train frames);
#   3. the rows' final checkpoints (ckpt_of_job.sh, resolved now) on the target val;
#   4. the source val check: the rows (L->N also the BN controls 25835 / 27172) on Lyft val; on PandarGT val in the cone;
#   5. PandaSet only: rule A (and as scored) in PandarGT's cone through analysis/pandaset_eval_protocols.py, spin rows
#      device 0, flash rows device 1;
#   6. the readings (analysis/item74b_read.py).
# Output /home/koyama/data/item74/<pair>/ (summary.txt, item74b_read.txt, item74b_readings.json). UDA-LEGAL rows; target
# labels score only. Do not edit while a job runs it.
#   bash scripts/_item74b_eval_20261129.sh <l2n|pf2ps> <LN row job> <GN row job>
set -u
cd /home/koyama/code/ST3D/tools
PAIR=${1:?usage: _item74b_eval_20261129.sh <l2n|pf2ps> <LN job> <GN job>}
JLN=${2:?LN job}; JGN=${3:?GN job}
OUT=/home/koyama/data/item74/$PAIR
mkdir -p $OUT
SUM=$OUT/summary.txt
D=cfgs/da-ieee-access-analysis/item74
W=/home/koyama/data/wandb
XT=20261129_item74b
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
case $PAIR in
  l2n)  CTRL=cfgs/da-ieee-access/centerpoint-sourceonly-lyft.yaml; SRC=cfgs/da-ieee-access/centerpoint-sourceonly-lyft2lyft.yaml
        EP=30; TW=lyft2nuscenes; SW=lyft2lyft; ARMCFG=(ln gn)
        BN666=$W/run-20260924_111041-ldb35c2o/files/ckpt/checkpoint_epoch_30.pth
        BN667=$W/run-20261003_005227-n6giwlc8/files/ckpt/checkpoint_epoch_30.pth;;
  pf2ps) CTRL=cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml; SRC=
        EP=115; TW=flash2spin; SW=flash2flash; ARMCFG=(ln gncone)
        BN666=$W/run-20261017_211636-tmjprck9/files/ckpt/checkpoint_epoch_115.pth
        BN667=$W/run-20261019_123346-ac1rgzvw/files/ckpt/checkpoint_epoch_115.pth;;
  *) echo "pair must be l2n or pf2ps" >&2; exit 2;;
esac

# ev <label> <command...>: one evaluation into $OUT/<label>.log, then "label bev 3d exit wandb swapped" (Car AP_R40 IoU 0.7,
# the log's last block: the as-scored value; PandaSet rows are re-scored under rule A in step 5) to $SUM.
ev() {
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$? T B Z R N
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:\([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:\([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(sed -n 's/.* \([0-9][0-9]*\) BatchNorm layers replaced.*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $SUM.raw
}
# res <cfg> <tag>: eval_checkpoint.sh's result.pkl for <cfg> at epoch $EP, eval tag <tag>, extra tag $XT
res() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$XT/eval/epoch_$EP/val/$2/result.pkl"; }
# ares <cfg> <tag>: adabn_eval.sh's result.pkl (extra tag = eval tag = <tag>)
ares() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$2/eval/epoch_$EP/$2/result.pkl"; }
evc() { ev $1 bash analysis/eval_checkpoint.sh $2 $3 i74b_${PAIR}_$1 $XT; }
eva() { ev $1 bash analysis/adabn_eval.sh $2 $3 target 1.0 i74b_${PAIR}_$1 --extra_tag i74b_${PAIR}_$1 --eval_tag i74b_${PAIR}_$1; }

echo "# item 74b $PAIR summary, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}; rows LN $JLN, GN $JGN" > $SUM.raw
F=0
CLN=$(bash analysis/ckpt_of_job.sh $JLN $EP) || { echo "no LN checkpoint (job $JLN)" >&2; F=$((F+1)); }
CGN=$(bash analysis/ckpt_of_job.sh $JGN $EP) || { echo "no GN checkpoint (job $JGN)" >&2; F=$((F+1)); }
echo "# checkpoints: LN ${CLN:-none}; GN ${CGN:-none}" >> $SUM.raw
evc pc_none $CTRL $BN666
if [ $PAIR = l2n ]; then
  eva pc_ada $CTRL $BN666
else
  eva BN_ada_s666 $CTRL $BN666
  eva BN_ada_s667 $CTRL $BN667
fi
[ -n "${CLN:-}" ] && evc LN_s666 $D/centerpoint-item74-$TW-${ARMCFG[0]}.yaml $CLN
[ -n "${CGN:-}" ] && evc GN_s666 $D/centerpoint-item74-$TW-${ARMCFG[1]}.yaml $CGN
if [ $PAIR = l2n ]; then
  evc src_BN_s666 $SRC $BN666
  evc src_BN_s667 $SRC $BN667
fi
[ -n "${CLN:-}" ] && evc src_LN_s666 $D/centerpoint-item74-$SW-${ARMCFG[0]}.yaml $CLN
[ -n "${CGN:-}" ] && evc src_GN_s666 $D/centerpoint-item74-$SW-${ARMCFG[1]}.yaml $CGN

if [ $PAIR = l2n ]; then
  cp $SUM.raw $SUM
else
  # rule A in the cone: spin rows (target) device 0, flash rows (source) device 1
  ROWS=()
  add() { [ -f "$2" ] && ROWS+=("[\"$1\", \"$(readlink -f $2)\", $3, true]") || { echo "no result.pkl for $1 at $2" >&2; F=$((F+1)); }; }
  add pc_none "$(res $CTRL i74b_${PAIR}_pc_none)" 0
  add BN_ada_s666 "$(ares $CTRL i74b_${PAIR}_BN_ada_s666)" 0
  add BN_ada_s667 "$(ares $CTRL i74b_${PAIR}_BN_ada_s667)" 0
  add LN_s666 "$(res $D/centerpoint-item74-$TW-${ARMCFG[0]}.yaml i74b_${PAIR}_LN_s666)" 0
  add GN_s666 "$(res $D/centerpoint-item74-$TW-${ARMCFG[1]}.yaml i74b_${PAIR}_GN_s666)" 0
  add src_LN_s666 "$(res $D/centerpoint-item74-$SW-${ARMCFG[0]}.yaml i74b_${PAIR}_src_LN_s666)" 1
  add src_GN_s666 "$(res $D/centerpoint-item74-$SW-${ARMCFG[1]}.yaml i74b_${PAIR}_src_GN_s666)" 1
  { echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
  echo "=== rule A ($(date '+%F %T'))"
  singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
    python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A \
    > $OUT/protocols_Car.txt || F=$((F+1))
  cat $OUT/protocols_Car.txt
  # summary = the raw lines with bev / 3d replaced by rule A (the last "a / b" pair of the label's protocols row)
  { /usr/bin/grep '^#' $SUM.raw
    /usr/bin/grep -v '^#' $SUM.raw | while read -r L B Z RC R N; do
      RA=$(awk -v l="$L" '$1 == l { print $(NF-2), $NF }' $OUT/protocols_Car.txt | tail -1)
      echo "$L ${RA:-NA NA} $RC $R $N"
    done; } > $SUM
fi
cat $SUM
echo "=== readings ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
  python3 analysis/item74b_read.py $PAIR $SUM $OUT/item74b_readings.json > $OUT/item74b_read.txt
R=$?
cat $OUT/item74b_read.txt
echo "=== item74b $PAIR done: step failures $F, readings exit $R ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $R -eq 0 ]
