#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 84 (design fixed before any number; ANALYSIS, evaluation only): test-time AdaBN on more
# seeds of the real pairs' existing source-only controls. In one 1-GPU allocation on a6000_ada / a6000 (the references' GPU
# generation), from ST3D/tools, on the host. Per checkpoint: eval_checkpoint.sh (unadapted) and adabn_eval.sh `target 1.0`
# (1,000 strided target TRAIN clouds, all layers); PandarGT rows then under rule A in its cone; then analysis/item84_read.py.
# Output /home/koyama/data/item84/. Do not edit while a job runs it.
#   bash scripts/_item84_eval_20261202.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item84
mkdir -p $OUT
RAW=$OUT/raw.txt
A=cfgs/da-ieee-access
XT=20261202_item84
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
# pair|config|epoch|jobs (the first job of each pair is its procedure check)
PLAN=("n2w|$A/centerpoint-sourceonly-nuscenes2waymo.yaml|20|25743 31818 32207"
      "p2n|$A/centerpoint-sourceonly-pandaset.yaml|115|26533 32124 26389"
      "pf|$A/centerpoint-pandaset-spin2flash.yaml|115|26389 32124 26533"
      "w2n|$A/centerpoint-sourceonly-waymo.yaml|7|26398 31624 31811")
ev() {
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$? T B Z R
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:\([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:\([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} NA" | tee -a $RAW
  [ $rc -eq 0 ] || F=$((F+1))
}
echo "# item 84 raw, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" > $RAW
F=0
ROWS=()
for p in "${PLAN[@]}"; do
  IFS='|' read -r P C EP JOBS <<< "$p"
  c=${C#cfgs/}
  for J in $JOBS; do
    CK=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "no epoch-$EP checkpoint for $J" | tee -a $RAW >&2; F=$((F+1)); continue; }
    ev ${P}_none_$J bash analysis/eval_checkpoint.sh $C $CK i84_${P}_none_$J $XT
    ev ${P}_ada_$J bash analysis/adabn_eval.sh $C $CK target 1.0 i84_${P}_ada_$J --extra_tag i84_${P}_ada_$J --eval_tag i84_${P}_ada_$J
    if [ $P = pf ]; then
      for f in "none|../output/$(dirname $c)/$(basename $c .yaml)/$XT/eval/epoch_$EP/val/i84_${P}_none_$J/result.pkl" \
               "ada|../output/$(dirname $c)/$(basename $c .yaml)/i84_${P}_ada_$J/eval/epoch_$EP/i84_${P}_ada_$J/result.pkl"; do
        S=${f%%|*}; K=${f#*|}
        [ -f "$K" ] && ROWS+=("[\"${P}_${S}_$J\", \"$(readlink -f $K)\", 1, true]") || { echo "no result.pkl for ${P}_${S}_$J at $K" >&2; F=$((F+1)); }
      done
    fi
  done
done
{ echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows_pf.json
echo "=== rule A, PandarGT in its cone ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
  python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows_pf.json --protocols as_scored rule_A \
  > $OUT/protocols_Car_pf.txt || F=$((F+1))
cat $OUT/protocols_Car_pf.txt
# summary: raw lines, PandarGT rows with bev / 3d replaced by rule A (the protocols row's last "a / b" pair)
{ /usr/bin/grep '^#' $RAW
  /usr/bin/grep -v '^#' $RAW | while read -r L B Z RC R N; do
    case $L in
      pf_*) RA=$(awk -v l="$L" '$1 == l { print $(NF-2), $NF }' $OUT/protocols_Car_pf.txt | tail -1); echo "$L ${RA:-NA NA} $RC $R $N";;
      *) echo "$L $B $Z $RC $R $N";;
    esac
  done; } > $OUT/summary.txt
cat $OUT/summary.txt
echo "=== readings ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage $SIF \
  python3 analysis/item84_read.py $OUT/summary.txt $OUT/item84_readings.json > $OUT/item84_read.txt
RD=$?
cat $OUT/item84_read.txt
echo "=== item84 done: step failures $F, readings exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
