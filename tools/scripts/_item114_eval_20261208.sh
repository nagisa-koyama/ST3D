#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 114 (this session's user 2026-12-08 「S1」; design fixed 2026-12-08 21:15 JST at
# experiments_md fac8ab6, before any row or number): the evaluation successor of the five seed-667 rows, submitted `afterany`
# on all of them. One 1-GPU allocation on a6000_ada / a6000, from ST3D/tools, on the host (the steps call singularity).
# Item 74b / 74d's procedure at seed 667:
#   1. the procedure checks first: each seed-667 BN reference re-scored without adaptation (W->N: 26398) must be within 0.05
#      of its record (analysis/item114_read.py PC), or that pair is not read;
#   2. each seed-667 BN reference without adaptation and with full AdaBN (target, mix 1.0, 1,000 strided target train frames);
#   3. each LN row's final checkpoint (ckpt_of_job.sh, resolved now) on the target val through its evaluation twin;
#   4. the source check: the LN rows and the seed-667 references on the source val;
#   5. PandaSet rows under rule A (analysis/pandaset_eval_protocols.py): Pandar64 val device 0, PandarGT val device 1, in
#      PandarGT's cone where the pair is scored there; nuScenes rows keep their as-scored value;
#   6. the readings (analysis/item114_read.py), one per pair, against the seed-666 summaries of items 74b / 74d.
# Output /home/koyama/data/item114/ (raw.txt, summary_<pair>.txt, item114_read_<pair>.txt / .json). UDA-LEGAL rows; target
# labels score only. Do not edit while a job runs it.
#   bash scripts/_item114_eval_20261208.sh <L->N LN job> <P_f->P_s LN job> <W->N LN job> <Pandar64 LN job> <W->N BN job>
set -u
cd /home/koyama/code/ST3D/tools
JL=${1:?usage: _item114_eval_20261208.sh <l2n LN> <pf2ps LN> <w2n LN> <Pandar64 LN> <w2n BN>}
JF=${2:?pf2ps LN job}; JW=${3:?w2n LN job}; JP=${4:?Pandar64 LN job}; JWB=${5:?w2n BN job}
OUT=/home/koyama/data/item114
mkdir -p $OUT
RAW=$OUT/raw.txt
A=cfgs/da-ieee-access
B=cfgs/da-ieee-access-b1
D=cfgs/da-ieee-access-analysis/item74
XT=20261208_item114
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
I74=/home/koyama/data/item74

# The plan: pair|label|kind (c = eval_checkpoint.sh, a = adabn_eval.sh full AdaBN)|config|job|epoch|rule A ("-" or
# "device,cone")|check (1 = procedure check, run first). Labels are the reader's (analysis/item114_read.py).
PLAN=(
  "l2n|BN_none_s667|c|$A/centerpoint-sourceonly-lyft.yaml|27172|30|-|1"
  "pf2ps|BN_none_s667|c|$B/centerpoint-pandaset-flash2spin-115ep.yaml|29603|115|0,true|1"
  "w2n|pc_none|c|$A/centerpoint-sourceonly-waymo.yaml|26398|7|-|1"
  "p2n|BN_none_s667|c|$A/centerpoint-sourceonly-pandaset.yaml|32124|115|-|1"
  "ps2pf|BN_none_s667|c|$A/centerpoint-pandaset-spin2flash.yaml|32124|115|1,true|1"
  "l2n|BN_ada_s667|a|$A/centerpoint-sourceonly-lyft.yaml|27172|30|-|0"
  "l2n|LN_s667|c|$D/centerpoint-item74-lyft2nuscenes-ln.yaml|$JL|30|-|0"
  "l2n|src_BN_s667|c|$A/centerpoint-sourceonly-lyft2lyft.yaml|27172|30|-|0"
  "l2n|src_LN_s667|c|$D/centerpoint-item74-lyft2lyft-ln.yaml|$JL|30|-|0"
  "pf2ps|BN_ada_s667|a|$B/centerpoint-pandaset-flash2spin-115ep.yaml|29603|115|0,true|0"
  "pf2ps|LN_s667|c|$D/centerpoint-item74-flash2spin-ln.yaml|$JF|115|0,true|0"
  "pf2ps|src_BN_s667|c|$A/centerpoint-pandaset-flash2flash.yaml|29603|115|1,true|0"
  "pf2ps|src_LN_s667|c|$D/centerpoint-item74-flash2flash-ln.yaml|$JF|115|1,true|0"
  "w2n|BN_none_s667|c|$A/centerpoint-sourceonly-waymo.yaml|$JWB|7|-|0"
  "w2n|BN_ada_s667|a|$A/centerpoint-sourceonly-waymo.yaml|$JWB|7|-|0"
  "w2n|LN_s667|c|$D/centerpoint-item74-waymo2nuscenes-ln.yaml|$JW|7|-|0"
  "w2n|src_BN_s667|c|$A/centerpoint-sourceonly-waymo2waymo.yaml|$JWB|7|-|0"
  "w2n|src_LN_s667|c|$D/centerpoint-item74-waymo2waymo-ln.yaml|$JW|7|-|0"
  "p2n|BN_ada_s667|a|$A/centerpoint-sourceonly-pandaset.yaml|32124|115|-|0"
  "p2n|LN_s667|c|$D/centerpoint-item74-pandaset2nuscenes-ln.yaml|$JP|115|-|0"
  "p2n|src_BN_s667|c|$A/centerpoint-pandaset-spin2spin.yaml|32124|115|0,false|0"
  "p2n|src_LN_s667|c|$D/centerpoint-item74-spin2spin-ln.yaml|$JP|115|0,false|0"
  "ps2pf|BN_ada_s667|a|$A/centerpoint-pandaset-spin2flash.yaml|32124|115|1,true|0"
  "ps2pf|LN_s667|c|$D/centerpoint-item74-spin2flash-ln.yaml|$JP|115|1,true|0"
)
PAIRS=(l2n pf2ps w2n p2n ps2pf)
# ps2pf's source check is p2n's: the same reference (32124) and the same LN row on Pandar64 val.
SHARED_SRC="ps2pf<p2n"

# ev <key> <command...>: one evaluation into $OUT/<key>.log, then "key bev 3d exit wandb swapped" (Car AP_R40 IoU 0.7, the
# log's last block, as scored) to $RAW.
ev() {
  local K=$1; shift
  echo "=== $K ($(date '+%F %T'))"
  "$@" > $OUT/$K.log 2>&1
  local rc=$? T Bv Z R N
  T=$(tr '\r' '\n' < $OUT/$K.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  Bv=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:\([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:\([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$K.log | head -1)
  N=$(sed -n 's/.* \([0-9][0-9]*\) BatchNorm layers replaced.*/\1/p' $OUT/$K.log | head -1)
  echo "$K ${Bv:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $RAW
  [ $rc -eq 0 ] || F=$((F+1))
}
# res / ares <cfg> <tag> <epoch>: the result.pkl of eval_checkpoint.sh (extra tag $XT) / adabn_eval.sh (extra tag = eval tag)
res() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$XT/eval/epoch_$3/val/$2/result.pkl"; }
ares() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$2/eval/epoch_$3/$2/result.pkl"; }

echo "# item 114 raw, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}; rows LN l2n $JL, pf2ps $JF, w2n $JW, Pandar64 $JP; BN w2n $JWB" > $RAW
F=0
declare -A CK
ROWS=()
for PASS in 1 0; do
  for e in "${PLAN[@]}"; do
    IFS='|' read -r P L K C J EP RA CHK <<< "$e"
    [ "$CHK" = "$PASS" ] || continue
    if [ -z "${CK[$J]:-}" ]; then
      CK[$J]=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "no epoch-$EP checkpoint for job $J" | tee -a $RAW >&2; CK[$J]=""; F=$((F+1)); }
      echo "# checkpoint of job $J: ${CK[$J]:-none}" >> $RAW
    fi
    [ -n "${CK[$J]}" ] || continue
    TAG=i114_${P}_$L
    if [ $K = c ]; then
      ev ${P}:$L bash analysis/eval_checkpoint.sh $C ${CK[$J]} $TAG $XT
      PKL=$(res $C $TAG $EP)
    else
      ev ${P}:$L bash analysis/adabn_eval.sh $C ${CK[$J]} target 1.0 $TAG --extra_tag $TAG --eval_tag $TAG
      PKL=$(ares $C $TAG $EP)
    fi
    if [ "$RA" != "-" ]; then
      DEV=${RA%,*}; CONE=${RA#*,}
      if [ -f "$PKL" ]; then ROWS+=("[\"${P}:$L\", \"$(readlink -f $PKL)\", $DEV, $CONE]")
      else echo "no result.pkl for ${P}:$L at $PKL" >&2; F=$((F+1)); fi
    fi
  done
done

echo "=== rule A ($(date '+%F %T'))"
{ echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
  python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A \
  > $OUT/protocols_Car.txt || F=$((F+1))
cat $OUT/protocols_Car.txt

# summary_<pair>.txt: the pair's raw lines with the "<pair>:" prefix dropped; rows with a rule-A entry take its BEV / 3D (the
# protocols row's last "a / b" pair).
summary() {
  local P=$1 S=$2
  /usr/bin/grep -v '^#' $RAW | while read -r KEY Bv Z RC R N; do
    [ "${KEY%%:*}" = "$S" ] || continue
    local L=${KEY#*:} X
    case $S:$P in "$P:$P") ;; *) case $L in src_*) ;; *) continue;; esac;; esac
    X=$(awk -v l="$KEY" '$1 == l { print $(NF-2), $NF }' $OUT/protocols_Car.txt | tail -1)
    if [ -n "$X" ]; then echo "$L $X $RC $R $N"; else echo "$L $Bv $Z $RC $R $N"; fi
  done
}
for P in "${PAIRS[@]}"; do
  { /usr/bin/grep '^#' $RAW
    summary $P $P
    case "$SHARED_SRC" in "$P<"*) summary $P ${SHARED_SRC#*<};; esac; } > $OUT/summary_$P.txt
done

R=0
for P in "${PAIRS[@]}"; do
  case $P in l2n|pf2ps) S666=$I74/$P/summary.txt;; w2n) S666=$I74/w2n/summary_w2n.txt;; *) S666=$I74/ps/summary_$P.txt;; esac
  echo "=== readings $P ($(date '+%F %T'))"
  cat $OUT/summary_$P.txt
  singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
    python3 analysis/item114_read.py $P $S666 $OUT/summary_$P.txt $OUT/item114_read_$P.json > $OUT/item114_read_$P.txt || R=$((R+1))
  cat $OUT/item114_read_$P.txt
done
echo "=== item114 done: step failures $F, readings failures $R ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $R -eq 0 ]
