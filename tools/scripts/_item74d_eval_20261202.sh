#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 74d (the user 2026-12-02 「2 and 3」; design fixed before any number): the evaluation
# successor of one source's two rows (LN, GN at seed 666), submitted `afterany` on them. In one 1-GPU allocation on
# a6000_ada / a6000, from ST3D/tools, on the host (the steps call singularity). Item 74b's steps, per pair:
#   1. the procedure check: the BN control re-scored on today's code without and with full AdaBN (target, mix 1.0, 1,000
#      strided target train frames) must reproduce both design values within 0.05 (analysis/item74b_read.py PAIRS), or that
#      pair is not read;
#   2. the rows' final checkpoints (ckpt_of_job.sh, resolved now) on the target val;
#   3. the source val check: the rows and the BN control(s) on the source val;
#   4. PandaSet only: rule A through analysis/pandaset_eval_protocols.py (PandarGT val in its cone: device 1, cone; Pandar64
#      val: device 0, 360 deg); nuScenes rows keep their as-scored value;
#   5. the readings (analysis/item74b_read.py), one per pair.
#   w2n: Waymo -> nuScenes, control 26398 (epoch 7), source Waymo val.
#   ps:  the Pandar64 rows serve P_s->N (control 26533) and P_s->P_f (control 26389; GN with the flash cone at evaluation),
#        epoch 115, source Pandar64 val; two summaries and two readings (p2n, ps2pf).
# Output /home/koyama/data/item74/<w2n|ps>/ (summary_<pair>.txt, item74b_read_<pair>.txt). UDA-LEGAL rows; target labels
# score only. Do not edit while a job runs it.
#   bash scripts/_item74d_eval_20261202.sh <w2n|ps> <LN row job> <GN row job>
set -u
cd /home/koyama/code/ST3D/tools
SRC=${1:?usage: _item74d_eval_20261202.sh <w2n|ps> <LN job> <GN job>}
JLN=${2:?LN job}; JGN=${3:?GN job}
OUT=/home/koyama/data/item74/$SRC
mkdir -p $OUT
RAW=$OUT/raw.txt
D=cfgs/da-ieee-access-analysis/item74
A=cfgs/da-ieee-access
W=/home/koyama/data/wandb
XT=20261202_item74d
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
case $SRC in
  w2n) EP=7
       BN_W=$W/run-20260928_082639-y6p61n0x/files/ckpt/checkpoint_epoch_7.pth;;
  ps)  EP=115
       BN_P2N=$W/run-20260929_043502-7jdabg72/files/ckpt/checkpoint_epoch_115.pth
       BN_PS2PF=$(bash analysis/ckpt_of_job.sh 26389 115) || { echo "no checkpoint for 26389" >&2; exit 2; };;
  *) echo "source must be w2n or ps" >&2; exit 2;;
esac

# ev <label> <command...>: one evaluation into $OUT/<label>.log, then "label bev 3d exit wandb swapped" (Car AP_R40 IoU 0.7,
# the log's last block, as scored) to $RAW.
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
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $RAW
}
res() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$XT/eval/epoch_$EP/val/$2/result.pkl"; }
ares() { local c=${1#cfgs/}; echo "../output/$(dirname $c)/$(basename $c .yaml)/$2/eval/epoch_$EP/$2/result.pkl"; }
evc() { ev $1 bash analysis/eval_checkpoint.sh $2 $3 i74d_${SRC}_$1 $XT; }
eva() { ev $1 bash analysis/adabn_eval.sh $2 $3 target 1.0 i74d_${SRC}_$1 --extra_tag i74d_${SRC}_$1 --eval_tag i74d_${SRC}_$1; }
# line <raw label> <summary label>: the raw line renamed
line() { awk -v l="$1" -v n="$2" '$1 == l { $1 = n; print }' $RAW | tail -1; }

echo "# item 74d $SRC raw, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}; rows LN $JLN, GN $JGN" > $RAW
F=0
CLN=$(bash analysis/ckpt_of_job.sh $JLN $EP) || { echo "no LN checkpoint (job $JLN)" >&2; F=$((F+1)); }
CGN=$(bash analysis/ckpt_of_job.sh $JGN $EP) || { echo "no GN checkpoint (job $JGN)" >&2; F=$((F+1)); }
echo "# checkpoints: LN ${CLN:-none}; GN ${CGN:-none}" >> $RAW

if [ $SRC = w2n ]; then
  CTRL=$A/centerpoint-sourceonly-waymo.yaml
  evc pc_none $CTRL $BN_W
  eva pc_ada $CTRL $BN_W
  [ -n "${CLN:-}" ] && evc LN_s666 $D/centerpoint-item74-waymo2nuscenes-ln.yaml $CLN
  [ -n "${CGN:-}" ] && evc GN_s666 $D/centerpoint-item74-waymo2nuscenes-gn.yaml $CGN
  evc src_BN_s666 $A/centerpoint-sourceonly-waymo2waymo.yaml $BN_W
  [ -n "${CLN:-}" ] && evc src_LN_s666 $D/centerpoint-item74-waymo2waymo-ln.yaml $CLN
  [ -n "${CGN:-}" ] && evc src_GN_s666 $D/centerpoint-item74-waymo2waymo-gn.yaml $CGN
  { /usr/bin/grep '^#' $RAW; /usr/bin/grep -v '^#' $RAW; } > $OUT/summary_w2n.txt
  PAIRS=(w2n)
else
  C_P2N=$A/centerpoint-sourceonly-pandaset.yaml; C_PF=$A/centerpoint-pandaset-spin2flash.yaml
  C_SS=$A/centerpoint-pandaset-spin2spin.yaml
  evc p2n_pc_none $C_P2N $BN_P2N
  eva p2n_pc_ada $C_P2N $BN_P2N
  [ -n "${CLN:-}" ] && evc p2n_LN $D/centerpoint-item74-pandaset2nuscenes-ln.yaml $CLN
  [ -n "${CGN:-}" ] && evc p2n_GN $D/centerpoint-item74-pandaset2nuscenes-gn.yaml $CGN
  evc pf_pc_none $C_PF $BN_PS2PF
  eva pf_pc_ada $C_PF $BN_PS2PF
  [ -n "${CLN:-}" ] && evc pf_LN $D/centerpoint-item74-spin2flash-ln.yaml $CLN
  [ -n "${CGN:-}" ] && evc pf_GN $D/centerpoint-item74-spin2flash-gncone.yaml $CGN
  evc src_BN_p2n $C_SS $BN_P2N
  evc src_BN_pf $C_SS $BN_PS2PF
  [ -n "${CLN:-}" ] && evc src_LN $D/centerpoint-item74-spin2spin-ln.yaml $CLN
  [ -n "${CGN:-}" ] && evc src_GN $D/centerpoint-item74-spin2spin-gn.yaml $CGN
  # rule A: PandarGT (flash) val in its cone, device 1; Pandar64 (spin) val, device 0, 360 deg
  ROWS=()
  add() { [ -f "$2" ] && ROWS+=("[\"$1\", \"$(readlink -f $2)\", $3, $4]") || { echo "no result.pkl for $1 at $2" >&2; F=$((F+1)); }; }
  add pf_pc_none "$(res $C_PF i74d_${SRC}_pf_pc_none)" 1 true
  add pf_pc_ada "$(ares $C_PF i74d_${SRC}_pf_pc_ada)" 1 true
  add pf_LN "$(res $D/centerpoint-item74-spin2flash-ln.yaml i74d_${SRC}_pf_LN)" 1 true
  add pf_GN "$(res $D/centerpoint-item74-spin2flash-gncone.yaml i74d_${SRC}_pf_GN)" 1 true
  add src_BN_p2n "$(res $C_SS i74d_${SRC}_src_BN_p2n)" 0 false
  add src_BN_pf "$(res $C_SS i74d_${SRC}_src_BN_pf)" 0 false
  add src_LN "$(res $D/centerpoint-item74-spin2spin-ln.yaml i74d_${SRC}_src_LN)" 0 false
  add src_GN "$(res $D/centerpoint-item74-spin2spin-gn.yaml i74d_${SRC}_src_GN)" 0 false
  { echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
  echo "=== rule A ($(date '+%F %T'))"
  singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
    python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A \
    > $OUT/protocols_Car.txt || F=$((F+1))
  cat $OUT/protocols_Car.txt
  # ruleA <raw label> <summary label>: the raw line with bev / 3d replaced by rule A (the protocols row's last "a / b" pair)
  ruleA() {
    local RA; RA=$(awk -v l="$1" '$1 == l { print $(NF-2), $NF }' $OUT/protocols_Car.txt | tail -1)
    awk -v l="$1" -v n="$2" -v ra="${RA:-NA NA}" '$1 == l { split(ra, a, " "); $1 = n; $2 = a[1]; $3 = a[2]; print }' $RAW | tail -1
  }
  { /usr/bin/grep '^#' $RAW
    line p2n_pc_none pc_none; line p2n_pc_ada pc_ada; line p2n_LN LN_s666; line p2n_GN GN_s666
    ruleA src_BN_p2n src_BN_s666; ruleA src_LN src_LN_s666; ruleA src_GN src_GN_s666; } > $OUT/summary_p2n.txt
  { /usr/bin/grep '^#' $RAW
    ruleA pf_pc_none pc_none; ruleA pf_pc_ada pc_ada; ruleA pf_LN LN_s666; ruleA pf_GN GN_s666
    ruleA src_BN_pf src_BN_s666; ruleA src_LN src_LN_s666; ruleA src_GN src_GN_s666; } > $OUT/summary_ps2pf.txt
  PAIRS=(p2n ps2pf)
fi
R=0
for P in "${PAIRS[@]}"; do
  echo "=== readings $P ($(date '+%F %T'))"
  cat $OUT/summary_$P.txt
  singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
    python3 analysis/item74b_read.py $P $OUT/summary_$P.txt $OUT/item74b_readings_$P.json > $OUT/item74b_read_$P.txt || R=$((R+1))
  cat $OUT/item74b_read_$P.txt
done
echo "=== item74d $SRC done: step failures $F, readings failures $R ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $R -eq 0 ]
