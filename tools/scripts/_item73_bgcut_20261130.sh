#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 73 (design fixed 2026-11-29 01:52 JST, before any number): row 7's matched-cut check,
# as item 34 / 31b. The oracle R1 at the same seed and the r9-bg050 row's epoch-115 checkpoint are both scored on
# centerpoint-item73-evalbg050.yaml (flash val in the cone, the points outside every GT box enlarged by 0.25 m kept at 1/2),
# then rule A in PandarGT's cone (device 1, cone true), as the rows' CPU successors score them.
# Reading: R9_cut >= O_cut + 2 (rule-A Car BEV) means the training cut leaks the box positions, and row 7 is dropped at
# that seed. One short 1-GPU job on the rows' GPU generation (a6000_ada / a6000), from ST3D/tools, on the host (it calls
# singularity); a successor of the r9 row (afterany). Output /home/koyama/data/item73/bgcut/s<seed>/. Labelled ANALYSIS.
# Do not edit while a job runs it.
#   bash scripts/_item73_bgcut_20261130.sh <666|667> <r9 job>      (DRY=1 prints the plan only)
set -u
cd /home/koyama/code/ST3D/tools
S=${1:?usage: _item73_bgcut_20261130.sh <666|667> <r9 job>}; J=${2:?r9 job}
case $S in
  666) O=/home/koyama/data/wandb/run-20261017_211636-tmjprck9/files/ckpt/checkpoint_epoch_115.pth;;
  667) O=/home/koyama/data/wandb/run-20261019_123346-ac1rgzvw/files/ckpt/checkpoint_epoch_115.pth;;
  *) echo "seed must be 666 or 667" >&2; exit 2;;
esac
OUT=/home/koyama/data/item73/bgcut/s$S
CFG=cfgs/da-ieee-access-analysis/item73/centerpoint-item73-evalbg050.yaml
XT=20261130_item73_bgcut
RES=../output/da-ieee-access-analysis/item73/centerpoint-item73-evalbg050/$XT/eval/epoch_115/val
[ -f $CFG ] && [ -f $O ] || { echo "missing $CFG or $O" >&2; exit 2; }
if [ "${DRY:-0}" = 1 ]; then
  echo "O_cut_s$S: eval_checkpoint.sh $CFG $O i73bg_O_s$S $XT -> $RES/i73bg_O_s$S/result.pkl"
  echo "R9_cut_s$S: eval_checkpoint.sh $CFG \$(ckpt_of_job.sh $J 115) i73bg_R9_s$S $XT -> $RES/i73bg_R9_s$S/result.pkl"
  echo "rule A -> $OUT/protocols_Car.txt"; exit 0
fi
mkdir -p $OUT
K=$(bash analysis/ckpt_of_job.sh $J 115) || { echo "no epoch-115 checkpoint for job $J" >&2; exit 2; }
echo "# item 73 matched-cut check, seed $S, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}; O $O; R9 $J $K" \
  > $OUT/summary.txt
F=0
ROWS=()
for spec in "O_cut_s$S|i73bg_O_s$S|$O" "R9_cut_s$S|i73bg_R9_s$S|$K"; do
  IFS='|' read -r label tag ck <<< "$spec"
  echo "=== $label: $ck ($(date '+%F %T'))"
  bash analysis/eval_checkpoint.sh $CFG $ck $tag $XT || F=$((F+1))
  PKL=$(readlink -f $RES/$tag/result.pkl)
  [ -f "$PKL" ] || { echo "no result.pkl for $label at $RES/$tag" | tee -a $OUT/summary.txt >&2; F=$((F+1)); continue; }
  ROWS+=("[\"$label\", \"$PKL\", 1, true]")
done
[ ${#ROWS[@]} -eq 2 ] || { echo "only ${#ROWS[@]} of 2 rows evaluated" | tee -a $OUT/summary.txt >&2; exit 2; }
{ echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
echo "=== rule A ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif \
  python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A \
  > $OUT/protocols_Car.txt || F=$((F+1))
cat $OUT/protocols_Car.txt
# rule-A BEV is the second-to-last number of a row's line
awk -v s=$S '$1 == "O_cut_s"s || $1 == "R9_cut_s"s { x = $0; sub(/[ \t]+$/, "", x); n = split(x, t, /[ \/]+/); v[$1] = t[n - 1] }
  END { o = v["O_cut_s"s]; r = v["R9_cut_s"s];
        if (o == "" || r == "") { print "matched cut, seed " s ": NOT READ (a row is missing)"; exit }
        printf "matched cut, seed %s: O_cut %.2f, R9_cut %.2f, R9_cut - O_cut %+.2f -> %s\n", s, o, r, r - o,
               (r - o >= 2 ? "row 7 DROPPED at this seed (the cut leaks box positions)" : "row 7 kept") }' \
  $OUT/protocols_Car.txt | tee -a $OUT/summary.txt
echo "=== item73 matched-cut check done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
