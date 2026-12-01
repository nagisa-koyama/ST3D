#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 81a-K (the user 2026-12-02 「2 and 3」; design fixed before any number): KITTI's cut
# evaluation, the matched-cut check that item 81a could not apply on KITTI. In one 1-GPU allocation on a6000_ada / a6000,
# from ST3D/tools, on the host (eval_checkpoint.sh calls singularity), five evaluations at epoch 152:
#   O_plain s666: the oracle 26843 on the uncut KITTI val (procedure check, Car BEV moderate 80.33 within 0.05);
#   O_cut / R9_cut at s666 and s667: the oracles 26843 / 31817 and the R9 rows 31413 / 32298 on KITTI val with the points
#   outside every GT box (+0.25 m) kept at 1/2, R9's own training cut (osens2 bgkeep050, an eval-only twin).
# Then analysis/item81a_kitti_read.py: Car and Pedestrian, R9_cut - O_cut >= 2 -> dropped at that seed (Car's rule).
# Output /home/koyama/data/item81/kitti_bgcut/. ANALYSIS (target labels score only). Do not edit while a job runs it.
#   bash scripts/_item81a_kitti_bgcut_20261202.sh            (DRY=1 prints the plan only)
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item81/kitti_bgcut
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
PLAIN=cfgs/da-ieee-access/centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml
CUT=cfgs/da-ieee-access-analysis/osens2/centerpoint-sourceonly-kitti2kitti-noros-zshift-osens2-bgkeep050.yaml
XT=20261202_item81aK
ROWS=("O_plain_s666|O_plain|666|26843|$PLAIN" "O_cut_s666|O_cut|666|26843|$CUT" "R9_cut_s666|R9_cut|666|31413|$CUT"
      "O_cut_s667|O_cut|667|31817|$CUT" "R9_cut_s667|R9_cut|667|32298|$CUT")
[ -f $PLAIN ] && [ -f $CUT ] || { echo "missing $PLAIN or $CUT" >&2; exit 2; }
if [ "${DRY:-0}" = 1 ]; then
  for r in "${ROWS[@]}"; do IFS='|' read -r L K S J C <<< "$r"; echo "$L: eval_checkpoint.sh $C \$(ckpt_of_job.sh $J 152) i81aK_$L $XT"; done
  exit 0
fi
mkdir -p $OUT
echo "# item 81a-K started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" > $OUT/summary.txt
F=0
SPECS=()
for r in "${ROWS[@]}"; do
  IFS='|' read -r L K S J C <<< "$r"
  CK=$(bash analysis/ckpt_of_job.sh $J 152) || { echo "no epoch-152 checkpoint for job $J" | tee -a $OUT/summary.txt >&2; F=$((F+1)); continue; }
  echo "=== $L: job $J $CK on $C ($(date '+%F %T'))" | tee -a $OUT/summary.txt
  bash analysis/eval_checkpoint.sh $C $CK i81aK_$L $XT > $OUT/$L.log 2>&1 || F=$((F+1))
  SPECS+=("[\"$L\", \"$K\", $S, \"$OUT/$L.log\"]")
done
{ echo "["; for i in "${!SPECS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${SPECS[$i]}"; done; echo; echo "]"; } > $OUT/specs.json
echo "=== reading ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage $SIF python3 analysis/item81a_kitti_read.py $OUT/specs.json $OUT || F=$((F+1))
echo "=== item81a-K done: failures $F ($(date '+%F %T'))" | tee -a $OUT/summary.txt
[ $F -eq 0 ]
