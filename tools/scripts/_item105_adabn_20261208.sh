#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 105, AdaBN addendum (the paper session's request of 2026-12-08 for tab:bestadabn, Fig. pairs and
# V-C; launched only on this session's user's word): the N->K rows at the rule's depths 22 / 17 under test-time full AdaBN, as
# item 44 scored the 15 / 10 rows (33077-33079): teachers 29354 (s666) / 38469 (s667) through the teacher config, students
# 38624 (s666) / 38627 (s667) through the student config, each `none` (procedure check: reproduces the in-run / rescore value within
# 0.05) then `target` (every BN re-estimated on 1,000 strided KITTI TRAIN frames, no labels). KITTI val, moderate, camera FOV.
# Evaluation only, ANALYSIS: no method row changes. Output /home/koyama/data/item105/adabn/ (logs/<tag>.log, status.txt).
# One 1-GPU allocation on a6000 / a6000_ada, from ST3D/tools, on the host. Do not edit while a job runs it.
#   bash scripts/_item105_adabn_20261208.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item105/adabn
mkdir -p $OUT/logs
T=cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml
S=cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2kitti.yaml
# tag-stem | config | training job | epoch | value on record (Car BEV moderate, IoU 0.7)
ROWS=("T29354|$T|29354|20|73.1383" "T38469|$T|38469|20|72.8628" "S38624|$S|38624|20|76.6466" "S38627|$S|38627|20|75.3010")
H="Item 105 AdaBN addendum (T05 §5 item 105), labelled ANALYSIS, eval-only, target labels score only"
echo "# item 105 AdaBN, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" >> $OUT/status.txt
F=0
for r in "${ROWS[@]}"; do
  IFS='|' read -r K C J EP REC <<< "$r"
  CK=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "i105a_${K}_none 2 NO_CHECKPOINT" >> $OUT/status.txt; F=$((F+1)); continue; }
  for st in none target; do
    tag=i105a_${K}_$st
    echo "=== $tag (job $J, epoch $EP, $C, record $REC) ($(date '+%F %T')) ==="
    WANDB_NOTES="$H: $tag, N->K 22 / 17 row $J epoch $EP on KITTI val; stats $st (target = 1000 strided KITTI TRAIN frames, no labels); none must reproduce $REC within 0.05." \
      bash analysis/adabn_eval.sh "$C" "$CK" "$st" 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" < /dev/null > $OUT/logs/$tag.log 2>&1
    s=$?
    V=$(tr '\r' '\n' < $OUT/logs/$tag.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
    Z=$(tr '\r' '\n' < $OUT/logs/$tag.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
    echo "$tag $s ${V:-NA} ${Z:-NA} record $REC" | tee -a $OUT/status.txt
    [ $s -eq 0 ] || F=$((F+1))
  done
done
echo "=== item105 AdaBN done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
