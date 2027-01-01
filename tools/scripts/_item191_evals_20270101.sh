#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 191 (asked for by the user in the session LiDAR semseg DA, 2027-01-01; reading fixed in T05 before any number): item 122 with the
# SyncBN nuScenes detectors 32428 / 32430 / 32432 (2 GPUs x 3, 6 frames behind BatchNorm), as trained and under full AdaBN. Saved checkpoints re-scored, nothing trained.
# ANALYSIS: target labels score only, AdaBN reads no label. Rows: analysis/item191_rows.py. Otherwise scripts/_item122_evals_20261213.sh unchanged.
# Usage (from ST3D/tools, 1 GPU on a6000 / a6000_ada): bash scripts/_item191_evals_20270101.sh K C B      Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -gt 0 ] || { echo "usage: _item191_evals_20270101.sh <K|C|B> ..." >&2; exit 2; }
OUT=/home/koyama/data/item191
mkdir -p $OUT/logs
H="Item 191 (T05 §5), labelled ANALYSIS, eval-only, target labels score only"
declare -A WHAT=([K]="KITTI val (moderate, camera-FOV filter); procedure check of 32428 against 32429" [C]="the target's val; procedure check of item 122's 32373 on the present code"
                 [B]="the target's val through item 113's control twin; the SyncBN source-only detector beside items 113 and 122")
echo "# item 191 status, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, parts $*" >> $OUT/status.txt
F=0
for part in "$@"; do
  rows=$(python3 analysis/item191_rows.py --rows "$part") || { echo "item191: no rows for part $part"; F=$((F+1)); continue; }
  while read -r tag cfg job epoch stats; do
    [ -n "$tag" ] || continue
    echo "=== item191 $part $tag (job $job, epoch $epoch, stats $stats, $cfg) ($(date '+%F %T')) ==="
    C=$(bash analysis/ckpt_of_job.sh "$job" "$epoch") || { echo "$tag 2 NO_CHECKPOINT" >> $OUT/status.txt; F=$((F+1)); continue; }
    if [ "$stats" = none ]; then
      N="$H: $tag (job $job, epoch $epoch) on ${WHAT[$part]}; scored as saved (no AdaBN) through the AdaBN evaluation path."
    else
      N="$H: $tag (job $job, epoch $epoch) on ${WHAT[$part]}; full AdaBN, statistics from 1000 strided frames of the target's unperturbed TRAIN split (DATA_CONFIG_TAR, no labels)."
    fi
    WANDB_NOTES="$N" bash analysis/adabn_eval.sh "$cfg" "$C" "$stats" 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" \
      < /dev/null > "$OUT/logs/$tag.log" 2>&1
    s=$?; echo "exit $s"; echo "$tag $s $C" >> $OUT/status.txt; [ $s -eq 0 ] || F=$((F+1))
  done <<< "$rows"
done
echo "=== item191 done: parts $* failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
