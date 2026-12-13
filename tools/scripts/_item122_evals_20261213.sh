#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 122 (review comment #58; this session's user, 2026-12-13: 「aとb」; design fixed in T05
# before any number): the one-GPU BN nuScenes source-only detectors 32373 / 32411 / 32434 (epoch 20) on Pandar64, Lyft-64,
# Lyft-40 and PandarGT through item 113's control twins, as trained and under full AdaBN; first the KITTI procedure check of
# 32373. Saved checkpoints re-scored, nothing trained. ANALYSIS: target labels score only, AdaBN reads no label.
# Rows: analysis/item122_rows.py (tests/test_item122.py). Per row: analysis/adabn_eval.sh <cfg> <ckpt> <none|target> 1.0
# with a per-row --extra_tag / --eval_tag, its output in $OUT/logs/<tag>.log, one line "tag exit ckpt" in $OUT/status.txt.
# PandaSet rows are scored under rule A by scripts/_item122_rulea_20261213.sh (CPU).
# Usage (from ST3D/tools, inside a 1-GPU allocation on a6000 / a6000_ada): bash scripts/_item122_evals_20261213.sh K B
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -gt 0 ] || { echo "usage: _item122_evals_20261213.sh <K|B> ..." >&2; exit 2; }
OUT=/home/koyama/data/item122
mkdir -p $OUT/logs
H="Item 122 (T05 §5 item 122; review comment #58), labelled ANALYSIS, eval-only, target labels score only"
declare -A WHAT=([K]="KITTI val (moderate, camera-FOV filter); procedure check of 32373 against item 74c's record"
                 [B]="the target's val through item 113's control twin; the one-GPU BN source-only detector, beside item 68's LN detectors")
echo "# item 122 status, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, parts $*" >> $OUT/status.txt
F=0
for part in "$@"; do
  rows=$(python3 analysis/item122_rows.py --rows "$part") || { echo "item122: no rows for part $part"; F=$((F+1)); continue; }
  while read -r tag cfg job epoch stats; do
    [ -n "$tag" ] || continue
    echo "=== item122 $part $tag (job $job, epoch $epoch, stats $stats, $cfg) ($(date '+%F %T')) ==="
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
echo "=== item122 done: parts $* failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
