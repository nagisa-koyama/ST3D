#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 113 (the referees' evaluation-only requests; the paper session's user, 2026-12-08:
# 「採点だけの指摘は対応」; design fixed in T05 before any number). Saved checkpoints re-scored, nothing trained. ANALYSIS:
# target labels score only, the AdaBN statistics read no label, nothing selects a method.
# Rows: analysis/item113_rows.py (tests/test_item113.py). Per row: analysis/adabn_eval.sh <cfg> <ckpt> <none|target> 1.0
# with a per-row --extra_tag / --eval_tag, its output in $OUT/logs/<tag>.log, one line "tag exit ckpt" in $OUT/status.txt.
# `target` = full AdaBN, statistics from 1,000 strided frames of the eval config's DATA_CONFIG_TAR TRAIN split (items 42a /
# 100), no BEV mask, no point crop. PandaSet rows are scored under rule A by scripts/_item113_rulea_20261208.sh (CPU).
# Usage (from ST3D/tools, inside a 1-GPU allocation on a6000 / a6000_ada):
#   bash scripts/_item113_evals_20261208.sh K C            # required parts; optional: W P G S N T
# The next row runs whatever the last one returned; exit 1 if any row failed. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -gt 0 ] || { echo "usage: _item113_evals_20261208.sh <K|W|P|G|C|S|N|T> ..." >&2; exit 2; }
OUT=/home/koyama/data/item113
mkdir -p $OUT/logs
H="Item 113 (T05 §5 item 113; referees' evaluation-only requests), labelled ANALYSIS, eval-only, target labels score only"
declare -A WHAT=([K]="KITTI val (moderate, camera-FOV filter); KITTI intensity term O^i - IM"
                 [W]="Waymo val (every 5th frame); Waymo intensity term O^i - IM"
                 [P]="Pandar64 spin val (rule A, 360 deg, CPU successor); Pandar64 intensity term O^i - IM"
                 [G]="PandarGT flash val (rule A in the cone, CPU successor); PandarGT intensity term O^i - IM"
                 [C]="the target's val through the gap row's control twin; the source-only control 25743 for the gap row under AdaBN"
                 [S]="the target's val through the gap row's control twin; the control's seeds 31818 / 32207"
                 [N]="the target's val through the control twin with item 68's LayerNorm swap; LN source-only detectors, plain score"
                 [T]="KITTI val thinned as the row was trained (no AdaBN); seed spread on the row's own clouds")
echo "# item 113 status, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, parts $*" >> $OUT/status.txt
F=0
for part in "$@"; do
  rows=$(python3 analysis/item113_rows.py --rows "$part") || { echo "item113: no rows for part $part"; F=$((F+1)); continue; }
  while read -r tag cfg job epoch stats; do
    [ -n "$tag" ] || continue
    echo "=== item113 $part $tag (job $job, epoch $epoch, stats $stats, $cfg) ($(date '+%F %T')) ==="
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
echo "=== item113 done: parts $* failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
