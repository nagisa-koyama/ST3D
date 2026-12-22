#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 147 (the paper session's requests of 2026-12-22 ~22:00 / ~22:20 JST; design fixed in T05
# before any score): same-target pairs of opposite direction, each source detector on each kept target, as trained and under
# full AdaBN (1,000 strided frames of the target's TRAIN split, eval-mode view, no labels). Saved checkpoints re-scored,
# nothing trained. ANALYSIS: target labels score only.
# Rows: analysis/item147_rows.py (tests/test_item147.py). Per row: analysis/adabn_eval.sh <cfg> <ckpt> <none|target> 1.0 with a
# per-row --extra_tag / --eval_tag, its output in $OUT/logs/<tag>.log, one line "tag exit ckpt" in $OUT/status.txt.
# PandaSet-64 rows are scored under rule A by scripts/_item147_rulea_20261222.sh (CPU).
# Usage (from ST3D/tools, inside a 1-GPU allocation on a6000 / a6000_ada):
#   bash scripts/_item147_evals_20261222.sh checks <scored targets>          the procedure checks
#   bash scripts/_item147_evals_20261222.sh rows <target> -- <kept targets>  one target's rows under the plan of R1
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -ge 1 ] || { echo "usage: _item147_evals_20261222.sh checks <targets> | rows <target> -- <kept>" >&2; exit 2; }
MODE=$1; shift
OUT=/home/koyama/data/item147
mkdir -p $OUT/logs
H="Item 147 (T05 §5 item 147; referee J, requested by the paper session), labelled ANALYSIS, eval-only, target labels score only"
echo "# item 147 status, $MODE $* started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" >> $OUT/status.txt
if [ "$MODE" = checks ]; then
  rows=$(python3 analysis/item147_rows.py --checks "$@") || { echo "item147: no check rows"; exit 2; }
elif [ "$MODE" = rows ]; then
  T=$1; shift; [ "${1:-}" = -- ] && shift
  rows=$(python3 analysis/item147_rows.py --rows "$T" --kept "$@") || { echo "item147: no rows for $T"; exit 2; }
else
  echo "item147: unknown mode $MODE" >&2; exit 2
fi
F=0
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  echo "=== item147 $tag (job $job, epoch $epoch, stats $stats, $cfg) ($(date '+%F %T')) ==="
  C=$(bash analysis/ckpt_of_job.sh "$job" "$epoch") || { echo "$tag 2 NO_CHECKPOINT" >> $OUT/status.txt; F=$((F+1)); continue; }
  if [ "$stats" = none ]; then
    N="$H: $tag (job $job, epoch $epoch); scored as saved (no AdaBN) through the AdaBN evaluation path."
  else
    N="$H: $tag (job $job, epoch $epoch); full AdaBN, statistics from 1000 strided frames of the target's TRAIN split (DATA_CONFIG_TAR, no labels)."
  fi
  WANDB_NOTES="$N" bash analysis/adabn_eval.sh "$cfg" "$C" "$stats" 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" \
    < /dev/null > "$OUT/logs/$tag.log" 2>&1
  s=$?; echo "exit $s"; echo "$tag $s $C" >> $OUT/status.txt; [ $s -eq 0 ] || F=$((F+1))
done <<< "$rows"
echo "=== item147 $MODE $* done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
