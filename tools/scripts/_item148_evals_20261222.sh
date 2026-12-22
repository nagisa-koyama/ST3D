#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 148 (design fixed 2026-12-22 22:47 JST, before any job): the P_s->N lattice row P, its
# equal-density control L and the 2.0-deg lattice S2, each epoch-115 checkpoint on nuScenes val (training config) and on
# PandaSet-64 val (eval-only twin), as trained and under full AdaBN (1,000 strided frames of the target's TRAIN split,
# eval-mode view, no labels). ANALYSIS: target labels score only.
# Rows: analysis/item148_rows.py (tests/test_item148.py). Per row: analysis/adabn_eval.sh <cfg> <ckpt> <none|target> 1.0 with
# a per-row --extra_tag / --eval_tag, output in $OUT/logs/<tag>.log, one line "tag exit ckpt" in $OUT/status.txt.
# PandaSet-64 rows are scored under rule A by scripts/_item148_rulea_20261222.sh (CPU).
# Usage (from ST3D/tools, inside a 1-GPU allocation on a6000 / a6000_ada):
#   bash scripts/_item148_evals_20261222.sh checks                         seed 666 of P and L against their records
#   bash scripts/_item148_evals_20261222.sh row <P|L|S2> <seed> <job>      one trained row
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -ge 1 ] || { echo "usage: _item148_evals_20261222.sh checks | row <P|L|S2> <seed> <job>" >&2; exit 2; }
MODE=$1; shift
OUT=/home/koyama/data/item148
mkdir -p $OUT/logs
H="Item 148 (T05 §5 item 148; requested by the paper session), labelled ANALYSIS, eval-only, target labels score only"
echo "# item 148 status, $MODE $* started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, code $(git log -1 --format=%h)" >> $OUT/status.txt
if [ "$MODE" = checks ]; then
  rows=$(python3 analysis/item148_rows.py --checks) || { echo "item148: no check rows"; exit 2; }
elif [ "$MODE" = row ]; then
  rows=$(python3 analysis/item148_rows.py --rows "$@") || { echo "item148: no rows for $*"; exit 2; }
else
  echo "item148: unknown mode $MODE" >&2; exit 2
fi
F=0
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  echo "=== item148 $tag (job $job, epoch $epoch, stats $stats, $cfg) ($(date '+%F %T')) ==="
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
echo "=== item148 $MODE $* done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
