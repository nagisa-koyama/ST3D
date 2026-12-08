#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 115 (the factor swaps of Table S1 never re-scored under AdaBN; the paper session
# relaying its user's 「採点しましょう」, referees E / F; design fixed in T05 before any number). Saved checkpoints re-scored,
# nothing trained. ANALYSIS: target labels score only, the AdaBN statistics read no label, nothing selects a method.
# Rows: analysis/item115_rows.py (tests/test_item115.py), in launch order: the six procedure checks (O seed 666 as saved),
# then per target the oracle and the asked rows under full AdaBN (Waymo last), then the weak-return rows.
# Per row: analysis/adabn_eval.sh <cfg> <ckpt> <none|target> 1.0 with a per-row --extra_tag / --eval_tag; output in
# $OUT/logs/<tag>.log, one line "tag exit ckpt" in $OUT/status.txt. `target` = full AdaBN, statistics from 1,000 strided
# frames of the eval config's DATA_CONFIG_TAR TRAIN split (items 42a / 100 / 113), no BEV mask, no point crop.
# Rule A for the PandaSet rows and the reader run in the CPU successor scripts/_item115_rulea_20261208.sh (afterany).
# One 1-GPU allocation on a6000 / a6000_ada, from ST3D/tools, on the host. The next row runs whatever the last one
# returned; exit 1 if any row failed. Do not edit while a job runs it.
#   bash scripts/_item115_evals_20261208.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item115
mkdir -p $OUT/logs
H="Item 115 (T05 §5 item 115; Table S1 factor swaps under AdaBN, referees E / F), labelled ANALYSIS, eval-only, target labels score only"
echo "# item 115 status, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" >> $OUT/status.txt
F=0
rows=$(python3 analysis/item115_rows.py --rows) || { echo "item115: no rows"; exit 2; }
while read -r tag target row seed job epoch cfg stats; do
  [ -n "$tag" ] || continue
  echo "=== item115 $tag ($target $row seed $seed, job $job, epoch $epoch, stats $stats, $cfg) ($(date '+%F %T')) ==="
  C=$(bash analysis/ckpt_of_job.sh "$job" "$epoch") || { echo "$tag 2 NO_CHECKPOINT" >> $OUT/status.txt; F=$((F+1)); continue; }
  if [ "$stats" = none ]; then
    N="$H: $tag ($target $row, job $job, epoch $epoch) scored as saved (no AdaBN) through the AdaBN evaluation path; procedure check against Table S1's oracle cell."
  else
    N="$H: $tag ($target $row, job $job, epoch $epoch) after full AdaBN, statistics from 1000 strided frames of the target's unperturbed TRAIN split (DATA_CONFIG_TAR, no labels)."
  fi
  WANDB_NOTES="$N" bash analysis/adabn_eval.sh "$cfg" "$C" "$stats" 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" \
    < /dev/null > "$OUT/logs/$tag.log" 2>&1
  s=$?; echo "exit $s"; echo "$tag $s $C" >> $OUT/status.txt; [ $s -eq 0 ] || F=$((F+1))
done <<< "$rows"

echo "=== item115 evaluations done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
