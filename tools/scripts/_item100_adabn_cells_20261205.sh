#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 100 (the paper session relaying its user's 「実行」, 2026-12-05; this session's user
# approved the launch; design fixed in T05 before any number): tab:latden's three AdaBN cells never measured, scored exactly
# as item 42a scored the other targets (scripts/_item42a_evals_20261108.sh): analysis/adabn_eval.sh <cfg> <ckpt> target 1.0,
# statistics from 1,000 strided frames of the target's unperturbed TRAIN split. Rows: analysis/item100_adabn_rows.py
# (tests/test_item100_adabn_rows.py). The first row of each part is the procedure check (`--stats none`, O seed 666).
# Usage (from ST3D/tools, inside a 1-GPU allocation): bash scripts/_item100_adabn_cells_20261205.sh Y   (Lyft-64)
#                                                     bash scripts/_item100_adabn_cells_20261205.sh G   (PandarGT; rule A by
#                                                     a CPU successor)
# Each row logs its own exit status; the next row runs regardless; exit 1 if any row failed. Do not edit while a job runs
# it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -gt 0 ] || { echo "usage: _item100_adabn_cells_20261205.sh <Y|G> ..." >&2; exit 2; }
H="Item 100 (T05 §5 item 100; item 42a's procedure on Lyft-64 / PandarGT), labelled ANALYSIS, eval-only"
declare -A TGT=([Y]="Lyft-64 val (all objects)" [G]="PandarGT (flash) val (rule A in the cone by the CPU successor)")
F=0
for part in "$@"; do
  rows=$(python3 analysis/item100_adabn_rows.py --rows "$part") || { echo "item100: no rows for part $part"; F=$((F+1)); continue; }
  while read -r tag cfg job epoch stats; do
    [ -n "$tag" ] || continue
    echo "=== item100 $part $tag (train job $job, epoch $epoch, stats $stats, $cfg) ($(date '+%F %T')) ==="
    C=$(bash analysis/ckpt_of_job.sh "$job" "$epoch") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); continue; }
    echo "checkpoint $C"
    if [ "$stats" = none ]; then
      N="$H: procedure check, $tag (train job $job, epoch $epoch) on ${TGT[$part]} WITHOUT AdaBN through the AdaBN evaluation path; must reproduce the value on record within 0.05."
    else
      N="$H: $tag (train job $job, epoch $epoch) on ${TGT[$part]} after full AdaBN, statistics from 1000 strided frames of the target's unperturbed TRAIN split (DATA_CONFIG_TAR, no labels). lattice = L - P, density = O - C1, paired by seed."
    fi
    WANDB_NOTES="$N" bash analysis/adabn_eval.sh "$cfg" "$C" "$stats" 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" < /dev/null
    s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
  done <<< "$rows"
done
echo "=== item100 done: parts $* failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
