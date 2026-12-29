#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 140 (design fixed in T05 2026-12-21 00:04 JST, before any score): the Lyft-40 and Lyft-64
# lattice runs (P 30312 / 30363, P_L64 39935 / 39939) and equal-density runs (L_L40 32273 / 32274, L_L64 39937 / 39941) scored
# on nuScenes val under full AdaBN (stats `target`, 1,000 TRAIN frames), epoch 30, inside one 1-GPU allocation, for Fig. 5's
# per-layer view (bn_gap.json). L_40 rows go through their own training configs (1.75), L_64 rows through item 137's twins
# (rule G 2.10): the configs behind the manuscript's as-trained values.
# Rows and tags from analysis/make_item140_rows.py --rows; the first four rows are the procedure checks (P 30312 / L_L40 32273
# own configs against their in-run 31.1454 / 28.6154, P_L64 39935 through its twin against 41336's 24.6740, O_L64 31976 under
# AdaBN against item 135's 13.7202). Each row resolves its checkpoint from the training job's log (analysis/ckpt_of_job.sh),
# writes its own folder (--extra_tag and --eval_tag = the row's tag), logs its exit status, and the next row runs regardless;
# exit 1 if any row failed. Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
H="Item 140 (T05 §5 item 140), labelled ANALYSIS, eval-only, nothing trained"
F=0
row() {  # tag cfg job epoch stats
  echo "=== item140 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4, stats $5), a Lyft lattice / equal-density run on nuScenes for Fig. 5's per-layer view; readings fixed in T05 item 140." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
rows=$(python3 analysis/make_item140_rows.py --rows) || { echo "item140: no rows"; exit 2; }
while read -r tag cfg job epoch stats; do
  [ -n "$tag" ] || continue
  row "$tag" "$cfg" "$job" "$epoch" "$stats"
done <<< "$rows"
echo "=== item140 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
