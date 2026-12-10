#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 98: a Lyft-40 row of the x4 IA-SSD grid (training job $1, row $2 = P / L / C1, seed 666,
# 1 GPU x 6) scored on Lyft-40 val at epoch 30, TWICE (the budget step samples and pads at random), with
# cfgs/da-ieee-access-analysis/item98/iassd-x4-pb-evalonly-on-lyft40.yaml (= the x4 Lyft-40 oracle 38489's config: its eval
# block, Lyft-40 val at rule PB's 69,632, and its MODEL). The rows' own in-run evaluation is on nuScenes val (their
# DATA_CONFIG_TAR, where C1 / L measure their density target), so the cell needs these scorings; the oracle's value is the
# mean of its in-run epoch-30 scoring and one re-scoring. Tags i98_L40_<row>_x4_s666_<job>_r<1|2>, extra tag 20261206_i98.
# Then analysis/item98_lyft_row_read.py L40 <row> <job> 38489 reads the mean.
# Usage (from ST3D/tools, inside a 1-GPU allocation):  bash scripts/_item98_lyft40_scorings_20261207.sh <train job> <row>
# SEED=667 (item 118; default 666) names the training seed in the tags.
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
SEED=${SEED:-666}
cd /home/koyama/code/ST3D/tools
J=${1:?usage: _item98_lyft40_scorings_20261207.sh <train job> <row>}
ROW=${2:?usage: _item98_lyft40_scorings_20261207.sh <train job> <row>}
CFG=cfgs/da-ieee-access-analysis/item98/iassd-x4-pb-evalonly-on-lyft40.yaml
C=$(bash analysis/ckpt_of_job.sh "$J" 30) || { echo "item98: no epoch-30 checkpoint for $J" >&2; exit 1; }
F=0
for r in 1 2; do
  tag=i98_L40_${ROW}_x4_s${SEED}_${J}_r$r
  echo "=== item98 $tag (train job $J, epoch 30, $C) ($(date '+%F %T')) ==="
  WANDB_NOTES="Item 98 (T05 §5 item 98), ANALYSIS, eval only: the x4 IA-SSD Lyft-40 row $ROW, training job $J (seed $SEED, 1 GPU x 6, rule PB) scored on Lyft-40 val, scoring $r of 2." \
    bash analysis/eval_checkpoint.sh "$CFG" "$C" "$tag" 20261206_i98 < /dev/null
  s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
done
echo "=== item98 Lyft-40 scorings of $ROW done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
