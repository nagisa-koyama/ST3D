#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 118: the seed-667 x4 IA-SSD Waymo rows P ($1) and L ($2) scored as trained and under full
# AdaBN by item 109's driver, into /home/koyama/data/item118/adabn/waymo. A row whose `none` scoring misses item 109's check
# (analysis/item118_read.py --adabn-misses) is drawn once more (_d2), as item 109 declared. ANALYSIS: the statistics read no label.
# From ST3D/tools, inside a 1-GPU allocation on a6000_ada / a6000. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
D=/home/koyama/data/item118
export JOBS="P=${1:?usage: _item118_adabn_waymo_20261210.sh <P job> <L job>} L=${2:?}" SEED=667 OUT_ROOT=$D/adabn
ROWS="P L" bash scripts/_item109_iassd_adabn_20261207.sh waymo
M=$(python3 analysis/item118_read.py --adabn-misses $D) || { echo "item118: the check did not run" >&2; exit 1; }
echo "=== rows whose none scoring misses: '${M}'"
[ -z "$M" ] || ROWS="$M" SCORINGS=none SUFFIX=_d2 bash scripts/_item109_iassd_adabn_20261207.sh waymo
