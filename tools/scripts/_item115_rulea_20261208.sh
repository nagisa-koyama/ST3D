#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 115, CPU successor of scripts/_item115_evals_20261208.sh (afterany): rule A for the
# PandaSet rows (Pandar64 360 deg; PandarGT in its 60-deg cone), Car at IoU 0.7 and 0.5 (--iou05), by
# analysis/pandaset_eval_protocols.py on each row's result.pkl (a missing result.pkl is skipped and the reader names the
# row); then the reader analysis/item115_read.py. Output in /home/koyama/data/item115/. CPU only, no W&B. ANALYSIS.
# Usage (from ST3D/tools, as a Slurm CPU job): bash scripts/_item115_rulea_20261208.sh. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item115
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p $OUT
F=0
python3 analysis/item115_rows.py --rule_a_json > $OUT/rows_rulea.json || F=$((F+1))
echo "=== rule A, Car (IoU 0.7 and 0.5) ($(date '+%F %T'))"
$RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_rulea.json --iou05 \
  > $OUT/rulea_Car.txt || F=$((F+1))
cat $OUT/rulea_Car.txt
echo "=== reader ($(date '+%F %T'))"
python3 analysis/item115_read.py --out $OUT > $OUT/item115_read.txt
RD=$?
cat $OUT/item115_read.txt
echo "=== item115 rule A / reader done: step failures $F, reader exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
