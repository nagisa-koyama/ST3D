#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 148, CPU successor of scripts/_item148_evals_20261222.sh: rule A (Pandar64, 360 deg) for
# every PandaSet-64 row that exited 0, Car at IoU 0.7 (and 0.5 beside), by analysis/pandaset_eval_protocols.py on each
# row's result.pkl; then the reader analysis/item148_read.py. Output in /home/koyama/data/item148/. CPU only, no W&B.
# ANALYSIS. Do not edit while a job runs it.
#   bash scripts/_item148_rulea_20261222.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item148
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p $OUT
F=0
python3 analysis/item148_rows.py --rule_a_json > $OUT/rows_rulea.json || F=$((F+1))
echo "=== rule A, Car (IoU 0.7 and 0.5), $(python3 -c "import json; print(len(json.load(open('$OUT/rows_rulea.json'))))") rows ($(date '+%F %T'))"
$RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_rulea.json --iou05 \
  > $OUT/rulea_Car_${SLURM_JOB_ID:-manual}.txt || F=$((F+1))
echo "=== reader ($(date '+%F %T'))"
python3 analysis/item148_read.py --out $OUT
RD=$?
echo "=== item148 rule A / reader done: step failures $F, reader exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
