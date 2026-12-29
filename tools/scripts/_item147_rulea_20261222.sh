#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 147, CPU successor of scripts/_item147_evals_20261222.sh: rule A (Pandar64, 360 deg) for
# the PandaSet-64 rows and O_P's procedure check, Car at IoU 0.7 (and 0.5 beside), by analysis/pandaset_eval_protocols.py on
# each row's result.pkl; then the reader analysis/item147_read.py. Output in /home/koyama/data/item147/. CPU only, no W&B.
# ANALYSIS. Do not edit while a job runs it.
#   bash scripts/_item147_rulea_20261222.sh <kept targets>
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item147
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p $OUT
F=0
python3 analysis/item147_rows.py --rule_a_json P64 --kept "$@" > $OUT/rows_rulea.json || F=$((F+1))
echo "=== rule A, Car (IoU 0.7 and 0.5) ($(date '+%F %T'))"
$RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_rulea.json --iou05 \
  > $OUT/rulea_Car_${SLURM_JOB_ID:-manual}.txt || F=$((F+1))
echo "=== reader ($(date '+%F %T'))"
python3 analysis/item147_read.py --out $OUT
RD=$?
echo "=== item147 rule A / reader done: step failures $F, reader exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
