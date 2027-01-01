#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 191, CPU successor of scripts/_item191_evals_20270101.sh: rule A for the PandaSet rows of parts B and C, then the reader
# analysis/item191_read.py. As scripts/_item122_rulea_20261213.sh. CPU only, no W&B. ANALYSIS. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item191
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p $OUT
F=0
python3 analysis/item191_rows.py --rule_a_json B C > $OUT/rows_BC.json || F=$((F+1))
echo "=== rule A, Car (IoU 0.7 and 0.5) ($(date '+%F %T'))"
$RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_BC.json --iou05 \
  > $OUT/rulea_Car_B.txt || F=$((F+1))
echo "=== rule A, Pedestrian (IoU 0.5) ($(date '+%F %T'))"
$RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_BC.json \
  --cls Pedestrian > $OUT/rulea_Pedestrian_B.txt || F=$((F+1))
echo "=== reader ($(date '+%F %T'))"
$RUN python3 analysis/item191_read.py --out $OUT > $OUT/item191_read.txt
RD=$?
cat $OUT/item191_read.txt
echo "=== item191 rule A / reader done: step failures $F, reader exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
