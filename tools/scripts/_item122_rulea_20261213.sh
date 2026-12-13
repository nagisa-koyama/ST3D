#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 122, CPU successor of scripts/_item122_evals_20261213.sh: rule A for part B's PandaSet
# rows (Pandar64 360 deg; PandarGT in the 60-deg cone), Car at IoU 0.7 and 0.5 (--iou05) and Pedestrian at 0.5, by
# analysis/pandaset_eval_protocols.py on each row's result.pkl; then the reader analysis/item122_read.py (LN values from item
# 113's readings). Output in /home/koyama/data/item122/. CPU only, no W&B. ANALYSIS. Do not edit while a job runs it.
#   bash scripts/_item122_rulea_20261213.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item122
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p $OUT
F=0
python3 analysis/item122_rows.py --rule_a_json B > $OUT/rows_B.json || F=$((F+1))
echo "=== rule A, Car (IoU 0.7 and 0.5) ($(date '+%F %T'))"
$RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_B.json --iou05 \
  > $OUT/rulea_Car_B.txt || F=$((F+1))
echo "=== rule A, Pedestrian (IoU 0.5) ($(date '+%F %T'))"
$RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_B.json \
  --cls Pedestrian > $OUT/rulea_Pedestrian_B.txt || F=$((F+1))
echo "=== reader ($(date '+%F %T'))"
$RUN python3 analysis/item122_read.py --out $OUT > $OUT/item122_read.txt
RD=$?
cat $OUT/item122_read.txt
echo "=== item122 rule A / reader done: step failures $F, reader exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
