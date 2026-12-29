#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 113, CPU successor of scripts/_item113_evals_20261208.sh: rule A for the PandaSet rows
# of the given parts (Pandar64 360 deg; PandarGT in the 60-deg cone), Car at IoU 0.7 and 0.5 (--iou05) and Pedestrian at
# 0.5, by analysis/pandaset_eval_protocols.py on each row's result.pkl; then the reader analysis/item113_read.py over
# every part on disk. Output in /home/koyama/data/item113/. CPU only, no W&B. ANALYSIS.
# Usage (from ST3D/tools, as a Slurm CPU job): bash scripts/_item113_rulea_20261208.sh C [P G S N]
# A part without PandaSet rows (K, W, T) needs no rule A; the reader still reads it. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item113
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p $OUT
F=0
P=()
for part in "$@"; do case $part in P|G|C|S|N) P+=("$part");; esac; done
if [ ${#P[@]} -gt 0 ]; then
  K=$(IFS=; echo "${P[*]}")
  python3 analysis/item113_rows.py --rule_a_json "${P[@]}" > $OUT/rows_$K.json || F=$((F+1))
  echo "=== rule A, Car (IoU 0.7 and 0.5), parts ${P[*]} ($(date '+%F %T'))"
  $RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_$K.json --iou05 \
    > $OUT/rulea_Car_$K.txt || F=$((F+1))
  echo "=== rule A, Pedestrian (IoU 0.5), parts ${P[*]} ($(date '+%F %T'))"
  $RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $OUT/rows_$K.json \
    --cls Pedestrian > $OUT/rulea_Pedestrian_$K.txt || F=$((F+1))
fi
echo "=== reader ($(date '+%F %T'))"
$RUN python3 analysis/item113_read.py --out $OUT > $OUT/item113_read.txt
RD=$?
cat $OUT/item113_read.txt
echo "=== item113 rule A / reader done: step failures $F, reader exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
