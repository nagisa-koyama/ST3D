#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 115: rule A for the PandaSet rows that 38748 (scripts/_item115_rulea_20261208.sh, one
# process, 5 h limit, cancelled 2026-12-09 when 12 of 30 rows had taken 2 h) had not scored. The rows left are split into
# NPARTS parallel processes of analysis/pandaset_eval_protocols.py (same call as 38748: as_scored rule_A --iou05), merged
# with 38748's lines into $OUT/rulea_Car.txt (analysis/item115_rulea_rest.py), then the reader analysis/item115_read.py.
# 38748's own output is kept as $OUT/rulea_Car_38748.txt. CPU only, no W&B. ANALYSIS.
# Usage (from ST3D/tools, as a Slurm CPU job): NPARTS=9 bash scripts/_item115_rulea_rest_20261209.sh. Do not edit while a
# job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item115
REST=$OUT/rulea_rest
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
NPARTS=${NPARTS:-9}
mkdir -p $REST
[ -f $OUT/rulea_Car_38748.txt ] || cp $OUT/rulea_Car.txt $OUT/rulea_Car_38748.txt
rm -f $REST/part*.json $REST/part*.txt
python3 analysis/item115_rulea_rest.py split --rows_json $OUT/rows_rulea.json --done $OUT/rulea_Car_38748.txt \
  --parts $NPARTS --prefix $REST/part || exit 1
echo "=== rule A, Car, remaining rows in parallel ($(date '+%F %T'))"
PIDS=()
for J in $REST/part*.json; do
  NUMBA_NUM_THREADS=2 $RUN python3 analysis/pandaset_eval_protocols.py --protocols as_scored rule_A --rows_json $J --iou05 \
    > ${J%.json}.txt 2> ${J%.json}.err &
  PIDS+=($!)
done
F=0
for P in "${PIDS[@]}"; do wait $P || F=$((F+1)); done
echo "=== parts done: failures $F ($(date '+%F %T'))"
python3 analysis/item115_rulea_rest.py merge --rows_json $OUT/rows_rulea.json --out $OUT/rulea_Car.txt \
  --note "=== rows 38748 had not scored, scored by job ${SLURM_JOB_ID:-?} in parallel parts ($REST)" \
  $OUT/rulea_Car_38748.txt $REST/part*.txt || F=$((F+1))
cat $OUT/rulea_Car.txt
echo "=== reader ($(date '+%F %T'))"
python3 analysis/item115_read.py --out $OUT > $OUT/item115_read.txt
RD=$?
cat $OUT/item115_read.txt
echo "=== item115 rule A remainder / reader done: step failures $F, reader exit $RD ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $RD -eq 0 ]
