#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 149: ring caches of Lyft VAL for rule B through the lattice, CPU only (a Slurm CPU job).
# Both builders with --split val, in parallel: each first rebuilds 200 strided TRAIN frames and compares them with its stored
# train cache (n, crc32, counts exactly; ring elevations within 1e-6 deg), the 64-beam one also replays its gate; nothing is
# written otherwise. Outputs /home/koyama/data/lyft_rings/v2_{40,64}beam_val/ (cache, kept list, per-frame records, summary).
#   bash scripts/_item149_valcaches_20261222.sh          (from ST3D/tools). Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
OUT=/home/koyama/data/lyft_rings
echo "=== item 149 val ring caches; live HEAD $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
OMP_NUM_THREADS=1 $RUN python3 analysis/lyft40_ring_cache_v2.py --split val --out_dir $OUT/v2_40beam_val --workers ${W40:-8} \
  > $OUT/v2_40beam_val.log 2>&1 &
P40=$!
OMP_NUM_THREADS=1 $RUN python3 analysis/lyft64_ring_cache.py --split val --out_dir $OUT/v2_64beam_val --workers ${W64:-8} \
  > $OUT/v2_64beam_val.log 2>&1 &
P64=$!
wait $P40; R40=$?
wait $P64; R64=$?
for p in 40 64; do
  echo "--- Lyft-$p ($OUT/v2_${p}beam_val.log)"
  /usr/bin/grep -h "REPRODUCE\|GATE REPLAY\|beam val frames\|SUMMARY\|Traceback\|Error" $OUT/v2_${p}beam_val.log | cut -c1-600
done
echo "=== item 149 val ring caches done: 40-beam exit $R40, 64-beam exit $R64 ($(date '+%F %T')) ==="
[ $R40 -eq 0 ] && [ $R64 -eq 0 ]
