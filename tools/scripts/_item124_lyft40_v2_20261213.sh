#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 124: ring recovery v2 on Lyft's 40-beam platform, v1's gate (G1-G4, N = 40). CPU only,
# no W&B. Output /home/koyama/data/lyft_rings/v2_40beam/. Steps, each stops the job on failure:
#   1. repro: v1 run 2 through analysis/lyft40_rings_v2_gate.py at seed 202 equals the published 40-beam block (job 28040);
#   2. gate: seed 204 (fresh), v1 run 2 and v2-40 on the same 200 frames, the verdict v2-40's;
#   3. all: v2-40 over every 40-beam TRAIN frame against the v1 cache's records (run whatever the verdict, reported beside).
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/lyft_rings/v2_40beam
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif"
mkdir -p $OUT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== item124 on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), tool md5 $(md5sum analysis/lyft40_rings_v2_gate.py | cut -c1-12), v2 md5 $(md5sum ../pcdet/datasets/lyft/lyft_rings_v2.py | cut -c1-12) ($(date '+%F %T'))"
$RUN python3 analysis/lyft40_rings_v2_gate.py repro --out $OUT/repro202.json > $OUT/repro202.log 2>&1 || { tail -3 $OUT/repro202.log; echo "repro failed"; exit 1; }
tail -2 $OUT/repro202.log | cut -c1-300
echo "=== gate ($(date '+%F %T'))"
$RUN python3 analysis/lyft40_rings_v2_gate.py gate --seed 204 --out $OUT/gate204.json > $OUT/gate204.log 2>&1 || { tail -3 $OUT/gate204.log; exit 2; }
/usr/bin/grep -E '^(40 GATE|v1 frames|VERDICT)' $OUT/gate204.log | cut -c1-3000
echo "=== all 40-beam frames ($(date '+%F %T'))"
$RUN python3 analysis/lyft40_rings_v2_gate.py all --out $OUT/all_v2_40beam.json --workers 8 > $OUT/all.log 2>&1 || { tail -3 $OUT/all.log; exit 3; }
/usr/bin/grep -E '^ALL' $OUT/all.log | cut -c1-3000
echo "=== item124 done ($(date '+%F %T'))"
