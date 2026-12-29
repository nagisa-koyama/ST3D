#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 121, after the gate PASS (39925): the Lyft-64 ring cache and kept-frame list of
# recovery v2 over every 64-beam TRAIN frame (analysis/lyft64_ring_cache.py; it first replays the gate's 200 frames at
# seed 203 and stops unless every frame's ring count, kept rings and kept share equal the gate's records). CPU only, no W&B.
# Output /home/koyama/data/lyft_rings/v2_64beam/. Do not edit while a job runs it.
#   WANDB_NOTES="CPU only, no W&B: ..." scripts/submit.sh --partition=a100,a6000_ada --cpus-per-task=8 --mem=48G \
#     --time=01:00:00 --job-name=l64cache --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
#     scripts/_item121_cache_20261213.sh
set -euo pipefail
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
OUT=${1:-/home/koyama/data/lyft_rings/v2_64beam}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== $(date '+%Y-%m-%d %H:%M %Z') on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), tool md5 $(md5sum analysis/lyft64_ring_cache.py | cut -c1-12), lyft_rings_v2 md5 $(md5sum ../pcdet/datasets/lyft/lyft_rings_v2.py | cut -c1-12), out $OUT ==="
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data \
    --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" \
    python3 analysis/lyft64_ring_cache.py --out_dir "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "=== done $(date '+%Y-%m-%d %H:%M %Z') ==="
