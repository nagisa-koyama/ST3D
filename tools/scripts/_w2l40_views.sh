#!/usr/bin/env bash
# CPU: one part of analysis/w2l40_range_views_dump.py. Usage: bash scripts/_w2l40_views.sh <part> [frames]. Do not edit while a job runs it.
set -eu
cd /home/koyama/code/ST3D/tools
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code:/home/koyama/code \
  --bind /home/koyama/code/ST3D:/root/ST3D /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif \
  bash -c "OMP_NUM_THREADS=2 PYTHONPATH=/home/koyama/code/ST3D python3 analysis/w2l40_range_views_dump.py --part $1 --out /home/koyama/data/w2l40_views --frames ${2:-200}"
