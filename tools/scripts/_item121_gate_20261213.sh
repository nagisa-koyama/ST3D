#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 121: the Lyft-64 ring-recovery gate with v2 (analysis/lyft64_rings_v2.py gate). CPU only.
#   repro  seed 202 (v1's gate frames, the development set) with v1 and v2 through the per-frame code: G1-G3 must equal
#          gate202_v1_repro.json / gate202_v2_check.json (the code check before the fresh gate)
#   fresh  seed 203, v2, 200 fresh frames: the item 121 verdict (every bar on all frames and on frames outside the
#          development set). Run on --partition=a100 (G4 is machine-dependent).
# Output /home/koyama/data/lyft_rings/v2_gate/. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
D=/home/koyama/data/lyft_rings/v2_gate
mkdir -p $D
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== $(date '+%Y-%m-%d %H:%M %Z') on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), tool md5 $(md5sum analysis/lyft64_rings_v2.py | cut -c1-12), lyft_rings_v2 md5 $(md5sum ../pcdet/datasets/lyft/lyft_rings_v2.py | cut -c1-12) ==="
run() { singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data \
          --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" python3 analysis/lyft64_rings_v2.py gate "$@"; }
case ${1:?repro | fresh} in
  repro) run --seed 202 --variant v1 --out $D/gate202_v1_perframe.json && run --seed 202 --variant v2 --out $D/gate202_v2_perframe.json;;
  fresh) run --seed 203 --variant v2 --out $D/gate203_v2.json;;
  *) echo "unknown mode $1" >&2; exit 2;;
esac
