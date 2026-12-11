#!/usr/bin/env bash
# One-GPU smoke of the multi-task rows (experiments_md 20261211_01): the GPU tests first, then a few iterations of each
# config on ONE node, so the step times compare. Runs the LIVE worktree: leave it alone while this runs.
#   cd <worktree>/tools; WANDB_NOTES="..." scripts/submit.sh --nice=100 [...] --wrap="bash analysis/pcseg_mtl_smoke.sh [iters]"
# CONFIGS="det-xyz occ-xyz" picks the configs; the occupancy row needs its teacher (analysis/pcseg_occ_shape_build.py).
set -euo pipefail
ITERS=${1:-150}
REPO=$(git rev-parse --show-toplevel)
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN=(singularity exec --nv --bind /home/koyama/data/:/storage --bind "$REPO":/root/ST3D)
echo "=== $(hostname) $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted files ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${RUN[@]}" --pwd "$REPO" "$SIF" python -m pytest -q -s -p no:cacheprovider tests/test_pcseg_mtl_model.py tests/test_pcseg_mtl_grads.py \
    tests/test_pcseg_mtl_occ.py \
    | /usr/bin/grep -v 'yaml is loaded'
for c in ${CONFIGS:-det-xyz det-map joint-map joint-map-pcgrad}; do
    echo "=== $c ==="
    "${RUN[@]}" --pwd "$REPO/tools" "$SIF" python train_mtl.py --cfg_file cfgs/pcseg/mtl/p64-gt-$c.yaml --batch_size 6 \
        --epochs 1 --max_iters "$ITERS" --fix_random_seed --extra_tag smoke --run_name "smoke-mtl-$c" ${EXTRA:-}
done
echo "=== pcseg_mtl_smoke finished ==="
