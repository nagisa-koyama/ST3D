#!/usr/bin/env bash
# One-GPU smoke of the SpUNet multi-task rows (experiments_md 20261230_02 §5): the GPU tests, then 150 steps of the
# segmentation row, the joint row and the detection-only row on ONE node, so the step times compare. The joint row also runs
# the scoring of both tasks on both sensors. It runs a copy of the worktree taken when the job starts.
#   cd <worktree>/tools; WANDB_NOTES="..." scripts/submit.sh --nice=100 [...] --wrap="bash analysis/pcseg_mtl_spunet_smoke.sh [batch]"
# TESTS=gpu runs the GPU tests only (the CPU ones belong to the gate).
set -euo pipefail
BATCH=${1:-6}                    # 6 = one GPU's share of the recipe's 12 on two
SRC=$(git rev-parse --show-toplevel)
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
OUT=${OUT:-/home/koyama/data/pcseg/mtl/spunet_smoke_${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
echo "=== $(hostname) $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted files ==="
SCRATCH=/local_cache/${SLURM_JOB_ID:-none}
if [ -d "$SCRATCH" ] && [ -w "$SCRATCH" ]; then COPY=$SCRATCH/code; else COPY=$OUT/code; fi
mkdir -p "$COPY"
trap 'rm -rf "$COPY"' EXIT
rsync -a --exclude=.git --exclude=/output --exclude=/tools/logs --exclude=__pycache__ "$SRC/" "$COPY/"
REPO=/home/koyama/code/ST3D         # the copy is bound over it, as run_seg.sh does
RUN=(singularity exec --nv --bind /home/koyama/data/:/storage --bind "$COPY":"$REPO" --bind "$COPY":/root/ST3D)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${RUN[@]}" --pwd "$REPO" "$SIF" python -m pytest -q -s -p no:cacheprovider tests/test_pcseg_mtl_spunet.py tests/test_pcseg_core.py -k "${TESTS:-test}" \
    | /usr/bin/grep -v 'yaml is loaded'
COMMON=(--cfg_file cfgs/pcseg/mtl/spunet-p64-smoke.yaml --batch_size "$BATCH" --fix_random_seed)
echo "=== segmentation row ==="
"${RUN[@]}" --pwd "$REPO/tools" "$SIF" python train_seg.py "${COMMON[@]}" --no_wandb --out_dir "$OUT/seg"
echo "=== joint row ==="
"${RUN[@]}" --pwd "$REPO/tools" "$SIF" python train_mtl_spunet.py --task joint --score cfgs/pcseg/mtl/spunet-gt-smoke.yaml \
    "${COMMON[@]}" --no_wandb --out_dir "$OUT/joint"
echo "=== detection-only row ==="
"${RUN[@]}" --pwd "$REPO/tools" "$SIF" python train_mtl_spunet.py --task det "${COMMON[@]}" --no_wandb --out_dir "$OUT/det"
echo "=== the joint checkpoint scored again ==="
"${RUN[@]}" --pwd "$REPO/tools" "$SIF" python train_mtl_spunet.py --task joint --eval_only "${COMMON[@]}" \
    --ckpt "$OUT/joint/ckpt/checkpoint_epoch_1.pth" --out_dir "$OUT/again"
"${RUN[@]}" --pwd "$REPO/tools" "$SIF" python - "$OUT" <<'PY'
import json, sys
a, b = (json.load(open('%s/%s/score/spunet-p64-smoke/metrics.json' % (sys.argv[1], d))) for d in ('joint', 'again'))
keys = [k for k in a if isinstance(a[k], float) and k != 'seconds' and a[k] == a[k]]
worst = max(keys, key=lambda k: abs(a[k] - b[k]))
print('scored twice: %d numbers, largest difference %.4g (%s)' % (len(keys), abs(a[worst] - b[worst]), worst))
assert abs(a[worst] - b[worst]) < 0.05
PY
echo "=== pcseg_mtl_spunet_smoke finished ==="
