#!/usr/bin/env bash
# One-GPU smoke of the cross-task factor rows (experiments_md 20261212_03), no result: the swap tests, then ITERS
# iterations of each training config on ONE node (step time, target dump, the in-run evaluation on 16 frames), then the
# cross-sensor evaluation of the two reference smokes on 16 frames. Runs the LIVE worktree: leave it alone while it runs.
#   cd <worktree>/tools; WANDB_NOTES="..." scripts/submit.sh --nice=100 [...] --gres=gpu:1 --wrap="bash analysis/pcseg_xtask_smoke.sh [iters]"
# TRAIN_SUBSET=0 trains on every labelled frame (up to ITERS iterations, so the step time is measured; --subset caps
# training at 16 frames = 3 iterations), evaluates on the full val, evaluates both references again on their own val
# and on the other sensor's (the jobs of step 3) and runs the reading on the epoch-1 checkpoints, which exercises its
# checks; its terms mean nothing. CROSS=0 skips the evaluations of the references.
set -euo pipefail
ITERS=${1:-100}
SUB=--subset
[ "${TRAIN_SUBSET:-1}" = 1 ] || SUB=
REPO=$(git rev-parse --show-toplevel)
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN=(singularity exec --nv --bind /home/koyama/data/:/storage --bind "$REPO":/root/ST3D)
LOGS="$REPO/tools/logs/xtask_smoke_${SLURM_JOB_ID:-local}"
mkdir -p "$LOGS"
echo "=== $(hostname) $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted files ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${RUN[@]}" --pwd "$REPO" "$SIF" python -m pytest -q -p no:cacheprovider tests/test_pcseg_xtask_detection_swaps.py \
    | /usr/bin/grep -v 'yaml is loaded'
declare -A DIR
for c in ${CONFIGS:-p1x-64 p1x-64-a3-cone p1x-64-a4-intensity p1x-gt p1x-gt-a1-density p1x-gt-a2-intensity \
        p1x-gt-b0-identity p1x-gt-b1-lines}; do
    echo "=== $c ==="
    "${RUN[@]}" --pwd "$REPO/tools" "$SIF" python train_mtl.py --cfg_file "cfgs/pcseg/xtask/$c.yaml" --batch_size 6 \
        --epochs 1 --max_iters "$ITERS" --fix_random_seed --extra_tag smoke --run_name "smoke-xtask-$c" $SUB \
        2>&1 | tee "$LOGS/$c.txt" | /usr/bin/grep -v 'yaml is loaded' | tail -n 40
    DIR[$c]=$(sed -n 's/^W&B run directory: //p' "$LOGS/$c.txt" | tail -n 1)
    [ -n "${DIR[$c]}" ] || { echo "no W&B run directory for $c" >&2; exit 3; }
done
[ "${CROSS:-1}" = 1 ] || { echo "=== pcseg_xtask_smoke finished (no cross-sensor evaluation) ==="; exit 0; }
OUT=/storage/pcseg/xtask/smoke_${SLURM_JOB_ID:-local}
EVALS=()
for pair in "R_64 p1x-64 p1x-64-on-gt" "R_gt p1x-gt p1x-gt-on-64"; do
    set -- $pair
    [ -n "${DIR[$2]:-}" ] || continue
    for c in "$2" "$3"; do
        echo "=== $c (checkpoint of $2) ==="
        "${RUN[@]}" --pwd "$REPO/tools" "$SIF" python analysis/pcseg_mtl_eval.py --cfg_file "cfgs/pcseg/xtask/$c.yaml" \
            --ckpt "${DIR[$2]}/ckpt/checkpoint_epoch_1.pth" --out_dir "$OUT/$c" --arms target $SUB 2>&1 \
            | /usr/bin/grep -v 'yaml is loaded' | tail -n 15
    done
    EVALS+=(--eval "$1" "/home/koyama/data${OUT#/storage}/$2" "/home/koyama/data${OUT#/storage}/$3")
done
if [ -z "$SUB" ] && [ ${#EVALS[@]} = 8 ]; then
    ROWARGS=()
    for r in "R_gt p1x-gt" "a1 p1x-gt-a1-density" "a2 p1x-gt-a2-intensity" "b0 p1x-gt-b0-identity" \
             "b1 p1x-gt-b1-lines" "R_64 p1x-64" "a3 p1x-64-a3-cone" "a4 p1x-64-a4-intensity"; do
        set -- $r
        [ -n "${DIR[$2]:-}" ] && ROWARGS+=(--row "$1" "/home/koyama/data${DIR[$2]#/storage}")
    done
    echo "=== reading (epoch 1: exercises the checks, the terms mean nothing) ==="
    "${RUN[@]}" --pwd "$REPO/tools" "$SIF" python analysis/pcseg_xtask_read.py "${ROWARGS[@]}" "${EVALS[@]}" \
        --epochs 1 --out "/home/koyama/data${OUT#/storage}/reading_epoch1.json"
fi
echo "=== pcseg_xtask_smoke finished ==="
