#!/usr/bin/env bash
# One-GPU smoke of the joint and segmentation-only twins (experiments_md 20261213_01), no result: the tests (GPU ones
# included), then ITERS iterations of each config on every labelled training frame (step time, target dump), the
# in-run evaluation on the full val, and the own-val and cross-sensor evaluations of the four references. Runs the
# LIVE worktree: leave it alone while it runs. The reading runs on these epoch-1 checkpoints as a separate CPU job
# (READ=1 here runs it at the end instead); its terms mean nothing.
#   cd <worktree>/tools; OMP_NUM_THREADS=1 ... WANDB_NOTES="..." scripts/submit.sh --nice=100 [...] --gres=gpu:1 \
#       --wrap="bash analysis/pcseg_xtask_joint_smoke.sh [iters]"
# Writes <OUT>/rows.txt and <OUT>/evals.txt, the arguments of the reading.
# TRAIN_GROUPS="S" trains only that group; REUSE=<rows.txt of an earlier smoke> takes the other group's run directories
# from there (40000 stopped after its J rows; the rerun trains S only).
set -euo pipefail
ITERS=${1:-150}
REPO=$(git rev-parse --show-toplevel)
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN=(singularity exec --nv --bind /home/koyama/data/:/storage --bind "$REPO":/root/ST3D)
LOGS="$REPO/tools/logs/xtask_joint_smoke_${SLURM_JOB_ID:-local}"
OUT=/storage/pcseg/xtask/joint_smoke_${SLURM_JOB_ID:-local}
HOST_OUT="/home/koyama/data${OUT#/storage}"
mkdir -p "$LOGS" "$HOST_OUT"
echo "=== $(hostname) $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted files ==="
echo "=== threads: OMP ${OMP_NUM_THREADS:-unset} OPENBLAS ${OPENBLAS_NUM_THREADS:-unset} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${RUN[@]}" --pwd "$REPO" "$SIF" python -m pytest -q -p no:cacheprovider tests/test_pcseg_xtask_joint.py \
    tests/test_pcseg_xtask_joint_read.py tests/test_pcseg_mtl_model.py tests/test_pcseg_mtl_data.py \
    | /usr/bin/grep -v 'yaml is loaded'
ROWS="R_gt:p1x-gt a1:p1x-gt-a1-density a2:p1x-gt-a2-intensity b0:p1x-gt-b0-identity b1:p1x-gt-b1-lines \
      R_64:p1x-64 a3:p1x-64-a3-cone a4:p1x-64-a4-intensity"
: > "$HOST_OUT/rows.txt"
declare -A DIR
TRAIN_GROUPS=${TRAIN_GROUPS:-J S}
if [ -n "${REUSE:-}" ]; then
    while read -r flag g r d; do
        case " $TRAIN_GROUPS " in *" $g "*) continue;; esac
        [ "$flag" = --row ] && [ -d "$d" ] || { echo "REUSE: bad line '$flag $g $r $d'" >&2; exit 3; }
        DIR[$g$r]=/storage${d#/home/koyama/data}
        echo "--row $g $r $d" >> "$HOST_OUT/rows.txt"
    done < "$REUSE"
fi
for g in $TRAIN_GROUPS; do
    t=joint; [ $g = S ] && t=segonly
    for rc in $ROWS; do
        r=${rc%%:*}; c=${rc#*:}-$t
        echo "=== $g $r $c ==="
        "${RUN[@]}" --pwd "$REPO/tools" "$SIF" python train_mtl.py --cfg_file "cfgs/pcseg/xtask/$c.yaml" \
            --batch_size 6 --epochs 1 --max_iters "$ITERS" --fix_random_seed --extra_tag smoke \
            --run_name "smoke-xtask-$c" 2>&1 | tee "$LOGS/$c.txt" | /usr/bin/grep -v 'yaml is loaded' | tail -n 45
        DIR[$g$r]=$(sed -n 's/^W&B run directory: //p' "$LOGS/$c.txt" | tail -n 1)
        [ -n "${DIR[$g$r]}" ] || { echo "no W&B run directory for $c" >&2; exit 3; }
        echo "--row $g $r /home/koyama/data${DIR[$g$r]#/storage}" >> "$HOST_OUT/rows.txt"
    done
done
: > "$HOST_OUT/evals.txt"
for g in J S; do
    t=joint; [ $g = S ] && t=segonly
    for pair in "R_64 p1x-64 p1x-64-$t-on-gt" "R_gt p1x-gt p1x-gt-$t-on-64"; do
        set -- $pair
        for c in "$2-$t" "$3"; do
            echo "=== $c (checkpoint of $g $1) ==="
            "${RUN[@]}" --pwd "$REPO/tools" "$SIF" python analysis/pcseg_mtl_eval.py \
                --cfg_file "cfgs/pcseg/xtask/$c.yaml" --ckpt "${DIR[$g$1]}/ckpt/checkpoint_epoch_1.pth" \
                --out_dir "$OUT/$g/$c" --arms target 2>&1 | /usr/bin/grep -v 'yaml is loaded' | tail -n 25
        done
        echo "--eval $g $1 $HOST_OUT/$g/$2-$t $HOST_OUT/$g/$3" >> "$HOST_OUT/evals.txt"
    done
done
if [ "${READ:-0}" = 1 ]; then
    echo "=== reading (epoch 1: exercises the checks, the terms mean nothing) ==="
    "${RUN[@]}" --pwd "$REPO/tools" "$SIF" python analysis/pcseg_xtask_joint_read.py $(cat "$HOST_OUT/rows.txt") \
        $(cat "$HOST_OUT/evals.txt") --epochs 1 --out "$HOST_OUT/reading_epoch1.json"
fi
echo "=== pcseg_xtask_joint_smoke finished ==="
