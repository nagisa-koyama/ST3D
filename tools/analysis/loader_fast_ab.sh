#!/bin/bash
# Same-node A/B of the exact loader speed-ups (pcdet/datasets/loader_fast.py; experiments_md 20261205_02; user 2026-12-06
# 「走らせる」): one 2-GPU allocation, two train.py processes started together, one per GPU and each on its own half of
# the job's CPUs, ST3D_LOADER_FAST=0 on GPU 0 and =1 on GPU 1, both for MINUTES, then the mean s/it of each over the
# same window (from WARMUP_S of its own epoch-0 bar to its last line).
#
# Why concurrent and not one after the other on one GPU: the second run would read sweep / point files the first one
# just pulled into the node's page cache, and the cold NFS read is what one of the speed-ups targets. Run together,
# both see the same node load and the same cache. The two use different seeds (666 off, 667 on) so their frame orders
# differ; whichever reads a file first warms it for the other, which favours the slower process, so the measured
# gain errs low.
#
#   sbatch ... --gres=gpu:2 --cpus-per-task=<2 x production CPUs> analysis/loader_fast_ab.sh <cfg> <minutes> [train args]
#
# Writes /home/koyama/data/speedup/ab/<jobid>_<config>/{off,on}.log (one job may run several configs in turn) and prints one RESULT line per variant plus RATIO.
set -u
CFG=${1:?cfg}
MINUTES=${2:?minutes}
EXTRA=("${@:3}")
WARMUP_S=${WARMUP_S:-300}
REPO=/home/koyama/code/ST3D
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
NAME=$(basename "$CFG" .yaml | sed 's/^centerpoint-//')
OUT=/home/koyama/data/speedup/ab/${SLURM_JOB_ID}_${NAME}
mkdir -p "$OUT"

if [ -d "/local_cache/${SLURM_JOB_ID}" ] && [ -w "/local_cache/${SLURM_JOB_ID}" ]; then
    SCRATCH=/local_cache/${SLURM_JOB_ID}
else
    SCRATCH=/tmp/st3d_ab_${SLURM_JOB_ID}
    trap 'rm -rf "/tmp/st3d_ab_${SLURM_JOB_ID}"' EXIT
fi
SNAP=$SCRATCH/ST3D
mkdir -p "$SNAP"
rsync_rc=0
rsync -a --exclude='/output/' --exclude='/wandb/' --exclude='/build/' --exclude='tools/wandb/' --exclude='tools/logs/' \
    --exclude='*.sif' --exclude='.nfs*' --exclude='pcdet.egg-info/' "$REPO/" "$SNAP/" || rsync_rc=$?
if [ "$rsync_rc" -ne 0 ] && [ "$rsync_rc" -ne 24 ]; then echo "snapshot failed: rsync $rsync_rc" >&2; exit 1; fi
echo "=== code frozen at $(git -C "$REPO" rev-parse --short HEAD) -> $SNAP on $(hostname -s) ==="
[ -f "$SNAP/pcdet/datasets/loader_fast.py" ] || { echo "no loader_fast.py in the snapshot" >&2; exit 1; }

# the job's CPUs, split in two halves
expand() { local p i out=(); IFS=',' read -ra parts <<< "$1"; for p in "${parts[@]}"; do
    if [[ $p == *-* ]]; then for ((i=${p%-*}; i<=${p#*-}; i++)); do out+=("$i"); done; else out+=("$p"); fi; done
    echo "${out[@]}"; }
read -ra CPUS <<< "$(expand "$(awk '/^Cpus_allowed_list/{print $2}' /proc/self/status)")"
H=$(( ${#CPUS[@]} / 2 ))
CPU_OFF=$(IFS=,; echo "${CPUS[*]:0:$H}")
CPU_ON=$(IFS=,; echo "${CPUS[*]:$H}")
echo "=== ${#CPUS[@]} CPUs: off on [$CPU_OFF] GPU 0, on on [$CPU_ON] GPU 1; $MINUTES min each, window from ${WARMUP_S} s ==="

run() {  # variant fast gpu cpus seed
    SINGULARITYENV_ST3D_LOADER_FAST=$2 SINGULARITYENV_CUDA_VISIBLE_DEVICES=$3 \
    timeout --signal=TERM --kill-after=60 "${MINUTES}m" taskset -c "$4" singularity exec --nv \
        --bind /home/koyama/data/:/storage --bind "$SNAP":/home/koyama/code/ST3D --bind "$SNAP":/root/ST3D \
        --pwd /home/koyama/code/ST3D/tools "$SIF" \
        python train.py --cfg_file "$CFG" --batch_size 6 --fix_random_seed --seed "$5" \
            --run_name "ldfastab_${1}_${NAME}" --extra_tag "ldfastab_${SLURM_JOB_ID}_$1" \
            ${EXTRA[@]+"${EXTRA[@]}"} > "$OUT/$1.log" 2>&1
}
run off 0 0 "$CPU_OFF" 666 &
P_OFF=$!
run on 1 1 "$CPU_ON" 667 &
P_ON=$!
wait $P_OFF $P_ON

rate() {  # log -> "iterations seconds s_per_it" over [WARMUP_S, last] of the epoch-0 train bar
    tr '\r' '\n' < "$1" | /usr/bin/grep -oE '^train: .* [0-9]+/[0-9]+ \[[0-9:]+<' \
    | sed -E 's/.* ([0-9]+)\/[0-9]+ \[([0-9:]+)<$/\1 \2/' \
    | awk -v w="$WARMUP_S" '{n = split($2, a, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + a[i];
        if (s < prev) exit; prev = s;
        if (s >= w && !started) {i0 = $1; s0 = s; started = 1} if (started) {i1 = $1; s1 = s}}
        END {if (started && i1 > i0) printf "%d %d %.4f", i1 - i0, s1 - s0, (s1 - s0) / (i1 - i0); else print "0 0 nan"}'
}
for v in off on; do
    read -r it sec spi <<< "$(rate "$OUT/$v.log")"
    run_id=$(/usr/bin/grep -oE 'run-[0-9]{8}_[0-9]{6}-[0-9a-z]+' "$OUT/$v.log" | head -1 | sed 's/.*-//')
    echo "RESULT variant=$v cfg=$CFG node=$(hostname -s) iterations=$it seconds=$sec s_per_it=$spi wandb=$run_id"
    eval "SPI_$v=$spi"
done
awk -v a="$SPI_off" -v b="$SPI_on" 'BEGIN {if (a > 0 && b > 0) printf "RATIO off/on = %.3f (above 1: the speed-ups are faster)\n", a / b; else print "RATIO n/a"}'
