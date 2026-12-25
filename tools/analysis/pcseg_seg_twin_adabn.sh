#!/usr/bin/env bash
# Score the 8 segmentation-only rows of experiments_md 20261213_01 (the second network) as trained and with the target
# sensor's normalization statistics (experiments_md 20261226_01 §3). One GPU, no training, inside a Slurm job:
#   sbatch ... --wrap="bash analysis/pcseg_seg_twin_adabn.sh"        from <worktree>/tools
# A row whose target_adabn/arm.json exists is skipped, so a job that died is resubmitted as it is.
set -euo pipefail
OUT=${OUT:-pcseg/xtask/segonly_adabn_s666}
WB=/home/koyama/data/wandb
export ENTRY=analysis/pcseg_mtl_eval.py BATCH=6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
FAILED=0
while read -r row cfg run; do
    if [ -f "/home/koyama/data/$OUT/$row/target_adabn/arm.json" ]; then echo "have $row"; continue; fi
    ckpt=$(ls "$WB"/run-*-"$run"/files/ckpt/checkpoint_epoch_115.pth)
    [ "$(echo "$ckpt" | wc -l)" = 1 ] || { echo "not one checkpoint for $row: $ckpt" >&2; exit 2; }
    echo "=== $row $cfg $ckpt"
    bash scripts/run_seg.sh "cfgs/pcseg/xtask/$cfg.yaml" 20261226_segonly_adabn "ada-$cfg-s666" \
        --ckpt "/storage${ckpt#/home/koyama/data}" --out_dir "/storage/$OUT/$row" --arms target target_adabn \
        --stats_frames 1200 < /dev/null || { echo "FAILED $row"; FAILED=1; }
done <<'ROWS'
R_gt p1x-gt-segonly 2v4qyw1z
a1 p1x-gt-a1-density-segonly u7uyq451
a2 p1x-gt-a2-intensity-segonly dxflmsfn
b0 p1x-gt-b0-identity-segonly c4xfjkba
b1 p1x-gt-b1-lines-segonly 5ktyuf7n
R_64 p1x-64-segonly rp6optmt
a3 p1x-64-a3-cone-segonly z1dv0k43
a4 p1x-64-a4-intensity-segonly yzujkox3
ROWS
exit $FAILED
