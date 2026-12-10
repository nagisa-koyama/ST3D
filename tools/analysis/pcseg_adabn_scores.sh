#!/usr/bin/env bash
# Score a list of pcseg checkpoints with AdaBN (experiments_md episodes/20261210_01 part C), one after another on one GPU.
#   bash analysis/pcseg_adabn_scores.sh <list.tsv>       from <worktree>/tools, inside a Slurm job
# list.tsv: <checkpoint> TAB <config> TAB <output dir> [TAB <adabn frames, default 1200>]. A finished output is skipped, so
# a job that died is resubmitted as it is. The statistics come from the config's own TRAIN split, without labels.
set -euo pipefail
LIST=${1:?list.tsv}
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
FAILED=0
while IFS=$'\t' read -r CKPT CFG OUT FRAMES; do
    [ -n "$CKPT" ] || continue
    if [ -f "$OUT/shard_000_of_001.json" ]; then echo "have $OUT"; continue; fi
    echo "== $OUT"
    singularity exec --nv --bind /home/koyama/data/:/storage "$SIF" python3 test_seg.py --cfg_file "$CFG" --ckpt "$CKPT" \
        --out "$OUT" --no_tta --adabn_frames "${FRAMES:-1200}" < /dev/null || { echo "FAILED $OUT"; FAILED=1; }
done < "$LIST"
exit $FAILED
