#!/usr/bin/env bash
# Diagnosis of the one-step NaN of IA-SSD trainings (43398, 39792; experiments_md 20261003_05 §5 item 164): resume runs from a
# checkpoint with analysis/iassd_nan_probe.py, on a frozen copy of the code. 1 GPU, short; nothing it trains is read.
#   <submit> --wrap="bash scripts/_iassd_nan_probe.sh <code dir> <iters> <tag:cfg:run dir:epoch:seed> ..."
set -u
CODE=$1; N=$2; shift 2
OUT=/home/koyama/data/item164/nan_probe
for X in "$@"; do
  IFS=: read -r TAG CFG RUN EP SEED <<< "$X"
  echo "=== $TAG ($RUN epoch $EP, seed $SEED) ==="
  singularity exec --nv --bind /home/koyama/data/:/storage --bind "$CODE":/home/koyama/code/ST3D --bind "$CODE":/root/ST3D \
    --pwd /home/koyama/code/ST3D/tools --env WANDB_MODE=offline /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif \
    python3 analysis/iassd_nan_probe.py /storage/item164/nan_probe/$TAG.jsonl "$N" --cfg_file "$CFG" --batch_size 6 --fix_random_seed \
      --seed "$SEED" --run_name "nan_probe_$TAG" --extra_tag nan_probe --ckpt "/storage/wandb/$RUN/files/ckpt/checkpoint_epoch_$EP.pth"
  echo "=== $TAG rc $? ==="
done
