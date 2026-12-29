#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 127: one row's epoch-30 checkpoint under test-time AdaBN (DSNorm absent: plain BN; target
# statistics from 1,000 strided nuScenes TRAIN frames, MIX 1), as the dense-source pairs in Fig. pairs. 1 GPU.
# Usage: bash scripts/_item127_adabn_20261213.sh <row job> <cfg> <tag>. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
J=${1:?row job}; CFG=${2:?cfg}; TAG=${3:?tag}
C=$(bash analysis/ckpt_of_job.sh $J 30) || exit 2
C=${C/#\/home\/koyama\/data\//\/storage\/}
echo "=== item127 AdaBN $TAG: job $J, $C on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD) ($(date '+%F %T'))"
bash analysis/adabn_eval.sh $CFG $C target 1.0 i127_adabn_$TAG --stats_frames 1000 --extra_tag i127_adabn_$TAG --eval_tag i127_adabn_$TAG
