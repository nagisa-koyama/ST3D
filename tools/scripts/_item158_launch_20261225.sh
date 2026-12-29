#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 158 (referee B's R8): N->K detectors trained WITHOUT object scaling, seeds 666 / 667. ANALYSIS
# rows (KITTI val labels score them). Each row is its reference's recipe with random_object_scaling disabled in every source
# block, on 2 GPUs x 3 (global batch 6), 20 epochs, per-GPU BN (no --sync_bn) as the references; --ddp_sampler_seed only for
# A0 seed 667 (38428 / 38469 passed it). Scored by scripts/_item158_score_20261225.sh in a 1-GPU successor (afterany).
# Submit only with this session's user's approval (「相手に合わせて流す」, 2026-12-25 ~15:30 JST).
# Before submission `analysis/item158_check.py pre <row> <seed>` must print "as declared" (it refuses otherwise here).
#   bash scripts/_item158_launch_20261225.sh <S0|A0> <666|667>      (from ST3D/tools, on the master)
# EXCLUDE overrides the excluded nodes (default node[01-03]).
# Records /home/koyama/data/item158/jobs.tsv ("<row> <seed> <train job> <scoring job>"). Do not edit while a submission runs it.
set -eu
ROW=${1:?usage: _item158_launch_20261225.sh <S0|A0> <666|667>}
SEED=${2:?usage: _item158_launch_20261225.sh <S0|A0> <666|667>}
case $SEED in 666|667) ;; *) echo "seed must be 666 or 667" >&2; exit 1;; esac
cd /home/koyama/code/ST3D/tools
A=cfgs/da-ieee-access-analysis/item158
SAMPLER=
case $ROW in
  S0) CFG=$A/centerpoint-item158-s0-sourceonly-noscale-nuscenes.yaml; LIM=20:00:00
      if [ $SEED = 666 ]; then REF="25743 (41.57 as trained / 65.26 under AdaBN)"; else REF="31818 (31.76 / 66.76)"; fi
      WHAT="single-sweep nuScenes source-only detector";;
  A0) CFG=$A/centerpoint-item158-a0-accum-procdepth-noscale-nuscenes2waymo.yaml; LIM=48:00:00
      if [ $SEED = 666 ]; then REF="29354 (73.14)"; else REF="38469 (72.86)"; SAMPLER=--ddp_sampler_seed; fi
      WHAT="accumulation teacher (Boston 22 / Singapore 17)";;
  *) echo "unknown row $ROW" >&2; exit 1;;
esac
TAG=20261225_item158_${ROW}_s$SEED
RUN=i158_${ROW}_s$SEED
N=i158${ROW}$SEED
if squeue -u koyama -h -o "%j" | /usr/bin/grep -q "^$N\$"; then echo "already queued"; exit 0; fi
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 analysis/item158_check.py pre $ROW $SEED 2>&1 \
  | /usr/bin/grep -E "^$ROW s|only |->" | tee /dev/stderr | /usr/bin/grep -q -- '-> as declared' \
  || { echo "item158: $ROW s$SEED's config at HEAD differs from its reference beyond the declared change; not submitted" >&2; exit 1; }
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
export WANDB_NOTES="Item 158 (T05 §5; referee B's R8; the paper session relaying its user's 「どうぞ」; this session's user approved 2026-12-25: 「相手に合わせて流す」), ANALYSIS (KITTI val labels score it): N->K $WHAT WITHOUT object scaling (random_object_scaling disabled, Car and Pedestrian), seed $SEED. Read against $REF, Car BEV AP_R40 @0.7 moderate, epoch 20; D = this - reference per seed. 2 GPUs x 3, per-GPU BN as the reference${SAMPLER:+, --ddp_sampler_seed as the reference}."
J=$(scripts/submit.sh --partition=a6000_ada,a6000,a100 --exclude="${EXCLUDE:-node[01-03]}" --gres=gpu:2 --cpus-per-task=20 --mem=150G \
  --time=$LIM --job-name=$N --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/run_sourceonly_2gpu.sh $CFG $TAG $RUN --seed $SEED $SAMPLER" | jid)
[ -n "$J" ] || { echo "item158: submission failed" >&2; exit 1; }
export WANDB_NOTES="Item 158 scoring of $J ($ROW seed $SEED) on KITTI val and the procedure check on its reference (experiments_md T05 §5 item 158), ANALYSIS, exempt 1-GPU."
S=$(scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude="${EXCLUDE:-node[01-03]}" \
  --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=03:00:00 --job-name=s$N \
  --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/_item158_score_20261225.sh $ROW $SEED $J" | jid)
[ -n "$S" ] || { echo "item158: scoring submission failed (training $J is queued)" >&2; exit 1; }
mkdir -p /home/koyama/data/item158
echo "$ROW $SEED $J $S" >> /home/koyama/data/item158/jobs.tsv
echo "item158: $ROW s$SEED submitted as $J, scoring $S"
