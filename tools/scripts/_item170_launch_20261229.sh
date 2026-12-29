#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 170: the source-only IA-SSD detector of P_s->N (Pandar64 -> nuScenes), seeds 666 / 667.
# ANALYSIS rows (nuScenes val labels score them). 1 GPU x 6, 115 epochs, scored twice inside the job (in-run final epoch + one
# re-scoring with the row's own config, eval_checkpoint.sh), the cell = the mean of the two, as Table 6's other IA-SSD cells.
# GPU TRAINING: submit only with this session's user's explicit approval.
# Before submission `analysis/item170_check.py pre <seed>` must print "as declared" (it refuses otherwise here).
#   bash scripts/_item170_launch_20261229.sh <666|667>      (from ST3D/tools, on the master)
# One BLAS thread per loader process and 14 loader processes on 16 CPUs (first start 44796: 8 processes on 10 CPUs without the limit,
# the GPU waited half of the time; measured by /home/koyama/data/item170/bench_threads.sh, T05 item 170). Speed only.
# EXCLUDE overrides the excluded nodes (default node[01-03]); CPUS / WORKERS override 16 / 14. Records /home/koyama/data/item170/jobs.tsv ("<seed> <job>").
# Do not edit while a submission runs it.
set -eu
SEED=${1:?usage: _item170_launch_20261229.sh <666|667>}
case $SEED in
  666) P="P 42813 (31.93)"; L="L 38635 (26.20)";;
  667) P="P 42814 (30.97)"; L="L 40098 (26.43)";;
  *) echo "seed must be 666 or 667" >&2; exit 1;;
esac
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access-analysis/item170/iassd-sourceonly-pb-pandaset2nuscenes.yaml
EP=115
TAG=20261229_item170_PS_s$SEED
RUN=i170_PS_so_s$SEED
N=i170PSb$SEED
THREADS="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
if squeue -u koyama -h -o "%j" | /usr/bin/grep -q "^$N\$"; then echo "already queued"; exit 0; fi
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 analysis/item170_check.py pre $SEED 2>&1 \
  | /usr/bin/grep -E "^s|only |->" | tee /dev/stderr | /usr/bin/grep -q -- '-> as declared' \
  || { echo "item170: s$SEED's config at HEAD differs from its twin beyond the declared change; not submitted" >&2; exit 1; }
export WANDB_NOTES="Item 170 (T05 §5; request of the paper session), ANALYSIS (nuScenes val labels score it): IA-SSD P_s->N SOURCE-ONLY detector, Pandar64 as recorded, no downsampling, training budget 114,688 (rule PB), nuScenes eval 28,672, 115 epochs, seed $SEED. Read against the random-downsampling control $L (density gain = L - this) and the scan-pattern run $P (total gain = P - this) at the same seed. 1 GPU x 6, Car BEV AP_R40 @0.7 at epoch $EP = mean of the in-run scoring and one re-scoring in this job."
J=$(scripts/submit.sh --partition=a6000_ada,a6000,a100 --exclude="${EXCLUDE:-node[01-03]}" --gres=gpu:1 --cpus-per-task=${CPUS:-16} --mem=96G \
  --time=20:00:00 --job-name=$N --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="export $THREADS; bash scripts/run_sourceonly_2gpu.sh $CFG $TAG $RUN --seed $SEED --workers ${WORKERS:-14}; K=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID $EP) && bash analysis/eval_checkpoint.sh $CFG \$K rescore2 $TAG" \
  | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "item170: submission failed" >&2; exit 1; }
mkdir -p /home/koyama/data/item170
echo "$SEED $J" >> /home/koyama/data/item170/jobs.tsv
echo "item170: s$SEED submitted as $J"
