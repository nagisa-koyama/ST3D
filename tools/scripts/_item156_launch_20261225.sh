#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 156: IA-SSD's scan-pattern run at its equal-density control's point budget, W->N (20,480)
# and P_s->N (24,576), seeds 666 / 667. ANALYSIS rows (nuScenes val labels score them). Each row is the scan-pattern row of the
# same seed (30413 / 40092, 30445 / 40094) with the training budget raised to the control's; 1 GPU x 6, scored twice inside
# the job (in-run final epoch + one re-scoring with the row's own config, eval_checkpoint.sh), the cell = the mean of the two,
# as Table 5's cells. Submit only with this session's user's approval (「許可」, 2026-12-25).
# Before submission `analysis/item156_check.py pre <row> <seed>` must print "as declared" (it refuses otherwise here).
#   bash scripts/_item156_launch_20261225.sh <W2N|PS> <666|667>      (from ST3D/tools, on the master)
# EXCLUDE overrides the excluded nodes (default node[01-03]).
# Records /home/koyama/data/item156/jobs.tsv ("<row> <seed> <job>"). Do not edit while a submission runs it.
set -eu
ROW=${1:?usage: _item156_launch_20261225.sh <W2N|PS> <666|667>}
SEED=${2:?usage: _item156_launch_20261225.sh <W2N|PS> <666|667>}
case $SEED in 666|667) ;; *) echo "seed must be 666 or 667" >&2; exit 1;; esac
cd /home/koyama/code/ST3D/tools
A=cfgs/da-ieee-access-analysis/item156
case $ROW in
  W2N) CFG=$A/iassd-ringpattern-pb20480-waymo2nuscenes.yaml; EP=7; MEM=150G; LIM=14:00:00
       if [ $SEED = 666 ]; then TWIN="P 30413 (29.01)"; CTL="L 38634 (23.73)"; else TWIN="P 40092 (28.27)"; CTL="L 40093 (23.94)"; fi
       WHAT="W->N scan-pattern run (lattice thinning), training budget 20,480 (P's 16,384 raised to its control's), nuScenes eval 28,672, 7 epochs";;
  PS)  CFG=$A/iassd-ringpattern-pb24576-pandaset2nuscenes.yaml; EP=115; MEM=96G; LIM=30:00:00
       if [ $SEED = 666 ]; then TWIN="P 30445 (31.37)"; CTL="L 38635 (26.20)"; else TWIN="P 40094 (30.44)"; CTL="L 40098 (26.43)"; fi
       WHAT="P_s->N scan-pattern run (lattice thinning), training budget 24,576 (P's 20,480 raised to its control's), nuScenes eval 28,672, 115 epochs";;
  *) echo "unknown row $ROW" >&2; exit 1;;
esac
TAG=20261225_item156_${ROW}_s$SEED
RUN=i156_${ROW}_s$SEED
N=i156${ROW}$SEED
if squeue -u koyama -h -o "%j" | /usr/bin/grep -q "^$N\$"; then echo "already queued"; exit 0; fi
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 analysis/item156_check.py pre $ROW $SEED 2>&1 \
  | /usr/bin/grep -E "^$ROW s|only |->" | tee /dev/stderr | /usr/bin/grep -q -- '-> as declared' \
  || { echo "item156: $ROW s$SEED's config at HEAD differs from its twin beyond the budget; not submitted" >&2; exit 1; }
export WANDB_NOTES="Item 156 (T05 §5; the paper session relaying its user's 「はい」 2026-12-25; this session's user approved: 「許可」), ANALYSIS (nuScenes val labels score it): IA-SSD $WHAT, seed $SEED. Same-seed scan-pattern row $TWIN; read against the equal-density control $CTL at the same budget. 1 GPU x 6, --seed $SEED, Car BEV AP_R40 @0.7 at epoch $EP = mean of the in-run scoring and one re-scoring in this job. D = this - control, read at two seeds."
J=$(scripts/submit.sh --partition=a6000_ada,a6000,a100 --exclude="${EXCLUDE:-node[01-03]}" --gres=gpu:1 --cpus-per-task=10 --mem=$MEM \
  --time=$LIM --job-name=$N --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/run_sourceonly_2gpu.sh $CFG $TAG $RUN --seed $SEED; K=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID $EP) && bash analysis/eval_checkpoint.sh $CFG \$K rescore2 $TAG" \
  | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "item156: submission failed" >&2; exit 1; }
mkdir -p /home/koyama/data/item156
echo "$ROW $SEED $J" >> /home/koyama/data/item156/jobs.tsv
echo "item156: $ROW s$SEED submitted as $J"
