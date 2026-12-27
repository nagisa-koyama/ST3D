#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 165: IA-SSD's single-sweep-density control for accumulation on N->K, seed 666 or 667. ANALYSIS.
# 1 GPU x 6, 20 epochs, as the accumulation runs 40374 / 40375 and the single-sweep runs 30422 / 30491 it is read with; WORKERS
# loader processes (speed only). The crop twin scores the final checkpoint twice inside the job, as Table 5's cells.
# Approved by this session's user on condition that every check passes, so the job depends (afterok) on every check job of
# /home/koyama/data/item165/cpu_jobs.txt and on the smoke, and its first step reads their verdicts again.
#   NODE=<node> CPUS=28 WORKERS=14 bash scripts/_item165_launch.sh <666|667> <smoke job>     (from ST3D/tools, on the master; WORKERS per platform, two platforms)
#   bash scripts/_item165_launch.sh gate                                                     (the first step of the job)
# Restarted 2026-12-27 (first jobs 44456 / 44457, cancelled in epoch 1, jobs_first_start.tsv): numpy's BLAS started one thread per CPU in
# every loader process, 60 processes on one 64-CPU node, and an epoch took 2 h. The job now limits every process to one thread
# (THREADS below; 16 loader processes on 16 CPUs read 7.2 samples/s with it and 2.1 without, job 44512). Speed only.
# Do not edit while a job runs it.
set -eu
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item165
if [ "${1:-}" = gate ]; then
  for B in NUSCENES_N008 NUSCENES_N015; do
    for P in refcheck identity counts; do
      /usr/bin/grep -q '"passed": true$' $OUT/${P}_$B.json || { echo "check $P $B not passed" >&2; exit 1; }
    done
    J=$(awk -v b=$B '$2 == "padding" && $3 == b {print $1}' $OUT/cpu_jobs.txt); L=$(ls logs/output_${J}_*.txt)
    [ "$(/usr/bin/grep -c 'class label: True; box target: True' $L)" = 2 ] || { echo "padding $B not passed ($L)" >&2; exit 1; }
  done
  echo "item165: every check passed"; exit 0
fi
SEED=${1:?usage: _item165_launch.sh <666|667> <smoke job>}; SMOKE=${2:?smoke job}
case $SEED in 666|667) ;; *) echo "seed must be 666 or 667" >&2; exit 1;; esac
D=cfgs/da-ieee-access-analysis/item165/iassd-item165-eq-nuscenes2kitti
if [ $SEED = 666 ]; then V="R 40374 (77.71), A1 30422 (77.72)"; else V="R 40375 (74.59), A1 30491 (78.74)"; fi
TAG=20261227_item165_s$SEED; N=i165EQ$SEED
/usr/bin/grep -q "^$SEED " $OUT/jobs.tsv 2>/dev/null && { echo "seed $SEED already submitted" >&2; exit 1; }
/usr/bin/grep -q '^SMOKE OK' logs/output_${SMOKE}_*.txt || { echo "smoke $SMOKE not passed" >&2; exit 1; }
bash scripts/_item165_launch.sh gate            # read at submission (the check jobs have left Slurm's memory) and again in the job
THREADS="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
export WANDB_NOTES="Item 165 (T05 §5; the paper session's request, approved by this session's user 2026-12-27), ANALYSIS: IA-SSD's single-sweep-density control for accumulation on N->K, seed $SEED: 22 / 17 sweeps downsampled at random per platform and range bin to one sweep's points, budget 28,672. Read against $V under the crop twin, Car BEV moderate."
J=$(scripts/submit.sh --partition=a6000_ada,a6000,a100 ${NODE:+--nodelist=$NODE} --exclude=node[01-03] \
  --gres=gpu:1 --cpus-per-task=${CPUS:-28} --mem=300G --time=20:00:00 --job-name=$N --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="export $THREADS; bash scripts/_item165_launch.sh gate || exit 1; bash scripts/run_sourceonly_2gpu.sh $D.yaml $TAG i165_EQ_s$SEED --seed $SEED --workers ${WORKERS:-14}; K=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID 20) && bash analysis/eval_checkpoint.sh $D-fovtar.yaml \$K crop1 ${TAG}_crop1 && bash analysis/eval_checkpoint.sh $D-fovtar.yaml \$K crop2 ${TAG}_crop2" \
  < /dev/null | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "item165: submission failed" >&2; exit 1; }
echo "$SEED $J" >> $OUT/jobs.tsv
echo "item165: seed $SEED submitted as $J, $THREADS"
