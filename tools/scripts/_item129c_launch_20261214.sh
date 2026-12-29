#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 129 (c): IA-SSD's method replication of V-E (Table iassd) at seed 667 on W->N and P_s->N,
# rule PB budgets, x1 network. ANALYSIS rows (nuScenes val labels score them). Each row is its seed-666 twin's command with
# --seed 667 on 1 GPU (frame order follows --seed there), scored twice inside the job (in-run final epoch + one re-scoring
# with the row's own config, eval_checkpoint.sh), the cell = the mean of the two. Submit only with this session's user's
# approval. Before submission: `analysis/item129c_twin_check.py pre <row>` must print "identical" (it refuses otherwise here).
#   bash scripts/_item129c_launch_20261214.sh <W2N_P|W2N_L|PS_P|PS_C1|PS_L>      (from ST3D/tools, on the master)
# EXCLUDE overrides the excluded nodes (default node[01-03]).
# Records /home/koyama/data/item129/jobs_c.tsv ("<row> <job>"). Do not edit while a submission runs it.
set -eu
ROW=${1:?usage: _item129c_launch_20261214.sh <W2N_P|W2N_L|PS_P|PS_C1|PS_L>}
cd /home/koyama/code/ST3D/tools
C=cfgs/da-ieee-access-pointrcnn
A=cfgs/da-ieee-access-analysis/item112
case $ROW in
  W2N_P) CFG=$C/iassd-ringpattern-pb-waymo2nuscenes.yaml; EP=7; MEM=150G; LIM=14:00:00; TAG=20261024_iassd_pb_W2N_P_s667
         RUN=iassd-ringpattern-pb-waymo2nuscenes; TWIN="30413 (30414), 29.01"
         WHAT="W->N P, lattice thinning (scan pattern), training budget 16,384, nuScenes eval 28,672, 7 epochs";;
  W2N_L) CFG=$A/iassd-latcount-pb-waymo2nuscenes.yaml; EP=7; MEM=150G; LIM=14:00:00; TAG=20261208_item112_s667
         RUN=i129c_W_L_s667; TWIN="38634, 23.73"
         WHAT="W->N L, equal-density control (per-bin random thinning matched to the lattice row), training budget 20,480, 7 epochs";;
  PS_P)  CFG=$C/iassd-ringpattern-pb-pandaset2nuscenes.yaml; EP=115; MEM=96G; LIM=30:00:00; TAG=20261024_iassd_pb_PS_P_s667
         RUN=iassd-ringpattern-pb-pandaset2nuscenes; TWIN="30445 (30446), 31.37"
         WHAT="P_s->N P, lattice thinning (scan pattern), training budget 20,480, nuScenes eval 28,672, 115 epochs";;
  PS_C1) CFG=$C/iassd-global-fovcut-recount-pb-pandaset2nuscenes.yaml; EP=115; MEM=96G; LIM=30:00:00
         TAG=20261024_iassd_pb_PS_C1_s667; RUN=iassd-global-fovcut-recount-pb-pandaset2nuscenes; TWIN="30447 (30448), 26.82"
         WHAT="P_s->N C1-analog, target-density control (per-bin thinning to nuScenes TRAIN + the HDL-32E FOV cut), training budget 40,960, 115 epochs";;
  PS_L)  CFG=$A/iassd-latcount-pb-pandaset2nuscenes.yaml; EP=115; MEM=96G; LIM=30:00:00; TAG=20261208_item112_s667
         RUN=i129c_P_L_s667; TWIN="38635, 26.20"
         WHAT="P_s->N L, equal-density control (per-bin random thinning matched to the lattice row), training budget 24,576, 115 epochs";;
  *) echo "unknown row $ROW" >&2; exit 1;;
esac
N=i129c$ROW
if squeue -u koyama -h -o "%j" | /usr/bin/grep -q "^$N\$"; then echo "already queued"; exit 0; fi
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 analysis/item129c_twin_check.py pre $ROW 2>&1 \
  | /usr/bin/grep -E "^$ROW:|only |->" | tee /dev/stderr | /usr/bin/grep -q -- '-> identical' \
  || { echo "item129c: $ROW's config at HEAD differs from its twin's log; not submitted" >&2; exit 1; }
export WANDB_NOTES="Item 129 (c) (T05 §5; the paper session relaying its user's 「その後1,2,3」 2026-12-14; this session's user approved), ANALYSIS (nuScenes val labels score it): IA-SSD method replication of V-E at seed 667, $WHAT; twin (seed 666) $TWIN. 1 GPU x 6, --seed 667, Car BEV AP_R40 @0.7 at epoch $EP = mean of the in-run scoring and one re-scoring in this job. Read by III-C on P - C1 and P - L at two seeds."
J=$(scripts/submit.sh --partition=a6000_ada,a6000,a100 --exclude="${EXCLUDE:-node[01-03]}" --gres=gpu:1 --cpus-per-task=10 --mem=$MEM \
  --time=$LIM --job-name=$N --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/run_sourceonly_2gpu.sh $CFG $TAG $RUN --seed 667; K=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID $EP) && bash analysis/eval_checkpoint.sh $CFG \$K rescore2 $TAG" \
  | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "item129c: submission failed" >&2; exit 1; }
mkdir -p /home/koyama/data/item129
echo "$ROW $J" >> /home/koyama/data/item129/jobs_c.tsv
echo "item129c: $ROW submitted as $J"
