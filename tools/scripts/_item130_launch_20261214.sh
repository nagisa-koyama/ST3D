#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 130: N->W's seed-667 student on the seed-666 teacher 29354 (tab:main's N->W pair, made
# the same construction as N->K's). 29511's command with --seed 667 --ddp_sampler_seed (as 38607 added them): 29511's config
# and cuts, init = teacher = 29354 epoch 20, 2 GPUs x 3, per-GPU BN; then, each afterany on 1 GPU, the rescore at rule G and
# item 107's n2w scoring (none / plain). Submit only with this session's user's approval. Refuses unless the config resolved
# at HEAD equals 29511's logged configuration lines. Run once, from ST3D/tools on the master.
# Records /home/koyama/data/item130/jobs.txt.
set -eu
cd /home/koyama/code/ST3D/tools
N=i130n2w667
if squeue -u koyama -h -o "%j" | /usr/bin/grep -q "^$N\$"; then echo "already queued"; exit 0; fi
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
CFG=cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml
PRE=$(singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 -c "
import sys; sys.path.insert(0, 'analysis'); import item129c_twin_check as M, item118_read as R
new = M.config_lines_at_head('$CFG'); old = R.setup(M.log_lines(29511))['cfg']
n, o = M.line_diff(new, old)
print('item130 pre: %d lines at HEAD, 29511 logged %d; only at HEAD %s; only in 29511 %s' % (len(new), len(old), n[:3], o[:3]))
sys.exit(0 if new == old else 1)" 2>&1) && OK=1 || OK=0
printf '%s\n' "$PRE" | /usr/bin/grep '^item130 pre' || true
[ $OK = 1 ] || { echo "item130: config at HEAD differs from 29511's log; not submitted" >&2; exit 1; }
S=/home/koyama/data/item107/n2w
[ -e $S/summary_38759.txt ] || cp -p $S/summary.txt $S/summary_38759.txt
/usr/bin/grep -q '^none_38759 ' $S/summary_38759.txt || { echo "item130: $S/summary_38759.txt does not hold 38759's lines" >&2; exit 1; }
CK=$(bash analysis/ckpt_of_job.sh 29354 20); CKS=${CK/#\/home\/koyama\/data//storage}
echo "teacher $CKS"
J=$(EST_H=38 WANDB_NOTES="Item 130 (T05 §5; the paper session relaying its user's rerun choice 2026-12-14; this session's user approved): tab:main's N->W seed-667 student on the SEED-666 A4 teacher 29354 epoch 20 (dladrdz3), as N->K's two students share their teacher. 29511's command (its config and cuts SCORE 0.17 / 0.34 / 0.33, NEG 0.142 / 0.175 / 0.133 from 29375, rule-G target SHIFT_COOR -0.044) with --seed 667 --ddp_sampler_seed, 2 GPUs x 3, per-GPU BN. Read: D = row - T (T = 29354 at rule G, 49.26 / 24.37) at both seeds with 29511 (+4.63), III-C words; 38759 (seed 667 on 38469) beside. UDA-legal: no target label in any value." \
  scripts/submit.sh --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=48:00:00 --partition=a6000_ada,a6000,a100 \
  --exclude=node01,node02,node03 --job-name=$N \
  scripts/run_sourceonly_2gpu.sh $CFG 20261214_item130_s667 a4_procdepth_st3d_nuscenes2waymo_s667_t666 \
  --pretrained_model $CKS --pretrained_model_teacher $CKS --seed 667 --ddp_sampler_seed | jid)
[ -n "$J" ] || { echo "row submission failed"; exit 1; }
R=$(WANDB_NOTES="Item 130: rescore of $J (N->W seed-667 student on teacher 29354) epoch 20 on Waymo val at rule G (IoU 0.7 and 0.5)." \
  scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude=node01,node02,node03 \
  --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --job-name=ev$J --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="set -e; C=\$(bash analysis/ckpt_of_job.sh $J 20); bash analysis/eval_checkpoint.sh $CFG \$C i130_s667_ep20 20261214_item130_s667" | jid)
A=$(WANDB_NOTES="Item 130 / item 107 (T05 §5): N->W seed-667 student on teacher 29354 ($J) epoch 20 under test-time full AdaBN, none / plain, Waymo val rule G. Evaluation only, analysis." \
  scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude=node01,node02,node03 \
  --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --job-name=i107n2w$J --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="N2W_JOBS=$J bash scripts/_item107_best_adabn_20261207.sh n2w" | jid)
mkdir -p /home/koyama/data/item130
echo "row $J rescore $R item107 $A ($(date '+%F %T'))" | tee -a /home/koyama/data/item130/jobs.txt
