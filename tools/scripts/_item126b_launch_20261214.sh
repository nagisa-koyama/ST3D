#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 126b: item 126's N->K rows again with rule B measured on 25743 as trained (this
# session's user chose it, option a, 2026-12-14, and approved the two rows' GPUs with it).
#   cuts: the CPU job (scripts/_item126b_cuts_20261214.sh).
#   rows: refuses unless the config's SCORE_THRESH / NEG_THRESH equal the cut job's `config lines:`; then two rows as item
#         126's N->K rows (39994 / 39995): 2 GPUs x 3, 30 epochs, seeds 666 and 667 (667 with --ddp_sampler_seed), from
#         25743 epoch 20 as --pretrained_model, MODEL_ADABN.
# DRY=1 prints the commands only. Records in /home/koyama/data/item126/rows_126b.txt; a row already there is refused.
set -u
STAGE=${1:?cuts or rows}
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item126
CFG=cfgs/da-ieee-access/item51/centerpoint-st3dpp-adabnstart-astrainedcuts-nuscenes2kitti.yaml
START=/storage/wandb/run-20260922_155434-wfdcq75s/files/ckpt/checkpoint_epoch_20.pth
H="Item 126b (T05 §5 item 126b; this session's user chose option a after both item 126 N->K values were seen, and approved these GPU jobs)"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
REC=$OUT/rows_126b.txt; [ "${DRY:-0}" = 1 ] && REC=/dev/null
case $STAGE in
cuts)
  J=$(WANDB_NOTES="CPU only, no W&B. $H: rule B rerun on 25743 as trained (28641's nuScenes val pass), the cuts applied to item 126's KITTI TRAIN pass (predicted pass-0 counts, the pass-0 check's reference)" \
    run scripts/submit.sh --partition=a100,a6000_ada --cpus-per-task=4 --mem=32G --time=01:00:00 --job-name=i126bcut \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --wrap="bash scripts/_item126b_cuts_20261214.sh" | jid)
  echo "kitti cuts $J" | tee -a $REC;;
rows)
  want=$(/usr/bin/grep -h '^config lines:' /home/koyama/data/pseudo_labels/item126b_kitti_apply.txt | tail -1 | sed 's/^config lines: *//')
  [ -n "$want" ] || { echo "no cut output" >&2; exit 2; }
  got=$(singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
    /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 -c "
import sys; sys.path.insert(0, '.'); import _init_path
from easydict import EasyDict; from pcdet.config import cfg_from_yaml_file
c = cfg_from_yaml_file('$CFG', EasyDict())
print('SCORE_THRESH: %s   NEG_THRESH: %s' % (list(c.SELF_TRAIN.SCORE_THRESH), list(c.SELF_TRAIN.NEG_THRESH)))" 2>/dev/null | tail -1)
  [ "$want" = "$got" ] || { echo "config cuts '$got' differ from the cut job's '$want'" >&2; exit 3; }
  echo "cuts in the config: $got"
  for S in 666 667; do
    X=""; [ $S = 667 ] && X="--ddp_sampler_seed"
    [ "${DRY:-0}" = 1 ] || { /usr/bin/grep -q "^kitti $S row" $REC 2>/dev/null && { echo "seed $S already submitted" >&2; exit 1; }; }
    J=$(WANDB_NOTES="$H: ST3D++ (item 51's recipe) on nuScenes->kitti from 25743 under AdaBN (DSNorm target set re-estimated on 1000 KITTI TRAIN frames), rule B measured on 25743 as trained (SCORE 0.20 / 0.33 / 0.41), rule A as item 126 (NEG 0.198 / 0.244 / 0.193); seed $S; twin of item 126's 39994 / 39995, which used rule B on the adapted network; prior-method comparison, not a validated reproduction; both pairs reported." \
      run scripts/submit.sh --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=14:00:00 --exclude='node[01-03]' \
      --partition=a6000_ada,a6000 --job-name=i126b$S \
      scripts/run_sourceonly_2gpu.sh $CFG i126b_kitti_s$S i126b_kitti_s$S \
      --pretrained_model $START --seed $S $X | jid)
    echo "kitti $S row $J" | tee -a $REC
  done;;
esac
exit 0
