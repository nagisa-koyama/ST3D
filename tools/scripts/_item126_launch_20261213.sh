#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 126: ST3D++ from 25743 under AdaBN, N->K and N->W. GPU jobs: this session's user approves.
#   prep: the two cut jobs (scripts/_item126_cuts_20261213.sh, 1 GPU each) and the two start scorings (25743 under each row's
#         own AdaBN, analysis/adabn_eval.sh with the row's config, 1 GPU each). Records in /home/koyama/data/item126/.
#   rows: refuses unless each config's SCORE_THRESH / NEG_THRESH equal its cut job's `config lines:` (apply_pseudo_label_cuts.py);
#         then the four rows, twins of 34907 / 34917 (N->K) and 35323 / 35180 (N->W): 2 GPUs x 3, 30 epochs, seeds 666 and
#         667 (667 with --ddp_sampler_seed), from 25743 epoch 20 as --pretrained_model.
# DRY=1 prints the commands only. ONLY=kitti|waymo runs `rows` for one pair (the 20-job cap); a row already in rows.txt is refused.
set -u
STAGE=${1:?prep or rows}
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item126
D=cfgs/da-ieee-access/item51
START=/storage/wandb/run-20260922_155434-wfdcq75s/files/ckpt/checkpoint_epoch_20.pth
H="Item 126 (T05 §5 item 126; the paper session relaying its user, this session's user approved the GPU jobs)"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
mkdir -p $OUT
case $STAGE in
prep)
  [ "${DRY:-0}" = 1 ] || { [ -e $OUT/prep.txt ] && { echo "$OUT/prep.txt exists" >&2; exit 1; }; }
  for P in kitti waymo; do
    C=$(WANDB_NOTES="$H: label-free cuts for ST3D++ from 25743 under AdaBN, nuScenes->$P (rule A on the target TRAIN split with the row's labeller, rule B on nuScenes val with the same adapted network)" \
      run scripts/submit.sh --partition=a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:1 --cpus-per-task=8 --mem=96G \
      --time=03:00:00 --job-name=i126cut$P --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="bash scripts/_item126_cuts_20261213.sh $P" | jid)
    E=$(WANDB_NOTES="$H: the start of item 126's rows, 25743 under the row's own AdaBN (DSNorm target set, 1000 target TRAIN frames), scored on $P val" \
      run scripts/submit.sh --partition=a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:1 --cpus-per-task=8 --mem=96G \
      --time=03:00:00 --job-name=i126st$P --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="bash analysis/adabn_eval.sh $D/centerpoint-st3dpp-adabnstart-nuscenes2$P.yaml $START target 1.0 i126_start_$P --extra_tag i126_start_$P --eval_tag i126_start_$P" | jid)
    echo "$P cuts $C start $E" | tee -a $OUT/prep.txt
  done;;
rows)
  for P in ${ONLY:-kitti waymo}; do
    want=$(/usr/bin/grep -h '^config lines:' /home/koyama/data/pseudo_labels/item126_${P}_apply.txt | tail -1 | sed 's/^config lines: *//')
    [ -n "$want" ] || { echo "no cut output for $P" >&2; exit 2; }
    got=$(singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
      /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 -c "
import sys; sys.path.insert(0, '.'); import _init_path
from easydict import EasyDict; from pcdet.config import cfg_from_yaml_file
c = cfg_from_yaml_file('$D/centerpoint-st3dpp-adabnstart-nuscenes2$P.yaml', EasyDict())
print('SCORE_THRESH: %s   NEG_THRESH: %s' % (list(c.SELF_TRAIN.SCORE_THRESH), list(c.SELF_TRAIN.NEG_THRESH)))" 2>/dev/null | tail -1)
    [ "$want" = "$got" ] || { echo "$P: config cuts '$got' differ from the cut job's '$want'" >&2; exit 3; }
    echo "$P cuts in the config: $got"
  done
  for P in ${ONLY:-kitti waymo}; do
    case $P in kitti) T=0-07:00:00; EST=3.7; TW="34907 / 34917";; waymo) T=30:00:00; EST=16.5; TW="35323 / 35180";; esac
    for S in 666 667; do
      X=""; [ $S = 667 ] && X="--ddp_sampler_seed"
      [ "${DRY:-0}" = 1 ] || { /usr/bin/grep -q "^$P $S row" $OUT/rows.txt 2>/dev/null && { echo "$P $S already submitted" >&2; exit 1; }; }
      J=$(WANDB_NOTES="$H: ST3D++ (item 51's recipe) on nuScenes->$P from 25743 under AdaBN (DSNorm target set re-estimated on 1000 target TRAIN frames, source set as stored), cuts re-derived for that start; seed $S; twin of $TW; prior-method comparison, not a validated reproduction; the start was changed after item 51's first values were seen (both reported)." \
        run scripts/submit.sh --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=$T --exclude='node[01-03]' \
        --partition=a6000_ada,a6000 --job-name=i126${P:0:1}$S \
        scripts/run_sourceonly_2gpu.sh $D/centerpoint-st3dpp-adabnstart-nuscenes2$P.yaml i126_${P}_s$S i126_${P}_s$S \
        --pretrained_model $START --seed $S $X | jid)
      echo "$P $S row $J" | tee -a "$([ "${DRY:-0}" = 1 ] && echo /dev/null || echo $OUT/rows.txt)"
    done
  done;;
esac
[ "${DRY:-0}" = 1 ] && [ "$STAGE" = prep ] && [ ! -s $OUT/prep.txt ] && rm -f $OUT/prep.txt
exit 0
