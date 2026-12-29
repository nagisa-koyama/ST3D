#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 162: W->L_40 pseudo-labelling, METHOD row, seeds 666 / 667 (PL), and its zero-loss control (E, seed
# 666, SELF_TRAIN.TAR.LOSS_WEIGHT 0.0, ANALYSIS, item 152). 2 GPUs x 3 (global batch 6), per-GPU BN (no --sync_bn, as the teacher and
# the pair's other rows; approved so). Student, teacher and start: 41865 epoch 7. Each training queues its scoring (1 GPU, afterany).
# LONG GPU TRAINING: only with the experiments session's user's approval, quoted in APPROVAL (refused without it; a request relayed
# by another session is not one).
#   APPROVAL="<the user's words, date>" bash scripts/_item162_launch.sh <PL|E> <666|667>     (from ST3D/tools)
#   DRY=1 prints the submission.   DEP=afterok:<smoke job> (optional)
# Records /home/koyama/data/item162/jobs.tsv ("<row> <seed> <train job> <scoring job>"). Do not edit while a submission runs it.
set -eu
U="usage: _item162_launch.sh <PL|E> <666|667>"
ROW=${1:?$U}; SEED=${2:?$U}
: "${APPROVAL:?not submitted: quote the approval of the user of the experiments session in APPROVAL}"
case $SEED in 666) SAMPLER= ;; 667) SAMPLER=--ddp_sampler_seed ;; *) echo "$U" >&2; exit 1 ;; esac
SET=
case $ROW in
  PL) WHAT="METHOD row: thinning to Lyft-40's lattice, then pseudo-labelling" ;;
  E)  [ "$SEED" = 666 ] || { echo "E has one seed, 666" >&2; exit 1; }
      SET="--set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0"; WHAT="ANALYSIS: the same command with a zero target loss (item 152's control)" ;;
  *)  echo "$U" >&2; exit 1 ;;
esac
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access/item162/centerpoint-ringpattern-st3d-waymo2lyft40.yaml
K=/storage/wandb/run-20261222_141626-igu6sluc/files/ckpt/checkpoint_epoch_7.pth
[ -s "$CFG" ] || { echo "no $CFG: the cuts have not been written" >&2; exit 1; }
[ -s "${K/#\/storage\//\/home\/koyama\/data\/}" ] || { echo "no teacher checkpoint $K" >&2; exit 1; }
[ "${DRY:-0}" = 1 ] || [ -z "$(git status --porcelain -- $CFG scripts/_item162_evals.sh)" ] || { echo "uncommitted changes in $CFG or the scorer" >&2; exit 1; }
REC=/home/koyama/data/item162/jobs.tsv; mkdir -p "$(dirname $REC)"; touch $REC
if /usr/bin/grep -qE "^$ROW $SEED " $REC; then echo "$ROW $SEED already submitted: $(/usr/bin/grep -E "^$ROW $SEED " $REC)"; exit 0; fi
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
NOTE="Item 162 (T05 §5): W->L_40, $WHAT, seed $SEED, from 41865 epoch 7 (65.2405 / 46.5558). 2 GPUs x 3, per-GPU BN${SAMPLER:+, $SAMPLER}. Car BEV / 3D AP_R40 @0.7, Lyft-40 val, epoch 7. User's approval: $APPROVAL"
CMD=(scripts/submit.sh ${DEP:+--dependency=$DEP --kill-on-invalid-dep=yes} --partition=a100,a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:2
     --cpus-per-task=16 --mem=150G --time=30:00:00 --job-name=i162$ROW$SEED --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt
     --wrap="bash scripts/run_sourceonly_2gpu.sh $CFG 20261226_item162 i162_${ROW}_s$SEED --pretrained_model $K --pretrained_model_teacher $K --seed $SEED $SAMPLER $SET")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
J=$(WANDB_NOTES="$NOTE" "${CMD[@]}" | jid)
[ -n "$J" ] || { echo "submission failed" >&2; exit 1; }
V=$(WANDB_NOTES="Item 162 (T05 §5): scoring of $J ($ROW, seed $SEED) epoch 7 on Lyft-40 val, none / target / source_all; eval only." \
  scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:1 \
  --cpus-per-task=8 --mem=96G --time=03:00:00 --job-name=i162v$ROW$SEED --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/_item162_evals.sh job:$J:7 ${ROW}_s$SEED" | jid) || V=
echo "$ROW $SEED $J ${V:--}" >> $REC
[ -n "$V" ] || echo "item 162: the scoring of $J was not submitted (submit cap?); queue it by hand" >&2
echo "item 162: $ROW s$SEED submitted as $J, scoring ${V:--}"
