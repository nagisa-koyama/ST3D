#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 159: ST3D++ (S) and DTS (D) on W->N in our settings, and DTS's own Waymo start (D0W). 2 GPUs x 3
# (global batch 6), per-GPU BN (no --sync_bn: DSNorm refuses it, and Table 6's W->N rows trained so), final epoch, scored in-run on
# nuScenes val. Seed 667 passes --ddp_sampler_seed. S starts from 31624 epoch 7; D from D0W epoch 7 (student and frozen teacher).
# LONG GPU TRAINING: only with the experiments session's user's approval, quoted in APPROVAL (refused without it; a request relayed
# by another session is not one).
#   APPROVAL="<the user's words, date>" bash scripts/_item159_launch.sh <D0W 666 | S 666 | S 667 | D 666 | D 667>   (from ST3D/tools)
# D0W also queues its cut job (_item159_cuts_w2n.sh, 1 GPU, afterany). D is refused until those cuts are in the DTS config.
# DEP (optional), e.g. DEP=afterok:<smoke job>: the training waits for it.
# Records /home/koyama/data/item159/jobs.tsv ("<row> <seed> <train job> <cut job or ->"). Do not edit while a submission runs it.
set -eu
ROW=${1:?usage: _item159_launch.sh <D0W|S|D> <666|667>}
SEED=${2:?usage: _item159_launch.sh <D0W|S|D> <666|667>}
: "${APPROVAL:?not submitted: quote the approval of the user of the experiments session in APPROVAL}"
case $SEED in 666) SAMPLER= ;; 667) SAMPLER=--ddp_sampler_seed ;; *) echo "seed must be 666 or 667" >&2; exit 1 ;; esac
cd /home/koyama/code/ST3D/tools
I=cfgs/da-ieee-access/item159
REC=/home/koyama/data/item159/jobs.tsv
mkdir -p "$(dirname $REC)"
S_START=/home/koyama/data/wandb/run-20261104_145730-026efrl5/files/ckpt/checkpoint_epoch_7.pth
REF="29334 (36.6834 / 16.3300)"; [ "$SEED" = 666 ] || REF="38592 (36.7107 / 16.7799)"
PRE=
case $ROW in
  D0W) [ "$SEED" = 666 ] || { echo "D0W has one seed, 666" >&2; exit 1; }
       CFG=$I/centerpoint-dts-d0-sourceonly-waymo.yaml; LIM=20:00:00; WHAT="DTS's Waymo source model, 7 epochs, read against 31624" ;;
  S)   CFG=$I/centerpoint-st3dpp-waymo2nuscenes.yaml; LIM=48:00:00; WHAT="ST3D++, 30 epochs from 31624 epoch 7, read against $REF"
       START=$S_START; PRE="--pretrained_model" ;;
  D)   CFG=$I/centerpoint-dts-waymo2nuscenes.yaml; LIM=24:00:00
       J0=$(awk '$1=="D0W"{j=$3} END{print j}' $REC 2>/dev/null || true)
       [ -n "$J0" ] || { echo "no D0W job in $REC" >&2; exit 1; }
       START=$(bash analysis/ckpt_of_job.sh "$J0" 7)
       WHAT="DTS, 15 epochs from D0W ($J0) epoch 7, read against $REF"; PRE="--pretrained_model --pretrained_model_teacher" ;;
  *)   echo "unknown row $ROW" >&2; exit 1 ;;
esac
if [ "$ROW" != D0W ]; then
  for K in SCORE_THRESH NEG_THRESH; do
    /usr/bin/grep -qE "^    $K: \[" $CFG || { echo "$CFG has no $K under SELF_TRAIN: write the cuts first" >&2; exit 1; }
  done
  [ -s "$START" ] || { echo "no start checkpoint $START" >&2; exit 1; }
fi
[ -z "$(git status --porcelain -- $CFG)" ] || { echo "$CFG has uncommitted changes" >&2; exit 1; }
ARGS=; for P in $PRE; do ARGS="$ARGS $P ${START/#\/home\/koyama\/data\//\/storage\/}"; done
N=i159${ROW}$SEED
if squeue -u koyama -h -o "%j" | /usr/bin/grep -q "^$N\$"; then echo "$N already queued"; exit 0; fi
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
export WANDB_NOTES="Item 159 (T05 §5): W->N in our settings, $WHAT; seed $SEED, Car BEV / 3D AP_R40 @0.7, nuScenes val, final epoch. 2 GPUs x 3, per-GPU BN${SAMPLER:+, $SAMPLER}. User's approval: $APPROVAL"
J=$(scripts/submit.sh ${DEP:+--dependency=$DEP --kill-on-invalid-dep=yes} --partition=a6000_ada,a6000,a100 --exclude="${EXCLUDE:-node[01-03]}" --gres=gpu:2 --cpus-per-task=20 --mem=150G \
  --time=$LIM --job-name=$N --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/run_sourceonly_2gpu.sh $CFG 20261225_item159_${ROW}_s$SEED i159_${ROW}_s$SEED --seed $SEED $SAMPLER $ARGS" | jid)
[ -n "$J" ] || { echo "item159: submission failed" >&2; exit 1; }
C=-
if [ "$ROW" = D0W ]; then
  export WANDB_NOTES="Item 159 (T05 §5): label-free cuts (rules A / B) for DTS's W->N start D0_W ($J) epoch 7. No W&B, no target label."
  C=$(scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000,a100 \
    --exclude="${EXCLUDE:-node[01-03]}" --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=03:00:00 --job-name=i159cutD \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --wrap="bash scripts/_item159_cuts_w2n.sh job:$J:7 D0W" | jid)
  [ -n "$C" ] || { C=-; echo "item159: the cut job was not submitted (training $J is queued)" >&2; }
fi
echo "$ROW $SEED $J $C" >> $REC
echo "item159: $ROW s$SEED submitted as $J, cuts $C"
