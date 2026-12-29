#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 163 (its GBlobs part): second seeds, 667, of Table 6's GBlobs rows W->N (27598) and P_s->N (29710).
# Comparison rows. The first seed's command (plain run_sourceonly_2gpu.sh: config, epochs, 2 GPUs x 3, per-GPU BN, no --sync_bn, as
# approved) plus --seed 667 --ddp_sampler_seed. Scored in-run on nuScenes val, final epoch, as the first seeds.
# LONG GPU TRAINING: only with the experiments session's user's approval, quoted in APPROVAL (refused without it; a request relayed
# by another session is not one).
#   APPROVAL="<the user's words, date>" bash scripts/_item163_gblobs_launch.sh <W2N|P2N>     (from ST3D/tools)
#   DRY=1 prints the submission.   DEP=... (optional)
# Records /home/koyama/data/item163/jobs.tsv ("<row> 667 <job>"). Do not edit while a submission runs it.
set -eu
U="usage: _item163_gblobs_launch.sh <W2N|P2N>"
ROW=${1:?$U}
: "${APPROVAL:?not submitted: quote the approval of the user of the experiments session in APPROVAL}"
cd /home/koyama/code/ST3D/tools
case $ROW in
  W2N) CFG=cfgs/da-ieee-access/centerpoint-gblobs-sourceonly-waymo.yaml;    LIM=30:00:00; REF="27598 (28.8613 / 15.1600)"; EP=7 ;;
  P2N) CFG=cfgs/da-ieee-access/centerpoint-gblobs-sourceonly-pandaset.yaml; LIM=20:00:00; REF="29710 (30.5216 / 16.6534)"; EP=115 ;;
  *) echo "$U" >&2; exit 1 ;;
esac
[ "${DRY:-0}" = 1 ] || [ -z "$(git status --porcelain -- $CFG)" ] || { echo "uncommitted changes in $CFG" >&2; exit 1; }
REC=/home/koyama/data/item163/jobs.tsv; mkdir -p "$(dirname $REC)"; touch $REC
if /usr/bin/grep -qE "^$ROW 667 " $REC; then echo "$ROW 667 already submitted: $(/usr/bin/grep -E "^$ROW 667 " $REC)"; exit 0; fi
export WANDB_NOTES="Item 163 (T05 §5), comparison row: GBlobs $ROW source-only, seed 667, the second seed of $REF. 2 GPUs x 3, per-GPU BN, --ddp_sampler_seed; epoch $EP on nuScenes val, Car BEV / 3D AP_R40 @0.7. User's approval: $APPROVAL"
CMD=(scripts/submit.sh ${DEP:+--dependency=$DEP --kill-on-invalid-dep=yes} --partition=a6000_ada,a6000,a100 --exclude='node[01-03]' --gres=gpu:2
     --cpus-per-task=16 --mem=96G --time=$LIM --job-name=i163$ROW --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt
     --wrap="bash scripts/run_sourceonly_2gpu.sh $CFG 20261226_item163_gblobs i163_gblobs_${ROW}_s667 --seed 667 --ddp_sampler_seed")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
J=$("${CMD[@]}" | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "submission failed" >&2; exit 1; }
echo "$ROW 667 $J" >> $REC
echo "item 163: GBlobs $ROW s667 submitted as $J"
