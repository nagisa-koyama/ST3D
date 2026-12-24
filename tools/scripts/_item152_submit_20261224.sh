#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 152: the control of pseudo-labelling (items 46 / 104 / 116) on W->N, P_s->N and L->N, seed 666.
# Twin E = the row's exact command plus --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0 (target batches still pass through BN in train mode;
# the pseudo-label loss is multiplied by 0), with item 46's scorings (none, source_all) chained afterany on the twin. ANALYSIS; no
# target label in any training.
#   bash scripts/_item152_submit_20261224.sh w2n|p2n|l2n   the twin of that pair and its E scorings (needs this session's user's go)
#   bash scripts/_item152_submit_20261224.sh pt             PL and T scorings of all three pairs (eval only, no dependency)
# DRY=1 prints the commands and resolves the checkpoints. From ST3D/tools.
set -eu
cd /home/koyama/code/ST3D/tools
WHAT=${1:?usage: _item152_submit_20261224.sh w2n|p2n|l2n|pt}
DRY=${DRY:-0}
jid() { sed -n 's/^submitted job \([0-9]*\).*/\1/p'; }
host() { echo "${1/#\/storage//home/koyama/data}"; }
pair() {   # sets CFG TK EP ROW GRES CPUS MEM TIME PART for one pair: the row's own command and layout
  case $1 in
    w2n) CFG=cfgs/da-ieee-access/centerpoint-ringpattern-st3d-waymo2nuscenes.yaml   # row 29334 (zy379iy1), node12 a6000, b2e2d9b
         TK=/storage/wandb/run-20261008_212958-87h61vfd/files/ckpt/checkpoint_epoch_7.pth; EP=7; ROW=29334
         GRES=2; CPUS=20; MEM=150G; TIME=22:00:00; PART=a6000 ;;
    p2n) CFG=cfgs/da-ieee-access/centerpoint-ringpattern-st3d-pandaset2nuscenes.yaml  # row 30230 (j2xg7mqu), node05 a6000_ada, db5d3ca
         TK=/storage/wandb/run-20261010_193142-lf9c36yn/files/ckpt/checkpoint_epoch_115.pth; EP=115; ROW=30230
         GRES=2; CPUS=20; MEM=150G; TIME=20:00:00; PART=a6000_ada ;;
    l2n) CFG=cfgs/da-ieee-access/centerpoint-ringpattern-v2-st3d-lyft2nuscenes.yaml  # row 41990 (afai90ea), node04 a6000_ada, 4892a6c
         TK=/storage/wandb/run-20261213_223427-itfkc9od/files/ckpt/checkpoint_epoch_30.pth; EP=30; ROW=41990
         GRES=1; CPUS=8; MEM=120G; TIME=28:00:00; PART=a6000_ada ;;
    *) echo "unknown pair $1"; exit 2 ;;
  esac
  [ -s "$(host $TK)" ] || { echo "teacher checkpoint missing: $TK"; exit 1; }
}
EV=(--partition=a6000_ada,a6000 --exclude=node[01-03] --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=02:00:00
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt)
run() { if [ "$DRY" = 1 ]; then printf '%q ' "$@"; echo; else "$@"; fi; }
if [ "$WHAT" = pt ]; then
  for p in w2n p2n l2n; do
    pair $p
    PK=$(bash analysis/ckpt_of_job.sh $ROW $EP)
    echo "$p: PL = $ROW epoch $EP ($PK), T = $TK"
    W="bash scripts/_item46_evals_20261116.sh $CFG $PK i152_PL$p; r1=\$?; bash scripts/_item46_evals_20261116.sh $CFG $TK i152_T$p; r2=\$?; exit \$((r1 + r2))"
    run env WANDB_NOTES="Item 152 (T05 §5), ANALYSIS: item 46 scorings (none = procedure check against the record, source_all) of the $p row $ROW (PL, epoch $EP) and its teacher (T), both through the student config; eval only." \
      scripts/submit.sh "${EV[@]}" --job-name=i152pt$p --wrap="bash -c '$W'"
  done
  exit 0
fi
pair $WHAT
N=i152E$WHAT
if squeue -u koyama -h -o "%j" | /usr/bin/grep -q "^$N\$"; then echo "already queued"; exit 0; fi
NOTE="Item 152 (T05 §5), ANALYSIS: twin E of the $WHAT pseudo-labelling row $ROW (seed 666) = its exact command with SELF_TRAIN.TAR.LOSS_WEIGHT 0.0 (target batches pass through BN in train mode, no target gradient), the control of pseudo-labelling for PL - T = O + G + S + L. No target label in any training. Approved by this session's user."
if [ "$DRY" = 1 ]; then
  run scripts/submit.sh --partition=$PART --exclude=node[01-03] --gres=gpu:$GRES --cpus-per-task=$CPUS --mem=$MEM --time=$TIME --job-name=$N \
    scripts/run_sourceonly_2gpu.sh $CFG 20261224_item152 i152_E_${WHAT}_s666 --pretrained_model $TK --pretrained_model_teacher $TK --seed 666 --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0
  J=DRYJOB
else
  J=$(WANDB_NOTES="$NOTE" scripts/submit.sh --partition=$PART --exclude=node[01-03] --gres=gpu:$GRES --cpus-per-task=$CPUS --mem=$MEM \
    --time=$TIME --job-name=$N \
    scripts/run_sourceonly_2gpu.sh $CFG 20261224_item152 i152_E_${WHAT}_s666 \
    --pretrained_model $TK --pretrained_model_teacher $TK --seed 666 --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0 | jid)
  [ -n "$J" ] || { echo "twin submission failed"; exit 1; }
fi
echo "twin $J"
run env WANDB_NOTES="Item 152 (T05 §5), ANALYSIS: item 46 scorings (none, source_all) of twin E $J ($WHAT, seed 666) epoch $EP; eval only." \
  scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes "${EV[@]}" --job-name=i152vE$WHAT \
  --wrap="bash scripts/_item46_evals_20261116.sh $CFG job:$J:$EP i152_E$WHAT"
