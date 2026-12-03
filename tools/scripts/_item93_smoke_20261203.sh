#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93: a plumbing smoke of the LayerNorm self-training path, BEFORE check 3 (which stays as
# designed: N->K, a few hundred iterations, T_acc's checkpoint; 16 frames cannot show a falling loss).
# L->N, because its stage 1+2 teacher exists (74b's 37557, W&B wxnuaoqv, epoch 30): init and teacher = that checkpoint,
# the item 93 L->N student config, 1 GPU x 6, seed 666, ONE epoch on --use_subset (16 source and 16 target frames).
#   3b: as the row will run (pseudo-label loss on)
#   3a: the same plus --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0 (item 46's E twin)
# then a CPU job, afterok on 3b: analysis/target_dump.py on the 16 target frames with 3b's pseudo-labels (checklist rule 4).
# What to read: two "[norm_swap] ... 34 BatchNorm layers replaced" lines per smoke (student and teacher), the teacher load,
# a finite loss, 3a's LOSS_WEIGHT 0.0 with the target loss computed but zero-weighted, and the dump's checks.
#   bash scripts/_item93_smoke_20261203.sh        (DRY=1 prints the commands only)
set -u
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access-analysis/item93/centerpoint-item93-s-st3d-lyft2nuscenes.yaml
CK=/storage/wandb/run-20261129_151255-wxnuaoqv/files/ckpt/checkpoint_epoch_30.pth
[ -f ${CK/\/storage/\/home\/koyama\/data} ] || { echo "missing ${CK/\/storage/\/home\/koyama\/data}" >&2; exit 1; }
OUT=/home/koyama/data/item93/smoke
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
sub() {  # name extra...
  local n=$1; shift
  local cmd=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=10 --mem=96G --time=03:00:00
             --exclude=node03 --job-name=i93sm$n scripts/run_sourceonly_2gpu.sh $CFG 20261203_item93_smoke i93_smoke_l2n_$n
             --pretrained_model $CK --pretrained_model_teacher $CK --seed 666 --epochs 1 --use_subset "$@")
  if [ "${DRY:-0}" = 1 ]; then echo "${cmd[*]}" >&2; return; fi
  WANDB_NOTES="Item 93 (T05 §5) plumbing smoke $n (before check 3) of the LayerNorm self-training path, L->N student config, init and teacher 37557 ep30, one epoch on --use_subset; not a result" \
    "${cmd[@]}" < /dev/null | tee /dev/stderr | jid
}
mkdir -p $OUT
B=$(sub 3b); A=$(sub 3a --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0)
[ "${DRY:-0}" = 1 ] && exit 0
[ -n "$B" ] && [ -n "$A" ] || { echo "smokes not both submitted (3b ${B:-none}, 3a ${A:-none})" >&2; exit 3; }
D=$(WANDB_NOTES="CPU only, no W&B: item 93 plumbing smoke, target dump of smoke $B's pseudo-labels" \
  scripts/submit.sh --dependency=afterok:$B --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 --mem=32G \
  --time=01:00:00 --job-name=i93dump --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/_item93_dump_20261203.sh $B $CFG 16" < /dev/null | tee /dev/stderr | jid)
echo "3b $B 3a $A dump ${D:-none}" | tee $OUT/jobs
