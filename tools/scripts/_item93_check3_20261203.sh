#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93, check 3 as designed: a GPU smoke of the N->K 3b row with T_acc's epoch-20 checkpoint
# as init and frozen teacher, its final cuts in the config, 1 GPU x 6, seed 666:
#   3b smoke: ONE epoch on the full data (thousands of iterations: the loss must be finite and falling), KITTI val at the end
#   3a smoke: the twin (--set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0), one epoch on --use_subset; its log must show the weight 0.0
#             and a target loss computed but zero-weighted
#   CPU job, afterok on the 3b smoke: target dump of 20 KITTI train frames with the 3b smoke's own pseudo-labels (rule 4)
# Read the three logs, then write /home/koyama/data/item93/check3 by hand if they pass; the student launcher needs it.
#   bash scripts/_item93_check3_20261203.sh          (DRY=1 prints the commands only)
set -u
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access-analysis/item93/centerpoint-item93-s-accum-st3d-nuscenes2kitti.yaml
OUT=/home/koyama/data/item93
TJ=$(cut -d' ' -f1 $OUT/t_acc 2>/dev/null)
[ -n "$TJ" ] || { echo "T_acc not submitted" >&2; exit 1; }
CK=$(bash analysis/ckpt_of_job.sh $TJ 20) || { echo "no epoch-20 checkpoint of T_acc $TJ" >&2; exit 1; }
CK=${CK/\/home\/koyama\/data/\/storage}
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
sub() {  # name time extra...
  local n=$1 t=$2; shift 2
  local c=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=10 --mem=150G --time=$t
           --exclude=node03 --job-name=i93c3$n scripts/run_sourceonly_2gpu.sh $CFG 20261203_item93_check3 i93_check3_n2k_$n
           --pretrained_model $CK --pretrained_model_teacher $CK --seed 666 --epochs 1 "$@")
  if [ "${DRY:-0}" = 1 ]; then echo "${c[*]}" >&2; return; fi
  WANDB_NOTES="Item 93 (T05 §5) check 3, smoke $n of the N->K 3b path: T_acc $TJ epoch 20 as init and teacher, one epoch; not a result" \
    "${c[@]}" < /dev/null | tee /dev/stderr | jid
}
if [ "${DRY:-0}" != 1 ]; then
  [ -e $OUT/check3_jobs ] && { echo "already submitted: $(cat $OUT/check3_jobs)" >&2; exit 1; }
  /usr/bin/grep -q "CUTS PENDING" $CFG && { echo "$CFG still says CUTS PENDING" >&2; exit 1; }
  Q=$(squeue -u koyama -h | wc -l)
  [ $((Q + 3)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need 3" >&2; exit 2; }
fi
B=$(sub 3b 04:00:00); A=$(sub 3a 01:30:00 --use_subset --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0)
[ "${DRY:-0}" = 1 ] && exit 0
[ -n "$B" ] && [ -n "$A" ] || { echo "smokes not both submitted (3b ${B:-none}, 3a ${A:-none})" >&2; exit 3; }
D=$(WANDB_NOTES="CPU only, no W&B: item 93 check 3, target dump of smoke $B's pseudo-labels (20 KITTI train frames)" \
  scripts/submit.sh --dependency=afterok:$B --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 --mem=32G \
  --time=01:00:00 --job-name=i93c3dmp --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/_item93_dump_20261203.sh $B $CFG 20" < /dev/null | tee /dev/stderr | jid)
echo "3b $B 3a $A dump ${D:-none}" | tee $OUT/check3_jobs
