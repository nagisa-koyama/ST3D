#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 94: cut passes for L->N's method row (27594 / 28304) retrained with the paper's label-free
# cuts, GPU part. Teacher ldb35c2o epoch 30 (job 25835), score floor 0.0001, no W&B, ONE GPU. The rules were pre-declared in
# 20261004_01 §5e and run with the tools unchanged (decision B):
#   rule A (NEG_THRESH):   nuScenes TRAIN through 27594's own config; its SELF_TRAIN.TEACHER_ADABN adapts the teacher on
#                          nuScenes TRAIN first, as train.py does for the row
#   rule B (SCORE_THRESH): Lyft val through the teacher's own source block, the teacher ADAPTED on nuScenes TRAIN
#                          (gen_adapted_teacher_pass.py --stats_cfg 27594's config: the R-route's choice for branch-3b rows,
#                          20261022_07 §2.1)
#   beside, never used:    Lyft val with the teacher AS TRAINED (source statistics; the flat config has no TEACHER_ADABN)
# The rules, the cut application and the checks follow on CPU: scripts/_item94_cut_checks_20261203.sh.
#   bash scripts/_item94_cuts_20261203.sh          (inside a 1-GPU allocation)
# Exit non-zero if any pass fails. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
CK=/storage/wandb/run-20260924_111041-ldb35c2o/files/ckpt/checkpoint_epoch_30.pth
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
ROW=cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-lyft2nuscenes.yaml
BIND="--bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D"
OUT=/storage/pseudo_labels/item94_l2n
FAIL=0
echo "=== item 94 cut passes: ldb35c2o epoch 30; live HEAD $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
run() {  # name, then the python arguments
  local name=$1; shift
  singularity exec --nv $BIND "$SIF" python "$@"
  local rc=$?; echo "$name exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
}
run "nuScenes train, adapted teacher (rule A)" $P/generate_pseudo_labels.py --cfg_file $ROW --teacher_ckpt $CK \
  --out_dir ${OUT}_nuscenes_train_adabn --thresh 0.0001
run "Lyft val, adapted teacher (rule B)" $P/gen_adapted_teacher_pass.py \
  --cfg_file $P/cfgs/item94_ldb35c2o_adabn_on_lyft_val.yaml --stats_cfg $ROW --teacher_ckpt $CK \
  --out_dir ${OUT}_lyft_val_adabn --thresh 0.0001
run "Lyft val, teacher as trained (beside)" $P/generate_pseudo_labels.py \
  --cfg_file $P/cfgs/item94_ldb35c2o_astrained_on_lyft_val.yaml --teacher_ckpt $CK \
  --out_dir ${OUT}_lyft_val_astrained --thresh 0.0001
echo "=== item 94 cut passes done: $FAIL failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
