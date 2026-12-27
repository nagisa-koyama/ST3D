#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 163, second part: second seeds, 667, of Table 6's rows UADA3D N->K (27174), UADA3D L->N (26390) and
# LiDAR Distillation W->N (stage 1 27811, stage 2 38434). Comparison rows. Each is the first seed's command (config, epochs, GPUs, batch,
# per-GPU BN, no --sync_bn, as approved) plus --seed 667, and --ddp_sampler_seed on the 2-GPU rows. LiDAR Distillation's chain is seeded
# whole: stage 1's teacher is 38714 (seed 667 of 26398's config), stage 2 starts from the new stage 1's epoch 7 as student and teacher.
# One BLAS thread per process (speed only; T05 item 165).
# LONG GPU TRAINING: only with the experiments session's user's approval, quoted in APPROVAL (refused without it).
#   APPROVAL="<the user's words, date>" DEP=afterok:<drift check> [NODE=.. CPUS=..] bash scripts/_item163_prior_launch.sh <uN2K|uL2N|LD1|LD2>
#   DRY=1 prints the submission. LD2 waits for LD1 (afterany; it needs LD1's epoch 7 and stops without it).
# Records /home/koyama/data/item163/jobs.tsv ("<row> 667 <job>"). Do not edit while a submission runs it.
set -eu
U="usage: _item163_prior_launch.sh <uN2K|uL2N|LD1|LD2>"
ROW=${1:?$U}
: "${APPROVAL:?not submitted: quote the approval of the user of the experiments session in APPROVAL}"
cd /home/koyama/code/ST3D/tools
D=cfgs/da-ieee-access; REC=/home/koyama/data/item163/jobs.tsv; touch $REC
S="--seed 667"; PRE=""
case $ROW in
  uN2K) CFG=$D/centerpoint-uada3d-nuscenes2kitti.yaml; G=2; C=16; LIM=26:00:00; REF="27174"; W="UADA3D N->K, 2 GPUs, total batch 12, epoch 20 on KITTI val"
        PRE="export ENTRY=adaptive_train.py BATCH=12; "; S="$S --ddp_sampler_seed" ;;
  uL2N) CFG=$D/centerpoint-uada3d-lyft2nuscenes.yaml; G=2; C=16; LIM=40:00:00; REF="26390"; W="UADA3D L->N, 2 GPUs, total batch 12, epoch 30 on nuScenes val"
        PRE="export ENTRY=adaptive_train.py BATCH=12; "; S="$S --ddp_sampler_seed" ;;
  LD1)  CFG=$D/centerpoint-distill-waymo2nuscenes.yaml; G=1; C=10; LIM=34:00:00; REF="27811"; W="LiDAR Distillation W->N stage 1, 1 GPU x 6, epoch 7 on nuScenes val"
        T=$(bash analysis/ckpt_of_job.sh 38714 7); S="$S --pretrained_model_teacher ${T/#\/home\/koyama\/data//storage}" ;;
  LD2)  CFG=$D/centerpoint-distill-stage2-waymo2nuscenes.yaml; G=1; C=10; LIM=30:00:00; REF="38434"; W="LiDAR Distillation W->N stage 2 (the row), 1 GPU x 6, epoch 7 on nuScenes val"
        J1=$(awk '$1 == "LD1" && $2 == 667 {print $3}' $REC | tail -1); [ -n "$J1" ] || { echo "submit LD1 first" >&2; exit 1; }
        DEP=afterany:$J1; PRE="K=\$(bash analysis/ckpt_of_job.sh $J1 7) || exit 1; K=/storage\${K#/home/koyama/data}; "
        S="$S --pretrained_model \$K --pretrained_model_teacher \$K" ;;
  *) echo "$U" >&2; exit 1 ;;
esac
[ "${DRY:-0}" = 1 ] || [ -z "$(git status --porcelain -- $CFG)" ] || { echo "uncommitted changes in $CFG" >&2; exit 1; }
if /usr/bin/grep -qE "^$ROW 667 " $REC; then echo "$ROW 667 already submitted: $(/usr/bin/grep -E "^$ROW 667 " $REC)"; exit 0; fi
export WANDB_NOTES="Item 163 (T05 §5), comparison row, seed 667, the second seed of $REF: $W, Car BEV / 3D AP_R40 @0.7. Per-GPU BN, as the first seed. User's approval: $APPROVAL"
CMD=(scripts/submit.sh ${DEP:+--dependency=$DEP --kill-on-invalid-dep=yes} --partition=a6000_ada,a6000,a100 ${NODE:+--nodelist=$NODE} --exclude='node[01-03]'
     --gres=gpu:$G --cpus-per-task=${CPUS:-$C} --mem=150G --time=$LIM --job-name=i163$ROW --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt
     --wrap="export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; ${PRE}bash scripts/run_sourceonly_2gpu.sh $CFG 20261227_item163_s667 i163_${ROW}_s667 $S")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
J=$("${CMD[@]}" | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "submission failed" >&2; exit 1; }
echo "$ROW 667 $J" >> $REC
echo "item 163: $ROW s667 submitted as $J"
