#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 132: ST3D and DTS at their released settings on N->K and W->N (stages A and B; this
# session's user approved them on 2026-12-16, 「AB」). ANALYSIS rows. Run only after the smokes (_item132_smoke.sh) passed.
# Every row: one-class CenterPoint, 4 GPUs x 8 = global batch 32, seeds 666 / 667 (667 with --ddp_sampler_seed), every
# epoch scored in-run on the target val. Every step is chained in Slurm, so the chains survive a master reboot.
#   A1  ST3D N->K x 2 seeds from (O)'s start (40173's best epoch, /storage/item131/O/start/start_best.pth).
#   A2  DTS start (50 epochs) -> PICK (CPU, afterany; best epoch by Car moderate BEV on KITTI val) -> DTS N->K x 2 seeds
#       (afterok), the picked epoch as student and frozen teacher.
#   B1  Waymo start (30 epochs) -> PICK (CPU, afterany; best epoch by Car BEV on nuScenes val, all objects) -> ST3D W->N
#       x 2 seeds (afterok).
#   B2  DTS Waymo start (30 epochs, per-row beam drop) -> PICK -> DTS W->N x 2 seeds (afterok), the picked epoch as student and
#       frozen teacher.
#   B2R B2 restarted with nuScenes intensity / 255 (this session's user, 2026-12-18 ~18:15 JST, 「255で割って再開」): the Waymo
#       start 40601 kept, its 30 checkpoints rescored on nuScenes val with intensity / 255 (1 GPU, test.py --eval_all) -> PICK
#       from that log -> DTS W->N x 2 seeds with intensity / 255 (afterok).
# Usage: _item132_launch.sh <A1|A2|B1|B2|B2R>... ; job ids go to /home/koyama/data/item132/jobs.txt. DRY=1 prints only.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item132
D=cfgs/da-ieee-access/item132
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
H="Item 132 (T05 §5 item 132; ANALYSIS: every setting but the model as released, with a best-epoch start chosen on the target val - never a method row; this session's user approved stages A and B)"
G="--gres=gpu:4 --cpus-per-task=32 --mem=200G --partition=a6000_ada,a6000"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
rec() { [ "${DRY:-0}" = 1 ] && echo "$*" || echo "$(date '+%F %H:%M') $*" | tee -a $OUT/jobs.txt; }
mkdir -p $OUT

seeds() {   # $1 tag  $2 cfg  $3 dependency ('' = none)  $4 hours  $5 notes  $6.. extra train.py args
  local TAG=$1 CFG=$2 DEP=$3 T=$4 N=$5; shift 5
  local SEED X J R="" DEPARGS=""
  [ -n "$DEP" ] && DEPARGS="--dependency=afterok:$DEP --kill-on-invalid-dep=yes"
  for SEED in 666 667; do
    X=""; [ $SEED = 667 ] && X="--ddp_sampler_seed"
    J=$(BATCH=32 WANDB_NOTES="$H: $N, seed $SEED; every epoch scored in-run" \
      run scripts/submit.sh $DEPARGS $G --time=$T:00:00 --exclude='node[01-03]' --job-name=i132${TAG}$SEED \
      scripts/run_sourceonly_2gpu.sh $CFG i132_${TAG}_s$SEED i132_${TAG}_s$SEED "$@" --seed $SEED $X | jid)
    [ -n "$J" ] || { echo "$TAG seed $SEED not submitted" >&2; exit 2; }
    R="$R $J"
  done
  echo $R
}

pick() {   # $1 start job  $2 job name of the start  $3 epochs  $4 out dir  $5 tag
  WANDB_NOTES="CPU only, no W&B: $H: pick the self-training start of $5 = the best epoch of $1 by Car BEV on the target val (the release's instruction), copy it to $4/start_best.pth" \
    run scripts/submit.sh --dependency=afterany:$1 --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=2 \
    --mem=8G --time=00:30:00 --job-name=i132pk$5 --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="singularity exec --bind /home/koyama/data/:/storage $SIF python3 analysis/item131_O_start_pick.py pick --log logs/error_${1}_$2.txt --epochs $3 --out_dir $4" | jid
}

for ROW in "$@"; do
case $ROW in
A1)
  R=$(seeds A1 $D/centerpoint-car-official-st3d-nuscenes2kitti.yaml "" 12 \
    "A1 ST3D N->K with the released values (target only, no DSNorm, cuts 0.5 / 0.2 on CenterHead's class score, the model under training relabels at epoch 0 and every 2 epochs, memory ensemble consistency 0.1 with voting 2 / 3, PROG_AUG off, target ROS [0.95,1.05] + object rotation p 0.8, score 0.2 / NMS 0.01, 30 epochs, LR 0.0015) from (O)'s start 40173 epoch 38" \
    --pretrained_model /storage/item131/O/start/start_best.pth) || exit 2
  rec "A1 st3d_n2k $R"
  ;;
A2)
  [ "${DRY:-0}" = 1 ] || { [ -e $OUT/dts_n2k/start/start_best.pth ] && { echo "DTS start already picked" >&2; exit 1; }; }
  S=$(BATCH=32 WANDB_NOTES="$H: A2's DTS START. One-class CenterPoint, source only on nuScenes with the released pretraining recipe (= (O)'s start 40173: ROS [0.75,1.0], flip, rot +-pi/4, scale [0.95,1.05], SHIFT 1.8 / KITTI 1.6, 5 pts/voxel, 80k/90k voxels, score 0.1, NMS 0.01, 50 epochs, LR 0.003) plus RBRS up-sampling (32 rings, p 0.5, phi 0.03) and DTS's x y z intensity input at raw scales (nuScenes 0-255, KITTI 0-1); seed 666; all 50 epochs scored in-run on KITTI val" \
    run scripts/submit.sh $G --time=24:00:00 --exclude='node[01-04],node06' --job-name=i132Dst \
    scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-dts-start-nuscenes2kitti.yaml i132_dts_start i132_dts_start --seed 666 | jid)
  [ -n "$S" ] || { echo "DTS start not submitted" >&2; exit 2; }
  P=$(pick $S i132Dst 50 $OUT/dts_n2k/start Dn2k)
  [ -n "$P" ] || { echo "DTS pick not submitted" >&2; exit 2; }
  R=$(seeds A2 $D/centerpoint-car-official-dts-nuscenes2kitti.yaml $P 12 \
    "A2 DTS N->K with the released values on item 51's port (x y z intensity input, target only, pseudo-labels once at epoch 0 from the frozen start, cuts 0.6 / 0.6 on CenterHead's class score, student 64-ring views at keep 0.75 and the teacher's own 0.75 mask, EMA 0.999, OGA 0.3 x (0.6 inter + 0.4 GLR) + 0.05 object, score 0.2 / NMS 0.01, 10 epochs, LR 0.0015) from the best epoch of the DTS start $S (pick $P)" \
    --pretrained_model /storage/item132/dts_n2k/start/start_best.pth \
    --pretrained_model_teacher /storage/item132/dts_n2k/start/start_best.pth) || exit 2
  rec "A2 dts_start $S pick $P dts_n2k $R"
  ;;
B1)
  [ "${DRY:-0}" = 1 ] || { [ -e $OUT/st3d_w2n/start/start_best.pth ] && { echo "Waymo start already picked" >&2; exit 1; }; }
  S=$(BATCH=32 WANDB_NOTES="$H: B1's WAYMO START, ST3D's W->N pretraining recipe with CenterPoint: Car only (Waymo Vehicle), boxes with length outside [1, 10] m dropped, every 2nd frame, flip / rot +-pi/4 / scale [0.95,1.05] (no object scaling), SHIFT 0 / nuScenes 1.8, 5 pts/voxel, 80k/90k voxels, score 0.1, NMS 0.01, 30 epochs, LR 0.003; seed 666; all 30 epochs scored in-run on nuScenes val" \
    run scripts/submit.sh $G --time=40:00:00 --exclude='node[01-03]' --job-name=i132Wst \
    scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-start-waymo2nuscenes.yaml i132_w_start i132_w_start --seed 666 | jid)
  [ -n "$S" ] || { echo "Waymo start not submitted" >&2; exit 2; }
  P=$(pick $S i132Wst 30 $OUT/st3d_w2n/start Bw2n)
  [ -n "$P" ] || { echo "Waymo pick not submitted" >&2; exit 2; }
  R=$(seeds B1 $D/centerpoint-car-official-st3d-waymo2nuscenes.yaml $P 12 \
    "B1 ST3D W->N with the released values (target only, ONE pseudo-label pass at epoch 0, cuts 0.5 / 0.2 on CenterHead's class score, no memory ensemble, PROG_AUG off, target flip / rot +-0.3925 / scale [0.95,1.05], score 0.2 / NMS 0.01, 15 epochs, LR 0.0015) from the best epoch of the Waymo start $S (pick $P)" \
    --pretrained_model /storage/item132/st3d_w2n/start/start_best.pth) || exit 2
  rec "B1 w_start $S pick $P st3d_w2n $R"
  ;;
B2)
  [ "${DRY:-0}" = 1 ] || { [ -e $OUT/dts_w2n/start/start_best.pth ] && { echo "DTS Waymo start already picked" >&2; exit 1; }; }
  S=$(BATCH=32 WANDB_NOTES="$H: B2's DTS WAYMO START = B1's Waymo start recipe (Car only, length mask [1, 10] m, every 2nd frame, flip / rot +-pi/4 / scale, SHIFT 0 / 1.8, 5 pts/voxel, 80k/90k voxels, score 0.1, NMS 0.01, 30 epochs, LR 0.003) plus DTS's per-row beam drop (BEAM 200 keep probabilities over the range-image rows of all five lidars, one flag per row index per frame) and x y z intensity input (Waymo tanh, nuScenes 0-255); seed 666; all 30 epochs scored in-run on nuScenes val" \
    run scripts/submit.sh $G --time=40:00:00 --exclude='node[01-03]' --job-name=i132DWst \
    scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-dts-start-waymo2nuscenes.yaml i132_dts_w_start i132_dts_w_start --seed 666 | jid)
  [ -n "$S" ] || { echo "DTS Waymo start not submitted" >&2; exit 2; }
  P=$(pick $S i132DWst 30 $OUT/dts_w2n/start Dw2n)
  [ -n "$P" ] || { echo "DTS Waymo pick not submitted" >&2; exit 2; }
  R=$(seeds B2 $D/centerpoint-car-official-dts-waymo2nuscenes.yaml $P 12 \
    "B2 DTS W->N with the released values (x y z intensity input, target only, pseudo-labels once at epoch 0 from the frozen start, cuts 0.5 / 0.2 on CenterHead's class score, student = RBRS-up-sampled nuScenes frame (32 rings, p 0.5, phi 0.03), teacher = its original points, EMA 0.999, OGA 0.3 x (0.6 inter + 0.4 GLR) + 0.05 object, target flip / rot +-0.3925 / scale, score 0.2 / NMS 0.01, 15 epochs, LR 0.0015) from the best epoch of the DTS Waymo start $S (pick $P)" \
    --pretrained_model /storage/item132/dts_w2n/start/start_best.pth \
    --pretrained_model_teacher /storage/item132/dts_w2n/start/start_best.pth) || exit 2
  rec "B2 dts_w_start $S pick $P dts_w2n $R"
  ;;
A1R)
  # A1 after the /home quota failure of 2026-12-17 ~01:02 (T05 item 132): 40233 (seed 666) died writing ps_label_e24.pkl,
  # 40234 (seed 667) lost node12 at 00:50 and its requeued restart died on the quota. Each seed resumes from the last
  # checkpoint before the failure whose pseudo-labels are whole (torch.load checked): seed 666 from epoch 23 (its
  # ps_label_e24.pkl is truncated, and epoch 23 reads e22), seed 667 from epoch 21 (reads e20); resume_pseudo_labels
  # takes the newest ps_label_e<k>.pkl with k <= the start epoch from the first run. The first runs' checkpoints were
  # never scored (the end-of-run scoring never ran), so a 1-GPU job scores them now with test.py --eval_all.
  R=""
  for X in "666 run-20261216_223431-ub10l9et 23" "667 run-20261216_223322-o9qpzrud 21"; do
    set -- $X; SEED=$1; RUNDIR=$2; EP=$3
    XS=""; [ $SEED = 667 ] && XS="--ddp_sampler_seed"
    J=$(BATCH=32 WANDB_NOTES="$H: A1 ST3D N->K seed $SEED RESUMED from $RUNDIR epoch $EP after the 2026-12-17 /home quota failure; same config and args plus --ckpt; epochs after $EP scored in-run" \
      run scripts/submit.sh $G --time=6:00:00 --exclude='node[01-03]' --job-name=i132A1R$SEED \
      scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-st3d-nuscenes2kitti.yaml i132_A1_s${SEED}_resume i132_A1_s${SEED}_resume \
      --pretrained_model /storage/item131/O/start/start_best.pth \
      --ckpt /storage/wandb/$RUNDIR/files/ckpt/checkpoint_epoch_$EP.pth --seed $SEED $XS | jid)
    [ -n "$J" ] || { echo "A1 seed $SEED resume not submitted" >&2; exit 2; }
    E=$(WANDB_NOTES="$H: score every checkpoint of A1 seed $SEED's first run $RUNDIR (epochs 1-$EP used; the resumed run $J supplies the later ones) on KITTI val, same config, test.py --eval_all" \
      run scripts/submit.sh --partition=a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=03:00:00 \
      --job-name=i132A1E$SEED --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="bash analysis/eval_checkpoint.sh $D/centerpoint-car-official-st3d-nuscenes2kitti.yaml /home/koyama/data/wandb/$RUNDIR/files/ckpt/checkpoint_epoch_1.pth i132_A1_s${SEED}_first i132_A1_s${SEED}_first --eval_all --ckpt_dir /storage/wandb/$RUNDIR/files/ckpt" | jid)
    [ -n "$E" ] || { echo "A1 seed $SEED first-run scoring not submitted" >&2; exit 2; }
    R="$R $J eval $E"
  done
  rec "A1R st3d_n2k_resume$R"
  ;;
B2R)
  # B2 stopped on 2026-12-18 17:23 JST (T05 item 132): as released, the Waymo start trains on tanh intensity (0-1) and met
  # nuScenes intensity at 0-255; 40601 scored Car BEV 0.00 on nuScenes val from epoch 4, and 40.24 at epoch 30 with
  # INTENSITY_SCALE 255 (diagnostic 40939). Training the start never reads nuScenes, so 40601 is kept: its checkpoints are
  # rescored with the division, the pick reads that log, and the seeds run B2's values with the division (the one change).
  [ "${DRY:-0}" = 1 ] || { [ -e $OUT/dts_w2n/start_int255/start_best.pth ] && { echo "B2R start already picked" >&2; exit 1; }; }
  RUN=run-20261218_083941-zr1wq6vh
  TW=cfgs/da-ieee-access-analysis/item132/centerpoint-car-official-dts-start-waymo2nuscenes-eval-intensity255.yaml
  E=$(WANDB_NOTES="$H: B2R, the DTS Waymo start 40601 ($RUN), all 30 checkpoints rescored on nuScenes val with nuScenes intensity / 255 (INTENSITY_SCALE; in-run with raw 0-255 it scored 0.00 BEV from epoch 4); the pick reads this log" \
    run scripts/submit.sh --partition=a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:1 --cpus-per-task=8 --mem=64G \
    --time=04:00:00 --job-name=i132DWr255 --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="bash analysis/eval_checkpoint.sh $TW /home/koyama/data/wandb/$RUN/files/ckpt/checkpoint_epoch_1.pth i132_dts_w_start_int255 i132_dts_w_start_int255 --eval_all --ckpt_dir /storage/wandb/$RUN/files/ckpt" | jid)
  [ -n "$E" ] || { echo "B2R rescoring not submitted" >&2; exit 2; }
  P=$(pick $E i132DWr255 30 $OUT/dts_w2n/start_int255 Dw2n255)
  [ -n "$P" ] || { echo "B2R pick not submitted (rescoring $E in)" >&2; exit 2; }
  R=$(seeds B2R $D/centerpoint-car-official-dts-waymo2nuscenes-int255.yaml $P 12 \
    "B2R DTS W->N with the released values except nuScenes intensity / 255 (INTENSITY_SCALE, the one change; x y z intensity input, target only, pseudo-labels once at epoch 0 from the frozen start, cuts 0.5 / 0.2 on CenterHead's class score, RBRS-up-sampled student, EMA 0.999, OGA, 15 epochs, LR 0.0015) from the best epoch of the DTS Waymo start 40601 rescored with the division ($E, pick $P)" \
    --pretrained_model /storage/item132/dts_w2n/start_int255/start_best.pth \
    --pretrained_model_teacher /storage/item132/dts_w2n/start_int255/start_best.pth) || exit 2
  rec "B2R dts_w_start_rescore $E pick $P dts_w2n_int255 $R"
  ;;
*) echo "unknown row $ROW (A1, A1R, A2, B1, B2, B2R)" >&2; exit 2 ;;
esac
done
