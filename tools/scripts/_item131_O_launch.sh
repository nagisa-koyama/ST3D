#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 131 (O): every setting but the model as released. ANALYSIS rows; this session's
# user approved the (O) GPU jobs on 2026-12-15 (about 21:20 JST). Run only after the smoke (_item131_O_smoke.sh) passed.
#   1. START: one-class CenterPoint, source only on nuScenes, the released start recipe; 4 GPUs x 8 = global batch 32;
#      seed 666; all 50 epochs scored in-run on KITTI val.
#   2. PICK (CPU, afterany): analysis/item131_O_start_pick.py chooses the best epoch by Car moderate BEV and copies it
#      to /home/koyama/data/item131/O/start/start_best.pth (refuses on a missing epoch, so the rows below never start).
#   3. ST3D++ rows (afterok on PICK): seeds 666 and 667 (667 with --ddp_sampler_seed), 4 GPUs x 8, from start_best.pth;
#      all 30 epochs scored in-run on KITTI val.
# Every job is chained in Slurm, so the chain survives a master reboot. Job ids go to /home/koyama/data/item131/O/jobs.txt.
# DRY=1 prints the commands only.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item131/O
D=cfgs/da-ieee-access/item131
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
H="Item 131 (O) (T05 §5 item 131 (O); ANALYSIS: every setting but the model as released, incl. ROS [0.75,1.0], the release's SHIFT_COOR and a best-epoch start/reading chosen on KITTI val - never a method row; this session's user approved)"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
mkdir -p $OUT
[ "${DRY:-0}" = 1 ] || { [ -e $OUT/jobs.txt ] && { echo "$OUT/jobs.txt exists: already launched" >&2; exit 1; }; }

S=$(BATCH=32 WANDB_NOTES="$H: the START. One-class (Car) CenterPoint, source only on nuScenes with the released pretraining recipe (ROS [0.75,1.0], flip, rot +-0.3925, scale [0.95,1.05], SHIFT 1.8 / KITTI 1.6, 5 pts/voxel, 80k/90k voxels, score 0.1, NMS 0.01, 50 epochs, adam_onecycle LR 0.003, global batch 32 = 4 GPUs x 8, per-GPU BN), seed 666; all 50 epochs scored in-run on KITTI val" \
  run scripts/submit.sh --gres=gpu:4 --cpus-per-task=32 --mem=200G --time=24:00:00 --exclude='node[01-03]' \
  --partition=a6000_ada,a6000 --job-name=i131Ost \
  scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-start-nuscenes2kitti.yaml i131O_start i131O_start --seed 666 | jid)
[ -n "$S" ] || { echo "start not submitted" >&2; exit 2; }

P=$(WANDB_NOTES="CPU only, no W&B: $H: pick the self-training start = the best epoch of $S by Car moderate BEV on KITTI val (the release's instruction), copy it to $OUT/start/start_best.pth" \
  run scripts/submit.sh --dependency=afterany:$S --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=2 \
  --mem=8G --time=00:30:00 --job-name=i131Opk --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="singularity exec --bind /home/koyama/data/:/storage $SIF python3 analysis/item131_O_start_pick.py pick --log logs/error_${S}_i131Ost.txt --epochs 50 --out_dir $OUT/start" | jid)
[ -n "$P" ] || { echo "pick not submitted" >&2; exit 2; }

R=""
for SEED in 666 667; do
  X=""; [ $SEED = 667 ] && X="--ddp_sampler_seed"
  J=$(BATCH=32 WANDB_NOTES="$H: ST3D++ with the released self-training values (cuts 0.5 / 0.2 on CenterHead's class score, source heatmap weight 0 and box weight 1, memory ensemble consistency 0.1 with voting 2 / 3, DSNorm, the model under training relabels every 2 epochs, LR 0.0015, 30 epochs, global batch 32 = 4 GPUs x 8; source augmentation ROS + object rotation p 0.8), from the best epoch of $S (pick $P), seed $SEED; all 30 epochs scored in-run on KITTI val" \
    run scripts/submit.sh --dependency=afterok:$P --kill-on-invalid-dep=yes --gres=gpu:4 --cpus-per-task=32 --mem=200G \
    --time=12:00:00 --exclude='node[01-03]' --partition=a6000_ada,a6000 --job-name=i131Os$SEED \
    scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-st3dpp-nuscenes2kitti.yaml i131O_st_s$SEED i131O_st_s$SEED \
    --pretrained_model /storage/item131/O/start/start_best.pth --seed $SEED $X | jid)
  R="$R $J"
done
echo "start $S pick $P st3dpp$R" | tee "$([ "${DRY:-0}" = 1 ] && echo /dev/null || echo $OUT/jobs.txt)"
