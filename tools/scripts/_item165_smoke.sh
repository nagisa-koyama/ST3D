#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 165: smoke of IA-SSD's single-sweep-density control (N->K), 1 GPU, 16 frames (--use_subset), three
# epochs, the calibration over 20 frames; then the crop twin scores the last checkpoint. Not a result: it must calibrate both
# platforms, train with finite losses, save, and score.   bash scripts/_item165_smoke.sh   (1-GPU allocation, from ST3D/tools)
set -u
cd /home/koyama/code/ST3D/tools
D=cfgs/da-ieee-access-analysis/item165/iassd-item165-eq-nuscenes2kitti
bash scripts/run_sourceonly_2gpu.sh $D.yaml i165_smoke i165_smoke --use_subset --epochs 3 --num_epochs_to_eval 1 --workers 4 \
  --set DATA_CONFIGS.NUSCENES_N008.HIST_DIST_FRAMES 20 DATA_CONFIGS.NUSCENES_N015.HIST_DIST_FRAMES 20 || { echo "smoke run failed"; exit 1; }
C=$(bash analysis/ckpt_of_job.sh "$SLURM_JOB_ID" 3) || { echo "no epoch-3 checkpoint"; exit 1; }
bash analysis/eval_checkpoint.sh $D-fovtar.yaml "$C" smoke_crop i165_smoke || { echo "crop scoring failed"; exit 1; }
echo "SMOKE OK"
