#!/usr/bin/env bash
# Item 173 rows 1b and 3 (experiments_md 20261003_05 §5): resolves the start's epoch-50 checkpoint when the job starts (the W&B run
# directory is not known at submission), then runs the standard launcher from it, as student and as frozen teacher.
#   dts   DTS's self-training (row 1b) from row 1a
#   ours  our last step (row 3) from row 2, with the config that _item173_cuts.sh wrote for that checkpoint
# Submitted by _item173_launch.sh. Usage: _item173_student.sh <dts|ours> <start job id> <seed> [extra train.py flags]
#SBATCH --output=logs/output_%j_%x.txt
#SBATCH --error=logs/error_%j_%x.txt
set -eu
ROW=${1:?dts or ours}; J=${2:?start job id}; S=${3:?seed}; shift 3
cd /home/koyama/code/ST3D/tools
K=$(bash analysis/ckpt_of_job.sh "$J" 50)
case $ROW in
  dts) CFG=cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe-dts-int255-nuscenes2kitti.yaml ;;
  ours) CFG=/home/koyama/data/item173/cuts_start/pl.yaml
        /usr/bin/grep -qF "cuts of $K," "$CFG" || { echo "$CFG does not hold the cuts of $K" >&2; exit 2; } ;;
  *) echo "unknown row $ROW" >&2; exit 2 ;;
esac
exec bash scripts/run_sourceonly_2gpu.sh "$CFG" i173_${ROW}_s$S i173_${ROW}_s$S --pretrained_model "/storage/${K#/home/koyama/data/}" \
  --pretrained_model_teacher "/storage/${K#/home/koyama/data/}" --seed "$S" "$@"
