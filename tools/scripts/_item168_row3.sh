#!/usr/bin/env bash
# Item 168 row 3 (experiments_md 20261003_05 §5): resolves row 2's epoch-30 checkpoint when the job starts (the W&B run directory is
# not known at submission), then runs the standard launcher with the config that _item168_cuts.sh wrote for that checkpoint.
# Submitted by _item168_launch.sh. Usage: _item168_row3.sh <row 2 job id> <seed> [extra train.py flags]
#SBATCH --output=logs/output_%j_%x.txt
#SBATCH --error=logs/error_%j_%x.txt
set -eu
J=${1:?row 2 job id}; S=${2:?seed}; shift 2
cd /home/koyama/code/ST3D/tools
K=$(bash analysis/ckpt_of_job.sh "$J" 30)
CFG=/home/koyama/data/item168/cuts_start/pl.yaml
/usr/bin/grep -qF "cuts of $K," "$CFG" || { echo "$CFG does not hold the cuts of $K" >&2; exit 2; }
exec bash scripts/run_sourceonly_2gpu.sh "$CFG" i168_M_s$S i168_M_s$S --pretrained_model "/storage/${K#/home/koyama/data/}" \
  --pretrained_model_teacher "/storage/${K#/home/koyama/data/}" --seed "$S" "$@"
