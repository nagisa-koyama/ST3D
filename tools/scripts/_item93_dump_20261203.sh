#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93, plumbing smoke (CPU part): the target dump of a smoke's pseudo-labels (checklist rule 4).
# The smoke's W&B run directory is read from its log at run time; its pseudo-labels are <run>/files/ps_label/ps_label_e0.pkl.
#   bash scripts/_item93_dump_20261203.sh <smoke job> <cfg> <n_frames>       (inside a Slurm CPU job, from ST3D/tools)
set -u
cd /home/koyama/code/ST3D/tools
J=${1:?usage: _item93_dump_20261203.sh <smoke job> <cfg> <n_frames>}; CFG=${2:?cfg}; N=${3:?n_frames}
R=$(cat logs/output_${J}_*.txt logs/error_${J}_*.txt 2>/dev/null | tr '\r' '\n' \
    | sed -n 's#.*Run data is saved locally in /storage/\(wandb/run-[^ ]*\).*#\1#p' | head -1)
[ -n "$R" ] || { echo "no W&B run directory in the log of $J" >&2; exit 1; }
PS=/home/koyama/data/$R/files/ps_label/ps_label_e0.pkl
ls -la $PS || exit 1
singularity exec --bind /home/koyama/data/:/storage /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif \
  python analysis/target_dump.py $CFG TAR $N /storage/$R/files/ps_label/ps_label_e0.pkl 2>&1 | /usr/bin/grep -v " is loaded"
exit ${PIPESTATUS[0]}
