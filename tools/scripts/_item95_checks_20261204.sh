#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 95 (design fixed before any new cell is scored): the CPU job before the evaluation.
# From ST3D/tools, on the host; a Slurm CPU job. (1) Builds the P_s->N test-time table pandaspin2nuscenes_{rings,global}.npz
# (nuScenes TRAIN keyframes onto Pandar64 TRAIN, 300 frames each, no labels; as the 2026-10-04 waymo2nuscenes table), unless
# it exists; (2) analysis/item95_checks.py on 40 nuScenes val frames. Output /home/koyama/data/item95/checks.txt; exit 1 on
# any failure, and then no evaluation is submitted. Do not edit while a job runs it.
#   bash scripts/_item95_checks_20261204.sh
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
OUT=/home/koyama/data/item95
mkdir -p $OUT
run() { singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }
F=0
{
echo "=== item95 P_s->N test-time table ($(date '+%F %T'), job ${SLURM_JOB_ID:-none}, $(git log -1 --format=%h))"
if [ -e /home/koyama/data/intensity_tables/pandaspin2nuscenes_rings.npz ]; then
  echo "pandaspin2nuscenes_rings.npz exists: not rebuilt"
else
  run python3 analysis/intensity_testtime_tables.py --cfg cfgs/da-ieee-access-intensity/centerpoint-xi-pandaspin2nuscenes.yaml \
    --out_prefix /storage/intensity_tables/pandaspin2nuscenes --frames 300 || F=$((F+1))
fi
echo "=== item95 checks ($(date '+%F %T'))"
run python3 analysis/item95_checks.py --frames 40 || F=$((F+1))
echo "=== item95 checks done: failures $F ($(date '+%F %T'))"
} 2>&1 | tee $OUT/checks.txt
[ "$(tail -1 $OUT/checks.txt | sed -n 's/.*failures \([0-9]*\).*/\1/p')" = 0 ]
