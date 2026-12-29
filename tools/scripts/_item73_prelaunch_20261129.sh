#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 73 (design fixed 2026-11-29 01:52 JST, before any number; approved that day): the
# CPU work before any GPU row. In order:
#   1. swap values and the lattice gate (analysis/item73_flash_stats.py measure -> /home/koyama/data/item73/stats.json);
#   2. PandarGT's intensity table for row 8 (O^i's training block against the nuScenes histogram stored in
#      nuscenes2waymo_rings.npz), and the check that all four intensity tables share one nuScenes side;
#   3. the row configs from stats.json (item73_flash_stats.py configs);
#   4. the checks: item73_checks.py (rows 1-7) and item72_intensity_checks.py --target pandagt (row 8).
# Output /home/koyama/data/item73/prelaunch.txt. Run as a Slurm CPU job from ST3D/tools, on the host (it calls
# singularity). Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
OUT=/home/koyama/data/item73
mkdir -p $OUT
# The repo is bound at /root/ST3D too: PandaSet's infos name their files under /root/ST3D/data.
run() { singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }
T=/storage/intensity_tables
F=0
# Not `{ ...; } | tee`: a pipeline runs the group in a subshell, and the failure count F would be lost.
exec > >(tee $OUT/prelaunch.txt) 2>&1
echo "=== item73 stats ($(date '+%F %T')) ==="
run python3 analysis/item73_flash_stats.py measure --workers 8 || F=$((F+1))
echo "=== item73 PandarGT intensity table ($(date '+%F %T')) ==="
if [ -e /home/koyama/data/intensity_tables/nuscenes2pandagt_rings.npz ]; then
  echo "nuscenes2pandagt_rings.npz exists: not rebuilt"
else
  run python3 analysis/intensity_testtime_tables.py --source_hist_from $T/nuscenes2waymo_rings.npz \
    --target_cfg cfgs/da-ieee-access/centerpoint-pandaset-flash2flash-xyzi.yaml --target_block DATA_CONFIG \
    --out_prefix $T/nuscenes2pandagt --frames 300 || F=$((F+1))
fi
run python3 analysis/item72_intensity_checks.py --same_nuscenes_side $T/nuscenes2kitti_rings.npz \
  $T/nuscenes2waymo_rings.npz $T/nuscenes2pandaspin_rings.npz $T/nuscenes2pandagt_rings.npz || F=$((F+1))
echo "=== item73 configs ($(date '+%F %T')) ==="
run python3 analysis/item73_flash_stats.py configs || F=$((F+1))
echo "=== item73 checks rows 1-7 ($(date '+%F %T')) ==="
run python3 analysis/item73_checks.py --frames 40 || F=$((F+1))
echo "=== item73 checks row 8 ($(date '+%F %T')) ==="
run python3 analysis/item72_intensity_checks.py --target pandagt --frames 40 || F=$((F+1))
echo "=== item73 prelaunch done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
