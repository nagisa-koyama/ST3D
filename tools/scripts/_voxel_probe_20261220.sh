#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 138 (g): the GPU-memory and step-time probe behind a voxel cap that comes from the
# compute resources (user 2026-12-20: 「本来、上限は計算資源からくるべき」; probe approved 「どうぞ」). One 48 GB card,
# 3 samples per step (the per-GPU layout of the 2 GPU x 3 accumulation rows), the voxel cap lifted, real accumulated source
# clouds at the depths the parity rule needs (nuScenes Boston 60 toward KITTI, 45 toward Waymo; Singapore 19 / 30; Pandar64
# 14), the trained depths as checks against W&B's recorded peaks (29354 7.6 GB; 29327 9.5 GB), and Boston 100 as a stress
# point. One process per depth (profile_throughput.py's lesson); a failed depth does not stop the rest. ANALYSIS, source
# labels only. Do not edit while a job runs it.
# PandaSet's infos bake in absolute /root/ST3D/... paths, so the checkout is also bound there (as run_sourceonly_2gpu.sh and
# eval_checkpoint.sh do); 41340 lacked the bind and its three PandaSet depths failed (PermissionError). ONLY="<names>" runs
# a subset.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
OUT=/home/koyama/data/voxel_probe
mkdir -p $OUT
NUSC=cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2waymo.yaml
PANDA=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep.yaml
echo "=== voxel probe, code at $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), node $(hostname), $(date '+%F %T') ==="
F=0
probe() {  # name cfg block depth
  if [ -n "${ONLY:-}" ] && ! [[ " $ONLY " == *" $1 "* ]]; then return; fi
  echo "=== $1: $3 at N = $4 ($(date '+%F %T')) ==="
  singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF \
    python analysis/voxel_memory_probe.py --cfg_file "$2" --block "$3" --max_sweeps "$4" \
      --batch_size 3 --workers 4 --warmup 3 --measure 20 --out $OUT/$1.json 2>&1 | /usr/bin/grep -v "alloc_conf"
  local s=${PIPESTATUS[0]}; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
probe n008_22 $NUSC NUSCENES_N008 22
probe n015_17 $NUSC NUSCENES_N015 17
probe n008_45 $NUSC NUSCENES_N008 45
probe n008_60 $NUSC NUSCENES_N008 60
probe n015_19 $NUSC NUSCENES_N015 19
probe n015_30 $NUSC NUSCENES_N015 30
probe p64_4 $PANDA DATA_CONFIG 4
probe p64_8 $PANDA DATA_CONFIG 8
probe p64_14 $PANDA DATA_CONFIG 14
probe n008_100 $NUSC NUSCENES_N008 100
echo "=== voxel probe done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
