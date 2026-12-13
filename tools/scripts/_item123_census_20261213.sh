#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 123 (design fixed in T05 before this census): rule PB census of IA-SSD S2 A2 at Boston 22 /
# Singapore 17, the two source blocks of iassd-accum-procdepth-recount-nuscenes2kitti.yaml, 1,000 strided TRAIN frames each,
# training mode with augmentation (as A2's census, jobs 30383 / 30384). The KITTI target block is A2's and keeps A2's census.
# Then make_iassd_pb_configs.py prints rows A2pd / A2pd_crop (budgets and voxel cap) without writing them.
# CPU only. Output /home/koyama/data/item123/census. Do not edit while a job runs it.
#   bash scripts/_item123_census_20261213.sh [workers]
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
CFG=cfgs/da-ieee-access-pointrcnn/iassd-accum-procdepth-recount-nuscenes2kitti.yaml
D=/home/koyama/data/item123/census
W=${1:-8}
mkdir -p $D
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== $(date '+%Y-%m-%d %H:%M %Z') on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), census tool md5 $(md5sum analysis/iassd_pb_budget_census.py | cut -c1-12) ==="
F=0
for B in NUSCENES_N008 NUSCENES_N015; do
  echo "### $(date '+%H:%M:%S') $B"
  singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data \
    --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" \
    python3 analysis/iassd_pb_budget_census.py --cfg_file $CFG --block $B --split train --frames 1000 --workers "$W" \
    --out "$D/$(basename $CFG .yaml)__${B}__train.json" 2>&1 | /usr/bin/grep -v 'is loaded'
  [ -s "$D/$(basename $CFG .yaml)__${B}__train.json" ] || F=$((F+1))
done
echo "### $(date '+%H:%M:%S') rows A2pd / A2pd_crop (not written)"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data \
  --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" \
  python3 analysis/make_iassd_pb_configs.py --census $D --rows A2pd A2pd_crop 2>&1 | /usr/bin/grep -v 'is loaded' || F=$((F+1))
echo "=== item123 census done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
