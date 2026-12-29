#!/bin/bash
# Item 103 pre-launch checks (experiments_md 20261003_05 §5 item 103). CPU job; outputs in /home/koyama/data/item103/.
set -u
cd /home/koyama/code/ST3D/tools
O=/home/koyama/data/item103
PY="singularity exec --bind /home/koyama/data/:/storage /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3"
A=analysis/item103_ld16_data_check.py
LD32=cfgs/da-ieee-access/centerpoint-ldbeam-toponly-recount-waymo2nuscenes.yaml
S1=cfgs/da-ieee-access/centerpoint-distill-waymo2nuscenes.yaml
LAT=cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml
rc=0
# HEAD against the commits the comparators trained at: 27937 (a66b846), 27811 and 27807 (b3c3eec).
for spec in "a66b846 $LD32 ld32" "b3c3eec $S1 stage1" "b3c3eec $LAT lattice"; do
  set -- $spec
  $PY $A dump $O/code_$1 $2 40 $O/dump_$3_$1.npz || rc=1
  $PY $A dump HEAD $2 40 $O/dump_$3_HEAD.npz || rc=1
  $PY $A compare $O/dump_$3_$1.npz $O/dump_$3_HEAD.npz; echo "COMPARE_$3_RC=$?"
done
$PY $A check 120 40; echo "CHECK_RC=$?"
$PY analysis/target_dump.py cfgs/da-ieee-access/centerpoint-ldbeam16star-toponly-recount-waymo2nuscenes.yaml DATA_CONFIG 12; echo "DUMP_RC=$?"
echo "DUMPS_RC=$rc"
