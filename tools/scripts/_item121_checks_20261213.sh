#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 121: the CPU checks before the Lyft-64 lattice rows P_L64 / L_L64 (the GPU rows are
# chained `afterok` on this job, so on a failed check no row starts). Output /home/koyama/data/item121/. CPU only, no W&B.
#   1. analysis/item121_p_check.py on 48 strided frames of P's training set: the key's identity (P's loader = the oracle's raw
#      cloud masked by the cache's RING_PATTERN at the same random state, shifted; labels equal), the pattern, the targets;
#   2. analysis/arm_point_count_bins.py measure on P and on L (300 frames each, L with its calibration installed as train.py
#      installs it), then report: MATCHED is required (item 28's rule: points per frame 0-70 m within [0.9, 1.1], every bin
#      holding >= 1 % of the target's points within [0.8, 1.25]).
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item121
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
D=cfgs/da-ieee-access-analysis/factorswap-lyft64
P=$D/centerpoint-factorswap-lyft64-p-ringpattern.yaml
L=$D/centerpoint-factorswap-lyft64-l-latcount.yaml
O=$D/centerpoint-factorswap-lyft64-oracle.yaml
mkdir -p $OUT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== item121 checks on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD) ($(date '+%F %T'))"
F=0
$RUN python3 analysis/item121_p_check.py $P $O $OUT/p_check.json --frames 48 > $OUT/p_check.log 2>&1 || F=$((F+1))
tail -2 $OUT/p_check.log | cut -c1-2000
echo "=== counts ($(date '+%F %T'))"
$RUN python3 analysis/arm_point_count_bins.py measure $P 300 $OUT/counts_p.json > $OUT/counts_p.log 2>&1 || F=$((F+1))
$RUN python3 analysis/arm_point_count_bins.py measure $L 300 $OUT/counts_l.json > $OUT/counts_l.log 2>&1 || F=$((F+1))
$RUN python3 analysis/arm_point_count_bins.py report $OUT/counts_p.json $OUT/counts_l.json "Lyft-64 P vs L" > $OUT/counts_report.txt 2>&1 || F=$((F+1))
cat $OUT/counts_report.txt
/usr/bin/grep -E '^points: ' $OUT/counts_report.txt | /usr/bin/grep -q -- '-> MATCHED$' || { echo "count gate (points in the grid): not MATCHED"; F=$((F+1)); }
echo "=== item121 checks done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
