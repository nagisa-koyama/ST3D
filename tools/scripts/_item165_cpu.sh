#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 165: CPU checks of IA-SSD's single-sweep-density control (N->K) before a GPU row. No W&B.
#   bash scripts/_item165_cpu.sh <refcheck|identity|counts|padding> <NUSCENES_N008|NUSCENES_N015>   (Slurm CPU job, from ST3D/tools)
# refcheck: the count reference's platform block against A1's loader, 40 frames; identity / counts: analysis/item165_checks.py;
# padding: iassd_padding_check.py with the calibration installed (copies keep their labels and box targets).
# Outputs /home/koyama/data/item165/. Do not edit while a job runs it.
set -u
PART=${1:?part}; BLK=${2:?block}
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item165; mkdir -p $OUT
D=cfgs/da-ieee-access-analysis/item165/iassd-item165-
A1=cfgs/da-ieee-access-pointrcnn/iassd-sourceonly-recount-pb-nuscenes2kitti.yaml
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3"
echo "=== item165 $PART $BLK on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), job ${SLURM_JOB_ID:-none} ($(date '+%F %T'))"
case $PART in
  refcheck) $RUN analysis/item143_eq_checks.py refcheck ${D}1sweep-reference.yaml $A1 $BLK 40 $OUT/refcheck_$BLK.json ;;
  identity|counts) $RUN analysis/item165_checks.py $PART $BLK --out $OUT/${PART}_$BLK.json ;;
  padding) $RUN analysis/iassd_padding_check.py --cfg_file ${D}eq-nuscenes2kitti.yaml --block $BLK --frames 100 --fps_frames 3 --no_eval_block --calib_frames 300 ;;
  *) echo "unknown part $PART" >&2; exit 2 ;;
esac 2>&1 | /usr/bin/grep -v 'is loaded'
rc=${PIPESTATUS[0]}
echo "=== item165 $PART $BLK exit $rc ($(date '+%F %T'))"
exit $rc
