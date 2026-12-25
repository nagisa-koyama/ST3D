#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 164: CPU checks of IA-SSD's Lyft-64 P / L configs before any launch. CPU only, no W&B.
#   census : rule PB's census of both training blocks (1,000 strided TRAIN frames, training mode; L's calibration installed as
#            train.py does). The ONE budget of the pair = the larger rule-PB value; it is then written into both configs.
#   checks : after the budgets are in: target dumps, padding checks, and analysis/item164_counts.py
#            (P's and L's per-bin counts, 0.8-1.25 in every bin; L's calibration against CenterPoint's L).
#   bash scripts/_item164_cpu.sh <census|checks>      (inside a Slurm CPU job, from ST3D/tools)
# Outputs /home/koyama/data/item164/. Do not edit while a job runs it.
set -u
STAGE=${1:?census or checks}
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item164; mkdir -p $OUT
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
D=cfgs/da-ieee-access-analysis/item164
P=$D/iassd-x4-ringpattern-pb-lyft64.yaml
L=$D/iassd-x4-latcount-pb-lyft64.yaml
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
F=0
echo "=== item164 $STAGE on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), job ${SLURM_JOB_ID:-none} ($(date '+%F %T'))"
go() { local n=$1; shift; echo "### $n ($(date '+%T'))"; $RUN python3 "$@" > $OUT/$n.log 2>&1; local rc=$?; echo "### $n exit $rc"; [ $rc -eq 0 ] || F=$((F+1)); }
case $STAGE in
  census)
    go census_p analysis/iassd_pb_budget_census.py --cfg_file $P --block DATA_CONFIG --split train --frames 1000 --workers 8 --out $OUT/census_p.json
    go census_l analysis/iassd_pb_budget_census.py --cfg_file $L --block DATA_CONFIG --split train --frames 1000 --workers 8 --out $OUT/census_l.json
    tail -n 25 $OUT/census_p.log $OUT/census_l.log ;;
  checks)
    rm -f $OUT/checks.ok
    /usr/bin/grep -q 'BUDGET PENDING' $P $L && { echo "budget not set" >&2; exit 1; }
    go dump_p analysis/iassd_target_dump.py --cfg_file $P --frames 0 500
    go dump_l analysis/iassd_target_dump.py --cfg_file $L --frames 0 500 --calib_frames 1000
    go dump_p_noaug analysis/iassd_target_dump.py --cfg_file $P --frames 0 500 --no_aug
    go padding_p analysis/iassd_padding_check.py --cfg_file $P --frames 100 --fps_frames 3 --no_eval_block
    go padding_l analysis/iassd_padding_check.py --cfg_file $L --frames 100 --fps_frames 3 --no_eval_block --calib_frames 1000
    go counts analysis/item164_counts.py --frames 300 --out $OUT/counts.json
    tail -n 26 $OUT/counts.log ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
[ $STAGE = checks ] && [ $F -eq 0 ] && echo "job ${SLURM_JOB_ID:-none} $(date '+%F %T')" > $OUT/checks.ok   # the launcher asks for it
echo "=== item164 $STAGE done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
