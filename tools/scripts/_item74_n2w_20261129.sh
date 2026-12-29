#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 74a (design fixed 2026-11-29 10:31 JST, before any number): item 68's LN / GN epoch-20
# checkpoints on nuScenes -> Waymo (Waymo val every 5th frame, KITTI metric), against item 41a's BN checkpoints without
# and with full AdaBN. centerpoint-sourceonly-nuscenes2waymo.yaml is byte-identical to the nuScenes source config except
# DATA_CONFIG_TAR, so nothing trains. First a procedure check (25743's checkpoint must reproduce 27178's 2.2001 Car BEV
# within 0.05), then 12 evaluations, then the readings (analysis/item74_read.py). UDA-LEGAL rows; Waymo val labels are
# used for scoring only. One 1-GPU allocation on a6000_ada / a6000 (27178's GPU generation), from ST3D/tools, on the host
# (the steps call singularity). Output /home/koyama/data/item74/n2w/. Do not edit while a job runs it.
#   bash scripts/_item74_n2w_20261129.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item74/n2w
mkdir -p $OUT
SUM=$OUT/summary.txt
CTRL=cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml
D=cfgs/da-ieee-access-analysis/item74
W=/home/koyama/data/wandb
XT=20261129_item74
SEEDS="666 667 668"
declare -A BN=([666]=$W/run-20261109_001646-vviqjz00/files/ckpt/checkpoint_epoch_20.pth
               [667]=$W/run-20261109_005941-vexe5w06/files/ckpt/checkpoint_epoch_20.pth
               [668]=$W/run-20261109_073250-2j51u7pc/files/ckpt/checkpoint_epoch_20.pth)
declare -A LN=([666]=$W/run-20261128_173215-l28ds861/files/ckpt/checkpoint_epoch_20.pth
               [667]=$W/run-20261128_173147-aphjccek/files/ckpt/checkpoint_epoch_20.pth
               [668]=$W/run-20261128_173146-gui8pvga/files/ckpt/checkpoint_epoch_20.pth)
declare -A GN=([666]=$W/run-20261128_172114-97jo0rc7/files/ckpt/checkpoint_epoch_20.pth
               [667]=$W/run-20261128_172114-p9m7bn19/files/ckpt/checkpoint_epoch_20.pth
               [668]=$W/run-20261128_172114-0oan49qn/files/ckpt/checkpoint_epoch_20.pth)
PC=$W/run-20260922_155434-wfdcq75s/files/ckpt/checkpoint_epoch_20.pth

# ev <label> <command...>: run one evaluation into $OUT/<label>.log, then append
# "label bev 3d exit wandb swapped" (Car AP_R40 IoU 0.7, the last block of the log) to the summary.
ev() {
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$?
  local T B Z R N
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:\([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:\([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(sed -n 's/.* \([0-9][0-9]*\) BatchNorm layers replaced.*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $SUM
}

echo "# item 74a summary, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" > $SUM
ev pc_ctrl25743 bash analysis/eval_checkpoint.sh $CTRL $PC i74_pc_ctrl25743 $XT
for s in $SEEDS; do
  ev LN_s$s bash analysis/eval_checkpoint.sh $D/centerpoint-item74-nuscenes2waymo-ln.yaml ${LN[$s]} i74_w_ln_s$s $XT
  ev GN_s$s bash analysis/eval_checkpoint.sh $D/centerpoint-item74-nuscenes2waymo-gn.yaml ${GN[$s]} i74_w_gn_s$s $XT
done
for s in $SEEDS; do
  ev BN_none_s$s bash analysis/eval_checkpoint.sh $CTRL ${BN[$s]} i74_w_bn_s$s $XT
done
for s in $SEEDS; do
  ev BN_ada_s$s bash analysis/adabn_eval.sh $CTRL ${BN[$s]} target 1.0 i74_w_adabn_s$s \
    --extra_tag i74_w_adabn_s$s --eval_tag i74_w_adabn_s$s
done
echo "=== readings ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif \
  python3 analysis/item74_read.py $SUM $OUT/item74_readings.json > $OUT/item74_read.txt
F=$?
cat $OUT/item74_read.txt
echo "=== item74a done: readings exit $F ($(date '+%F %T'))"
exit $F
