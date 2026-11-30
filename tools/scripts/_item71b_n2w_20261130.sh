#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 71b (design fixed 2026-11-30, before any number; user approved the second pair
# 2026-11-30 「2つ目のペアOK」): item 71's `st` rows (37482 / 37483 / 37484, epoch 20) on the pre-declared second pair
# nuScenes -> Waymo (Waymo val every 5th frame, KITTI metric, Car BEV / 3D AP_R40 IoU 0.7), four test-time rows each:
# none / ada (range lookup) and none_s / ada_s (knots at s * range, s = 0.239 from the published specs). Nothing trains.
#   0. smoke: ada_s on 16 Waymo val frames (40 statistics frames); if it fails, nothing else runs (exit 1);
#   1. procedure check: 25743 through the control config must reproduce 27178's 2.2001 within 0.05 (as item 74a);
#   2. cross-check: st 666 through test.py (eval_checkpoint.sh) must equal its `none` row within 0.05;
#   3. the 12 evaluations; then the readings (analysis/item71b_n2w_read.py).
# References: item 74a's 41a BN rows on the same config (job 37540), the Waymo oracle 27179. UDA-LEGAL in operation; Waymo
# val labels score only. One 1-GPU allocation on a6000_ada / a6000, from ST3D/tools, on the host. Do not edit while a job runs it.
#   bash scripts/_item71b_n2w_20261130.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item71/n2w
mkdir -p $OUT
SUM=$OUT/summary.txt
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
CTRL=cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml
TWIN=cfgs/da-ieee-access-analysis/item71/centerpoint-item71-nuscenes2waymo-st.yaml
W=/home/koyama/data/wandb
XT=20261130_item71b
S=0.239
declare -A ST=([666]=$W/run-20261128_213855-qiccw2i2/files/ckpt/checkpoint_epoch_20.pth
               [667]=$W/run-20261128_213854-gubujoaq/files/ckpt/checkpoint_epoch_20.pth
               [668]=$W/run-20261128_213854-uf7pce27/files/ckpt/checkpoint_epoch_20.pth)
PC=$W/run-20260922_155434-wfdcq75s/files/ckpt/checkpoint_epoch_20.pth
H="Item 71b (T05 §5 item 71b, design fixed 2026-11-30): item 71's st rows on the second pair nuScenes->Waymo"
run() { singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }

# ev <label> <command...>: one evaluation into $OUT/<label>.log, then "label bev 3d exit wandb rangebn" (Car AP_R40 IoU 0.7,
# the last block of the log) appended to the summary.
ev() {
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$?
  local T B Z R N
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:\([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:\([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*\[rsbn\] wandb run \([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  [ -n "$R" ] || R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  N=$(sed -n 's/.*\[rsbn\] \([0-9][0-9]*\) RangeBN layers.*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA} ${N:-NA}" | tee -a $SUM
}
rsbn() {   # rsbn <label> <seed> <adapt> <scale> [extra args]
  local L=$1 SEED=$2 AD=$3 SC=$4; shift 4
  WANDB_NOTES="$H. Row st seed $SEED (epoch 20) on Waymo val, $L: adapt $AD, knots looked up at $SC x range ($([ "$AD" = none ] && echo 'the source per-knot statistics, no target data' || echo 're-estimated on strided Waymo train clouds, no labels')). Readings fixed in T05 item 71b." \
    ev $L run python3 analysis/item60_rsbn_eval.py --cfg_file $TWIN --ckpt ${ST[$SEED]} --adapt $AD --range_scale $SC \
      --out_dir $OUT/eval/$L --run_name i71b_$L "$@"
}

echo "# item 71b summary, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" > $SUM
rsbn smoke_ada_s_s666 666 ada $S --smoke --stats_frames 40
tail -1 $SUM | awk '$2 == "NA" || $4 != 0 { exit 1 }' || { echo "=== item71b: smoke failed, nothing else runs"; exit 1; }
ev pc_ctrl25743 bash analysis/eval_checkpoint.sh $CTRL $PC i71b_pc_ctrl25743 $XT
ev xc_st_testpy_s666 bash analysis/eval_checkpoint.sh $TWIN ${ST[666]} i71b_xc_st_s666 $XT
for s in 666 667 668; do
  rsbn st_none_s$s $s none 1.0
  rsbn st_ada_s$s $s ada 1.0
  rsbn st_none_s_s$s $s none $S
  rsbn st_ada_s_s$s $s ada $S
done
echo "=== readings ($(date '+%F %T'))"
run python3 analysis/item71b_n2w_read.py $SUM $OUT/item71b_readings.json | tee $OUT/item71b_read.txt
echo "=== item71b done ($(date '+%F %T'))"
