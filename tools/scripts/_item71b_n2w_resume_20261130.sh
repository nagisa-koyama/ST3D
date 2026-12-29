#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 71b, resume of job 37730 (scripts/_item71b_n2w_20261130.sh): that job's 10 h limit
# ends before its 12 evaluations do (about 45 min each on node01), so this successor (afterany:37730) runs, in the same
# order, every step whose line in the summary is missing, unscored or non-zero, then the readings. Nothing in the design
# changes: same steps, configs, checkpoints, scale and reader; the summary keeps 37730's lines and the reader takes a
# label's LAST line. A step 37730 left half-done (killed mid-row) has no line and runs again from the start.
#   bash scripts/_item71b_n2w_resume_20261130.sh          (DRY=1: print the steps it would run, run nothing)
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item71/n2w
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
H="Item 71b (T05 §5 item 71b, design fixed 2026-11-30): item 71's st rows on the second pair nuScenes->Waymo (resume of 37730)"
run() { singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" "$@" < /dev/null; }
[ -f "$SUM" ] || { echo "no summary at $SUM: run scripts/_item71b_n2w_20261130.sh instead" >&2; exit 2; }

# done <label>: the summary's last line for the label has a BEV and exit 0
done_() { awk -v L="$1" '$1 == L { b = $2; r = $4 } END { exit !(b != "" && b != "NA" && r == "0") }' "$SUM"; }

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
step() {   # step <label> <command...>: run it unless the summary already has it scored
  local L=$1; shift
  if done_ $L; then echo "=== $L: scored in the summary, skipped"; return 0; fi
  if [ "${DRY:-0}" = 1 ]; then echo "would run: $L"; return 0; fi
  "$@"
}

echo "# item 71b resume, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" | \
  { [ "${DRY:-0}" = 1 ] && cat || tee -a $SUM; }
step smoke_ada_s_s666 rsbn smoke_ada_s_s666 666 ada $S --smoke --stats_frames 40
done_ smoke_ada_s_s666 || [ "${DRY:-0}" = 1 ] || { echo "=== item71b resume: smoke failed, nothing else runs"; exit 1; }
step pc_ctrl25743 ev pc_ctrl25743 bash analysis/eval_checkpoint.sh $CTRL $PC i71b_pc_ctrl25743 $XT
step xc_st_testpy_s666 ev xc_st_testpy_s666 bash analysis/eval_checkpoint.sh $TWIN ${ST[666]} i71b_xc_st_s666 $XT
for s in 666 667 668; do
  step st_none_s$s rsbn st_none_s$s $s none 1.0
  step st_ada_s$s rsbn st_ada_s$s $s ada 1.0
  step st_none_s_s$s rsbn st_none_s_s$s $s none $S
  step st_ada_s_s$s rsbn st_ada_s_s$s $s ada $S
done
[ "${DRY:-0}" = 1 ] && exit 0
echo "=== readings ($(date '+%F %T'))"
run python3 analysis/item71b_n2w_read.py $SUM $OUT/item71b_readings.json | tee $OUT/item71b_read.txt
echo "=== item71b resume done ($(date '+%F %T'))"
