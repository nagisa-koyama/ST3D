#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 75b (design fixed 2026-11-29 before any number; user 「1, 2実施」): item 75 on the
# pre-declared second pair, nuScenes -> Waymo. Analysis (Waymo val labels score only). One 1-GPU allocation on a6000_ada /
# a6000 (item 74a's GPU generation), from ST3D/tools, on the host:
#   (a) analysis/item75_empty_share.py shares on centerpoint-sourceonly-nuscenes2waymo.yaml (nuScenes train augmented /
#       eval view, Waymo train and val, 1,000 strided frames each), 41a's seed-666 checkpoint;
#   (b) per seed 666-668 on 41a's BN checkpoints: share-mixed AdaBN at the own share (= plain AdaBN; identity against item
#       74a's 43.9216 / 39.2409 / 42.5475) and at src_aug's share, then Waymo val (every 5th frame, KITTI metric);
#   then item 50's Waymo rings for those rows and the Waymo oracle's two rows (O_s666: 26398 scored by 27179; O_s667:
#   31624, which is in fact seed 666 at 2 x 3: the label is a row name), and analysis/item75_read.py --pair n2w.
# Output /home/koyama/data/item75b/. Do not edit while a job runs it.
#   bash scripts/_item75b_n2w_20261129.sh
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item75b
mkdir -p $OUT
CFG=cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml
W=/home/koyama/data/wandb
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
declare -A BN=([666]=$W/run-20261109_001646-vviqjz00/files/ckpt/checkpoint_epoch_20.pth
               [667]=$W/run-20261109_005941-vexe5w06/files/ckpt/checkpoint_epoch_20.pth
               [668]=$W/run-20261109_073250-2j51u7pc/files/ckpt/checkpoint_epoch_20.pth)
run() { singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF "$@"; }
F=0
echo "=== (a) shares ($(date '+%F %T'))"
run python3 analysis/item75_empty_share.py shares --cfg_file $CFG --ckpt ${BN[666]} --out $OUT/shares.json \
  > $OUT/shares.stdout 2>&1 || { echo "shares failed" >&2; tail -20 $OUT/shares.stdout; exit 3; }
SPECS=("O_s666=logs/error_27179_evWa2Wa.txt" "O_s667=logs/error_31624_fn-o2.txt")
for s in 666 667 668; do
  for v in own share; do
    L=${v}_s$s
    echo "=== (b) $L ($(date '+%F %T'))"
    if [ $v = own ]; then A=(--share own); else A=(--share source --shares $OUT/shares.json); fi
    run python3 analysis/item75_empty_share.py adabn --cfg_file $CFG --ckpt ${BN[$s]} "${A[@]}" \
      --extra_tag i75b_$L --eval_tag i75b_$L --run_name i75b_$L > $OUT/$L.log 2>&1 || { echo "$L failed" >&2; F=$((F+1)); }
    SPECS+=("$L=$OUT/$L.log")
  done
done
echo "=== manifest and rings ($(date '+%F %T'))"
run python3 analysis/item75_read.py manifest $OUT/manifest.json "${SPECS[@]}" || F=$((F+1))
run python3 analysis/item75_waymo_rings.py ap $OUT/manifest.json $OUT/ap.json --cfg $CFG --real-kernel --workers 4 \
  > $OUT/ap.stdout 2>&1 || F=$((F+1))
echo "=== readings ($(date '+%F %T'))"
run python3 analysis/item75_read.py read $OUT/shares.json $OUT/ap.json $OUT/item75b_readings.json --pair n2w \
  > $OUT/item75b_read.txt
R=$?
cat $OUT/item75b_read.txt
echo "=== item75b done: step failures $F, readings exit $R ($(date '+%F %T'))"
[ $F -eq 0 ] && [ $R -eq 0 ]
