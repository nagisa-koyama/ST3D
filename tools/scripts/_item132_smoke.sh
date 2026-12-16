#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 132: the 1-GPU smokes before any long job (this session's user approved stages A and
# B, 「AB」, on 2026-12-16). ANALYSIS. Records in /home/koyama/data/item132/smoke/. Each stage samples GPU memory every
# 2 s; every training smoke runs 16 frames (--use_subset) at 8 per GPU and scores its last epoch on the full target val.
#   a1:           ST3D N->K from (O)'s real start (40173's best epoch), four epochs (passes at epochs 0 and 2); the pass-0
#                 pseudo-label classes listed.
#   dts_start:    the DTS start's one-class targets on 40 nuScenes frames (analysis/item132_targets_dump.py, with the
#                 RBRS up-sampling check), then the DTS start config for three epochs.
#   a2 <job>:     DTS N->K from <job>'s (dts_start's) epoch 3 as student and frozen teacher, three epochs (one pass, at 0).
#   w_start:      the Waymo start's one-class targets on 40 Waymo frames (length mask [1, 10] m checked), then the Waymo
#                 start config for three epochs, scored on nuScenes val.
#   b1 <job>:     ST3D W->N from <job>'s (w_start's) epoch 3, three epochs (one pass, at 0).
#   a2 O / b1 O:  the same from item 131 (O)'s trained start (40173's best epoch; the identical one-class model), so the
#                 pass-0 pseudo-labels hold boxes: a 3-epoch smoke start scores under the 0.2 threshold and labels
#                 nothing (smokes 40229 / 40230).
#   dts_w_start:  B2's DTS Waymo start (per-row beam drop, x y z intensity): target dump on 40 Waymo frames, then three epochs
#                 scored on nuScenes val.
#   b2 <job>:     DTS W->N (nuScenes up-sampled student view) from <job>'s (dts_w_start's) epoch 3, three epochs.
#   b2 O:         the same from (O)'s trained start with the input features set to x y z on both domains (--set; (O)'s
#                 start has three input channels), so pass 0 holds boxes and they cross the up-sampled split.
set -eu
STAGE=${1:?a1, dts_start, a2, w_start, b1, dts_w_start or b2}
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item132/smoke
D=cfgs/da-ieee-access/item132
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
mkdir -p $OUT
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 2 > $OUT/mem_$STAGE${2:-}.csv &
MON=$!
RC=0

ckpt_of() {    # a smoke job id -> its epoch-3 checkpoint; O -> item 131 (O)'s trained start (the same one-class model)
  if [ "$1" = O ]; then echo /home/koyama/data/item131/O/start/start_best.pth; else bash analysis/ckpt_of_job.sh "$1" 3; fi
}

ps_check() {   # $1 = epochs run, $2 = nonempty to require boxes; lists the pass-0 pseudo-label classes of this job's run
  local RUN PS
  RUN=$(bash analysis/ckpt_of_job.sh "$SLURM_JOB_ID" "$1" | sed "s#/ckpt/checkpoint_epoch_$1\.pth\$##") || return 1
  PS=$(ls "$RUN"/ps_label/ps_label_e0.pkl 2>/dev/null || true)
  echo "pass-0 pseudo-labels: ${PS:-none found}"
  [ -n "$PS" ] || return 1
  singularity exec --bind /home/koyama/data/:/storage $SIF python3 -c "
import pickle, numpy as np
d = pickle.load(open('$PS', 'rb'))
lab = np.concatenate([v['gt_boxes'][:, 7] for v in d.values()]) if d else np.zeros(0)
print('frames %d, boxes %d, labels %s' % (len(d), lab.size, dict(zip(*np.unique(lab, return_counts=True)))))
assert set(np.abs(lab).tolist()) <= {1.0}, 'a label other than Car / Car-ignore'
assert lab.size or '$2' != 'nonempty', 'pass 0 labelled nothing'
"
}

case $STAGE in
a1)
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-st3d-nuscenes2kitti.yaml \
    i132_smoke_a1 i132_smoke_a1 --pretrained_model /storage/item131/O/start/start_best.pth \
    --use_subset --epochs 4 --num_epochs_to_eval 1 || RC=1
  ps_check 4 || RC=1
  ;;
dts_start)
  singularity exec --nv --bind /home/koyama/data/:/storage $SIF \
    python3 analysis/item132_targets_dump.py $D/centerpoint-car-official-dts-start-nuscenes2kitti.yaml 40 0.80 0.95 \
    --upsample > $OUT/targets_dts_start.txt 2>&1 || RC=1
  tail -6 $OUT/targets_dts_start.txt
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-dts-start-nuscenes2kitti.yaml \
    i132_smoke_dts_start i132_smoke_dts_start --use_subset --epochs 3 --num_epochs_to_eval 1 || RC=1
  ;;
a2)
  PREV=${2:?dts_start smoke job id, or O}
  C=$(ckpt_of "$PREV")
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-dts-nuscenes2kitti.yaml \
    i132_smoke_a2 i132_smoke_a2 --pretrained_model "/storage/${C#/home/koyama/data/}" \
    --pretrained_model_teacher "/storage/${C#/home/koyama/data/}" \
    --use_subset --epochs 3 --num_epochs_to_eval 1 || RC=1
  ps_check 3 "$([ "$PREV" = O ] && echo nonempty)" || RC=1
  ;;
w_start)
  singularity exec --nv --bind /home/koyama/data/:/storage $SIF \
    python3 analysis/item132_targets_dump.py $D/centerpoint-car-official-start-waymo2nuscenes.yaml 40 0.93 1.07 \
    --length_range 1.0 10.0 > $OUT/targets_w_start.txt 2>&1 || RC=1
  tail -6 $OUT/targets_w_start.txt
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-start-waymo2nuscenes.yaml \
    i132_smoke_w_start i132_smoke_w_start --use_subset --epochs 3 --num_epochs_to_eval 1 || RC=1
  ;;
b1)
  PREV=${2:?w_start smoke job id, or O}
  C=$(ckpt_of "$PREV")
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-st3d-waymo2nuscenes.yaml \
    i132_smoke_b1 i132_smoke_b1 --pretrained_model "/storage/${C#/home/koyama/data/}" \
    --use_subset --epochs 3 --num_epochs_to_eval 1 || RC=1
  ps_check 3 "$([ "$PREV" = O ] && echo nonempty)" || RC=1
  ;;
dts_w_start)
  singularity exec --nv --bind /home/koyama/data/:/storage $SIF \
    python3 analysis/item132_targets_dump.py $D/centerpoint-car-official-dts-start-waymo2nuscenes.yaml 40 0.93 1.07 \
    --length_range 1.0 10.0 > $OUT/targets_dts_w_start.txt 2>&1 || RC=1
  tail -6 $OUT/targets_dts_w_start.txt
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-dts-start-waymo2nuscenes.yaml \
    i132_smoke_dts_w_start i132_smoke_dts_w_start --use_subset --epochs 3 --num_epochs_to_eval 1 || RC=1
  ;;
b2)
  PREV=${2:?dts_w_start smoke job id, or O}
  C=$(ckpt_of "$PREV")
  XYZ=()
  [ "$PREV" = O ] && XYZ=(--set DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list "['x','y','z']" \
                               DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list "['x','y','z']")
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-dts-waymo2nuscenes.yaml \
    i132_smoke_b2 i132_smoke_b2 --pretrained_model "/storage/${C#/home/koyama/data/}" \
    --pretrained_model_teacher "/storage/${C#/home/koyama/data/}" \
    --use_subset --epochs 3 --num_epochs_to_eval 1 ${XYZ[@]+"${XYZ[@]}"} || RC=1
  ps_check 3 "$([ "$PREV" = O ] && echo nonempty)" || RC=1
  ;;
*) echo "unknown stage $STAGE" >&2; RC=2 ;;
esac
kill $MON || true
echo "peak GPU memory (MiB used, total): $(sort -t, -k1 -n $OUT/mem_$STAGE${2:-}.csv | tail -1)"
exit $RC
