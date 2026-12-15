#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 131 (O): the 1-GPU smoke before any long job (this session's user approved the
# (O) jobs on 2026-12-15). ANALYSIS. Records in /home/koyama/data/item131/O/smoke/.
#   start: the one-class targets on the source under the released augmentation (analysis/item131_O_targets_dump.py,
#          40 frames; in this GPU job because CenterHead builds on the GPU), then the start config through the launcher
#          at 8 per GPU on 16 frames (--use_subset), three epochs (one epoch is 2 steps, and OneCycle's warm-up phase would
#          be 0 steps: ZeroDivisionError, smoke 40168), scored on KITTI val; GPU memory sampled every 2 s.
#   st <start smoke job>: the ST3D++ config from that epoch-3 checkpoint at 8 source + 8 target per GPU on 16 frames,
#          four epochs (pseudo-label passes at epochs 0 and 2); GPU memory sampled; the pass-0 pseudo-label classes listed.
set -eu
STAGE=${1:?start or st}
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item131/O/smoke
D=cfgs/da-ieee-access/item131
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
mkdir -p $OUT
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 2 > $OUT/mem_$STAGE.csv &
MON=$!
RC=0
case $STAGE in
start)
  singularity exec --nv --bind /home/koyama/data/:/storage $SIF \
    python3 analysis/item131_O_targets_dump.py $D/centerpoint-car-official-start-nuscenes2kitti.yaml 40 \
    > $OUT/targets_start.txt 2>&1 || RC=1
  tail -5 $OUT/targets_start.txt
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-start-nuscenes2kitti.yaml \
    i131O_smoke_start i131O_smoke_start --use_subset --epochs 3 --num_epochs_to_eval 1 || RC=1
  ;;
st)
  PREV=${2:?start smoke job id}
  C=$(bash analysis/ckpt_of_job.sh "$PREV" 3)
  BATCH=8 bash scripts/run_sourceonly_2gpu.sh $D/centerpoint-car-official-st3dpp-nuscenes2kitti.yaml \
    i131O_smoke_st i131O_smoke_st --pretrained_model "/storage/${C#/home/koyama/data/}" \
    --use_subset --epochs 4 --num_epochs_to_eval 1 || RC=1
  # the run's output dir is its W&B files dir (train.py:156-159): ckpt/ and ps_label/ side by side
  RUN=$(bash analysis/ckpt_of_job.sh "$SLURM_JOB_ID" 4 | sed 's#/ckpt/checkpoint_epoch_4\.pth$##') || RC=1
  PS=$(ls "$RUN"/ps_label/ps_label_e0.pkl 2>/dev/null || true)
  echo "pass-0 pseudo-labels: ${PS:-none found}"
  [ -n "$PS" ] && singularity exec --bind /home/koyama/data/:/storage $SIF python3 -c "
import pickle, numpy as np
d = pickle.load(open('$PS', 'rb'))
lab = np.concatenate([v['gt_boxes'][:, 7] for v in d.values()]) if d else np.zeros(0)
print('frames %d, boxes %d, labels %s' % (len(d), lab.size, dict(zip(*np.unique(lab, return_counts=True)))))
assert set(np.abs(lab).tolist()) <= {1.0}, 'a label other than Car / Car-ignore'
" || RC=1
  ;;
esac
kill $MON || true
echo "peak GPU memory (MiB used, total): $(sort -t, -k1 -n $OUT/mem_$STAGE.csv | tail -1)"
exit $RC
