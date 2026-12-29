#!/usr/bin/env bash
# Item 168 (experiments_md 20261003_05 §5): the 1-GPU smoke before the long jobs. Not results. Records in /home/koyama/data/item168/smoke/.
#   start: row 2's one-class targets on 40 Waymo frames through the scan pattern (item132_targets_dump.py), then its config for three
#          epochs on 16 frames at 8 per GPU, last epoch scored on nuScenes val;
#   cuts:  _item168_cuts.sh end to end on 40601 epoch 30 (DTS's start: the same one-class x y z intensity network, trained), tag smoke;
#   pl:    row 3 from 40601 epoch 30 with the config the cuts stage wrote, three epochs on 16 frames; its pass-0 classes listed.
# Usage: bash scripts/_item168_smoke.sh [start] [cuts] [pl].  Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item168/smoke; mkdir -p $OUT
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
START=cfgs/da-ieee-access/item168/centerpoint-car-dtsrecipe-ringpattern-start-waymo2nuscenes.yaml
K=wandb/run-20261218_083941-zr1wq6vh/files/ckpt/checkpoint_epoch_30.pth
CUT=/home/koyama/data/item168/cuts_smoke
RC=0
[ $# -gt 0 ] || set -- start cuts pl
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 2 > $OUT/mem_${SLURM_JOB_ID:-0}.csv &
MON=$!
for STAGE in "$@"; do
  echo "=== stage $STAGE $(date '+%H:%M:%S') ==="; r=0
  case $STAGE in
    start)
      singularity exec --nv --bind /home/koyama/data/:/storage $SIF python3 analysis/item132_targets_dump.py $START 40 0.93 1.07 \
        --length_range 1.0 10.0 > $OUT/targets_start.txt 2>&1 || r=1
      tail -8 $OUT/targets_start.txt
      BATCH=8 bash scripts/run_sourceonly_2gpu.sh $START i168_smoke_start i168_smoke_start --use_subset --epochs 3 --num_epochs_to_eval 1 || r=1 ;;
    cuts) bash scripts/_item168_cuts.sh /home/koyama/data/$K smoke || r=1 ;;
    pl)
      MARK=$(mktemp -p $OUT mark.XXXX)
      BATCH=8 bash scripts/run_sourceonly_2gpu.sh $CUT/pl.yaml i168_smoke_pl i168_smoke_pl --pretrained_model /storage/$K \
        --pretrained_model_teacher /storage/$K --use_subset --epochs 3 --num_epochs_to_eval 1 || r=1
      PS=""
      for d in $(ls -dt /home/koyama/data/wandb/run-*/files/ps_label 2>/dev/null | head -12); do
        [ "$d/ps_label_e0.pkl" -nt "$MARK" ] && /usr/bin/grep -aq i168_smoke_pl "$(dirname "$d")/config.yaml" 2>/dev/null && { PS=$d/ps_label_e0.pkl; break; }
      done
      rm -f "$MARK"
      echo "pass-0 pseudo-labels: ${PS:-none found}"
      if [ -n "$PS" ]; then
        singularity exec --bind /home/koyama/data/:/storage $SIF python3 -c "
import pickle, numpy as np
d = pickle.load(open('$PS', 'rb'))
b = np.concatenate([v['gt_boxes'] for v in d.values()])
print('frames %d, boxes %d, labels %s, lowest score %.3f' % (len(d), len(b), dict(zip(*np.unique(b[:, 7], return_counts=True))), b[:, 8].min()))
assert set(np.abs(b[:, 7]).tolist()) <= {1.0} and (b[:, 7] == 1).any(), 'labels'
" || r=1
      else r=1; fi ;;
    *) echo "unknown stage $STAGE"; r=2 ;;
  esac
  echo "=== stage $STAGE exit $r ==="; [ $r -eq 0 ] || RC=1
done
kill $MON 2>/dev/null || true
echo "peak GPU memory (MiB used, total): $(sort -t, -k1 -n $OUT/mem_${SLURM_JOB_ID:-0}.csv | tail -1)"
exit $RC
