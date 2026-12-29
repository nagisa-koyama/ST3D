#!/usr/bin/env bash
# Item 173 (experiments_md 20261003_05 §5): the 1-GPU smoke before the long jobs. Not results. Records in /home/koyama/data/item173/smoke/.
#   dts:   row 1a's one-class targets on 40 nuScenes frames with the up-sampling (item132_targets_dump.py), then its config for three epochs
#          on 16 frames at 8 per GPU, last epoch scored on KITTI val;
#   start: row 2's targets on 20 frames per platform (target_dump.py), then its config likewise;
#   cuts:  _item173_cuts.sh end to end on 40366 epoch 50 (DTS's released start, a one-class x y z intensity network), tag smoke;
#   pl:    row 3 from 40366 epoch 50 with the config the cuts stage wrote, three epochs on 16 frames; its pass-0 classes listed;
#   dtsst: row 1b from 40366 epoch 50, three epochs on 16 frames.
# Usage: bash scripts/_item173_smoke.sh [dts] [start] [cuts] [pl] [dtsst].  Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item173/smoke; mkdir -p $OUT
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
D=cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe
K=wandb/run-20261217_142048-36ijz19h/files/ckpt/checkpoint_epoch_50.pth
CUT=/home/koyama/data/item173/cuts_smoke
RC=0
[ $# -gt 0 ] || set -- dts start cuts pl dtsst
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 2 > $OUT/mem_${SLURM_JOB_ID:-0}.csv &
MON=$!
X="singularity exec --nv --bind /home/koyama/data/:/storage $SIF python3"
train() { local tag=$1 cfg=$2; shift 2; BATCH=8 bash scripts/run_sourceonly_2gpu.sh $cfg i173_smoke_$tag i173_smoke_$tag "$@" --use_subset --epochs 3 --num_epochs_to_eval 1; }
for STAGE in "$@"; do
  echo "=== stage $STAGE $(date '+%H:%M:%S') ==="; r=0
  case $STAGE in
    dts)
      $X analysis/item132_targets_dump.py $D-dts-start-int255-nuscenes2kitti.yaml 40 0.80 0.95 --upsample > $OUT/targets_dts.txt 2>&1 || r=1
      tail -8 $OUT/targets_dts.txt
      train dts $D-dts-start-int255-nuscenes2kitti.yaml || r=1 ;;
    start)
      for k in NUSCENES_N008 NUSCENES_N015; do
        $X analysis/target_dump.py $D-accum-start-nuscenes2kitti.yaml $k 20 > $OUT/targets_$k.txt 2>&1 || r=1
        tail -6 $OUT/targets_$k.txt
      done
      train start $D-accum-start-nuscenes2kitti.yaml || r=1 ;;
    cuts) bash scripts/_item173_cuts.sh /home/koyama/data/$K smoke || r=1 ;;
    dtsst) train dtsst $D-dts-int255-nuscenes2kitti.yaml --pretrained_model /storage/$K --pretrained_model_teacher /storage/$K || r=1 ;;
    pl)
      MARK=$(mktemp -p $OUT mark.XXXX)
      train pl $CUT/pl.yaml --pretrained_model /storage/$K --pretrained_model_teacher /storage/$K || r=1
      PS=""
      for d in $(ls -dt /home/koyama/data/wandb/run-*/files/ps_label 2>/dev/null | head -12); do
        [ "$d/ps_label_e0.pkl" -nt "$MARK" ] && /usr/bin/grep -aq i173_smoke_pl "$(dirname "$d")/config.yaml" 2>/dev/null && { PS=$d/ps_label_e0.pkl; break; }
      done
      rm -f "$MARK"
      echo "pass-0 pseudo-labels: ${PS:-none found}"
      if [ -n "$PS" ]; then
        $X -c "
import pickle, numpy as np
d = pickle.load(open('$PS', 'rb'))
b = np.concatenate([v['gt_boxes'] for v in d.values()])
print('frames %d, boxes %d, labels %s, lowest score %.3f' % (len(d), len(b), dict(zip(*np.unique(b[:, 7], return_counts=True))), b[:, 8].min()))
assert set(np.abs(b[:, 7]).tolist()) <= {1.0} and (b[:, 7] == 1).any(), 'labels'
" || r=1
        $X analysis/target_dump.py $CUT/pl.yaml TAR 16 $PS > $OUT/targets_pl.txt 2>&1 || r=1
        tail -6 $OUT/targets_pl.txt
      else r=1; fi ;;
    *) echo "unknown stage $STAGE"; r=2 ;;
  esac
  echo "=== stage $STAGE exit $r ==="; [ $r -eq 0 ] || RC=1
done
kill $MON 2>/dev/null || true
echo "peak GPU memory (MiB used, total): $(sort -t, -k1 -n $OUT/mem_${SLURM_JOB_ID:-0}.csv | tail -1)"
exit $RC
