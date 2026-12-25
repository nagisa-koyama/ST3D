#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 159: smokes before the long jobs, 1 GPU, 16 frames (--use_subset) at batch 3, last epoch scored
# on nuScenes val. Not results. Stages, all run by default:
#   gates: item 132 B2's real-frame gates on OUR configs (Waymo beam drop, nuScenes up-sampled student view), 40 frames each
#   d0:    DTS's Waymo start config, three epochs
#   s:     ST3D++ from 31624 with its real cuts, three epochs (passes at epochs 0 and 2)
#   d:     DTS from 31624 (the smoke config: 31624's cuts), three epochs (one pass, at 0)
#   dreal: DTS from its own start D0_W (43282) with its real cuts, three epochs; not run by default
# Usage: bash scripts/_item159_smoke.sh [stage ...].  Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
I=cfgs/da-ieee-access/item159
K=/storage/wandb/run-20261104_145730-026efrl5/files/ckpt/checkpoint_epoch_7.pth
RC=0
[ $# -gt 0 ] || set -- gates d0 s d

ps_check() {   # $1 = run name: the pass-0 pseudo-label classes of the newest run under it; requires Car boxes and only known labels
  local PS
  PS=$(ls -t /home/koyama/data/wandb/run-*/files/ps_label/ps_label_e0.pkl 2>/dev/null | head -1)
  echo "pass-0 pseudo-labels ($1): ${PS:-none found}"
  [ -n "$PS" ] && [ "$PS" -nt "$MARK" ] || { echo "no pass-0 file written by this stage"; return 1; }
  singularity exec --bind /home/koyama/data/:/storage $SIF python3 -c "
import pickle, numpy as np
d = pickle.load(open('$PS', 'rb'))
lab = np.concatenate([v['gt_boxes'][:, 7] for v in d.values()]) if d else np.zeros(0)
print('frames %d, boxes %d, labels %s' % (len(d), lab.size, dict(zip(*np.unique(lab, return_counts=True)))))
assert set(np.abs(lab).tolist()) <= {1.0, 2.0, 3.0} and (lab == 1).any(), 'labels'
"
}

for STAGE in "$@"; do
  echo "=== stage $STAGE $(date '+%H:%M:%S') ==="
  MARK=$(mktemp -p /home/koyama/data/item159 mark.XXXX)   # on NFS, so its time compares with the run files
  case $STAGE in
    gates) singularity exec --bind /home/koyama/data/:/storage $SIF python3 analysis/item132_b2_gates.py \
             $I/centerpoint-dts-d0-sourceonly-waymo.yaml $I/centerpoint-dts-waymo2nuscenes.yaml 40; r=$? ;;
    d0)    BATCH=3 bash scripts/run_sourceonly_2gpu.sh $I/centerpoint-dts-d0-sourceonly-waymo.yaml i159_smoke_d0 i159_smoke_d0 \
             --use_subset --epochs 3 --num_epochs_to_eval 1; r=$? ;;
    s)     BATCH=3 bash scripts/run_sourceonly_2gpu.sh $I/centerpoint-st3dpp-waymo2nuscenes.yaml i159_smoke_s i159_smoke_s \
             --pretrained_model $K --use_subset --epochs 3 --num_epochs_to_eval 1; r=$?; ps_check s || r=1 ;;
    d)     BATCH=3 bash scripts/run_sourceonly_2gpu.sh $I/centerpoint-dts-waymo2nuscenes-smoke.yaml i159_smoke_d i159_smoke_d \
             --pretrained_model $K --pretrained_model_teacher $K --use_subset --epochs 3 --num_epochs_to_eval 1; r=$?; ps_check d || r=1 ;;
    dreal) D0=$(bash analysis/ckpt_of_job.sh 43282 7) && D0=${D0/#\/home\/koyama\/data\//\/storage\/} \
             && BATCH=3 bash scripts/run_sourceonly_2gpu.sh $I/centerpoint-dts-waymo2nuscenes.yaml i159_smoke_dreal i159_smoke_dreal \
             --pretrained_model $D0 --pretrained_model_teacher $D0 --use_subset --epochs 3 --num_epochs_to_eval 1; r=$?; ps_check dreal || r=1 ;;
    *) echo "unknown stage $STAGE"; r=2 ;;
  esac
  echo "=== stage $STAGE exit $r ==="; [ $r -eq 0 ] || RC=1
done
rm -f /home/koyama/data/item159/mark.*
exit $RC
