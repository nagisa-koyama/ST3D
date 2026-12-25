#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 162: smoke of W->L_40 pseudo-labelling before the long jobs, 1 GPU, 16 frames (--use_subset) at
# batch 3, three epochs from the teacher 41865 epoch 7 with the committed cuts, last epoch scored. Not a result. It must
# train on Lyft-40 pseudo-labels end to end: teacher pass, both loaders, both losses, checkpoint, evaluation. Then the pass-0
# file of THIS run is read: only labels +-1..3, Car boxes present, and only Lyft-40 frames.
#   bash scripts/_item162_smoke.sh      (inside a 1-GPU allocation, from ST3D/tools).  Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
CFG=cfgs/da-ieee-access/item162/centerpoint-ringpattern-st3d-waymo2lyft40.yaml
K=/storage/wandb/run-20261222_141626-igu6sluc/files/ckpt/checkpoint_epoch_7.pth
BATCH=3 bash scripts/run_sourceonly_2gpu.sh $CFG i162_smoke i162_smoke \
  --pretrained_model $K --pretrained_model_teacher $K --use_subset --epochs 3 --num_epochs_to_eval 1 || { echo "smoke run failed"; exit 1; }
C=$(bash analysis/ckpt_of_job.sh "$SLURM_JOB_ID" 3) || { echo "no epoch-3 checkpoint"; exit 1; }
PS=$(dirname "$(dirname "$C")")/ps_label/ps_label_e0.pkl
echo "pass-0 pseudo-labels: $PS"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data $SIF python3 -c "
import pickle, numpy as np
d = pickle.load(open('$PS', 'rb'))
lab = np.concatenate([v['gt_boxes'][:, 7] for v in d.values()])
print('frames %d, boxes %d, labels %s' % (len(d), lab.size, dict(zip(*np.unique(lab, return_counts=True)))))
assert set(np.abs(lab).tolist()) <= {1.0, 2.0, 3.0} and (lab == 1).any() and (lab < 0).any(), 'labels'
assert all(f.split('_')[0] not in ('host-a101', 'host-a102') for f in d), 'a 64-beam frame'
print('SMOKE LABELS OK')
"
