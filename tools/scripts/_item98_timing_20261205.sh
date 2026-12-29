#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 98, phase 1 (a): the timing smoke of the grid's x4 network. On ONE GPU in ONE allocation,
# on rule PB's captured frames (logs/iassd_pb_20261024/capture, job 30386; PandaSet: logs/iassd_pb_20261024/pandaset/capture,
# job 30421), each block's PB chain (its PB config, as model and as arm) is timed with the x1 network and with the x4 network
# (analysis/iassd_pb_timing.py --npoint_list, NPOINT_LIST only): 5 warm-up + 50 timed training steps (at most 90 s) at the
# per-GPU batch of the 2 x 3 layout (3); Waymo O also at 6 (the x1 value reproduces 30399's); inference on the nuScenes and
# KITTI-crop eval blocks at 6. Output feeds item 98's cost table; no AP.
# Usage, from ST3D/tools, inside a 1-GPU allocation:  bash scripts/_item98_timing_20261205.sh
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
C=cfgs/da-ieee-access-pointrcnn
D=logs/iassd_pb_20261024/capture
DP=logs/iassd_pb_20261024/pandaset/capture
X4='[[16384],[4096],[2048],[1024],[-1],[1024]]'
echo "=== item98 timing $(date '+%Y-%m-%d %H:%M %Z') on $(hostname), GPUs ${CUDA_VISIBLE_DEVICES:-unset}, ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), timing tool md5 $(md5sum analysis/iassd_pb_timing.py | cut -c1-12) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
t() {  # capture_pkl pb_cfg[:block] batch [--eval]
  for net in x1 x4; do
    echo "### $(date '+%H:%M:%S') $(basename $1 .pkl) network $net batch $3${4:+ $4}"
    if [ $net = x4 ]; then o=(--npoint_list "$X4"); else o=(); fi
    timeout --signal=KILL 400 singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" \
      python3 analysis/iassd_pb_timing.py time --capture $1 --model_cfg "${2%%:*}" --arm "$2" "${o[@]}" \
      --batch_size "$3" --warmup 5 --iters 50 --max_seconds 90 ${4:-} 2>&1 | /usr/bin/grep -E '^(===|RESULT)|stopped after|Error|error|Traceback|out of memory|Killed' | /usr/bin/grep -v 'is loaded'
  done
}
t $D/w2n_control.pkl $C/iassd-sourceonly-pb-waymo2nuscenes.yaml 3                       # Waymo O, 180,224
t $D/w2n_c1.pkl $C/iassd-global-toponly-recount-pb-waymo2nuscenes.yaml 3               # Waymo C1, 57,344
t $D/w2n_p.pkl $C/iassd-ringpattern-pb-waymo2nuscenes.yaml 3                           # Waymo P, 16,384
t $D/k.pkl $C/iassd-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml 3      # KITTI crop, 20,480
t $D/a1.pkl $C/iassd-sourceonly-recount-pb-nuscenes2kitti.yaml 3                       # nuScenes, 28,672
t $D/i2_p.pkl $C/iassd-ringpattern-pb-lyft40-lyft2nuscenes.yaml 3                      # Lyft-40 P, 20,480
t $D/i2_c1.pkl $C/iassd-global-recount-pb-lyft40-lyft2nuscenes.yaml 3                  # Lyft-40 C1, 36,864
t $DP/ps_p.pkl $C/iassd-ringpattern-pb-pandaset2nuscenes.yaml 3                        # Pandar64 P, 20,480
t $DP/ps_c1.pkl $C/iassd-global-fovcut-recount-pb-pandaset2nuscenes.yaml 3             # Pandar64 C1, 40,960
t $D/w2n_control.pkl $C/iassd-sourceonly-pb-waymo2nuscenes.yaml 6                       # Waymo O at 6 (x1 against 30399)
t $D/eval_nuscenes.pkl $C/iassd-sourceonly-pb-waymo2nuscenes.yaml:DATA_CONFIG_TAR 6 --eval
t $D/eval_kitticrop.pkl $C/iassd-sourceonly-recount-pb-nuscenes2kitti-fovtar.yaml:DATA_CONFIG_TAR 6 --eval
echo "### item98 timing done $(date '+%H:%M:%S')"
