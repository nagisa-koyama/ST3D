#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93: cut passes of one LN teacher, GPU part. The rules were pre-declared in 20261004_01
# §5e and run with the tools unchanged (decision B). The teacher AS TRAINED (no AdaBN; it has no BN), score floor 0.0001,
# no W&B, ONE GPU:
#   rule B (SCORE_THRESH): the labelled SOURCE val seen through the teacher's stage 1;
#   rule A (NEG_THRESH):   the target TRAIN through the item 93 student config's own target block.
#     l2n   37557 ep30  B: Lyft val, 37557's own source block (make_teacher_on_source_val_cfg.py --source_from)
#                       A: nuScenes train
#     tacc  T_acc ep20  B: nuScenes val, n008 at 15 sweeps and n015 at 10 (27468's legal-chain view, item93_flat_cfg.py)
#                       A: KITTI train (N->K) and Waymo train (N->W); rule B is shared by the two pairs (one teacher)
#     w2n   ep7         B: Waymo val every 5th frame through the scan pattern (A3's view, item93_flat_cfg.py)
#                       A: nuScenes train
#     p2n   ep115       B: PandaSet val through the scan pattern (rule_b_pandaset_val.py, P-PL's tool)
#                       A: nuScenes train
# The rules, the cut application, the target dumps and the load checks follow on CPU: scripts/_item93_cut_checks_20261203.sh.
#   bash scripts/_item93_cuts_20261203.sh <l2n|tacc|w2n|p2n> <teacher job> <epoch>      (inside a 1-GPU allocation)
# Exit non-zero if any pass fails. Do not edit while a job runs it.
set -u
W=${1:?usage: _item93_cuts_20261203.sh <l2n|tacc|w2n|p2n> <teacher job> <epoch>}; J=${2:?teacher job}; EP=${3:?epoch}
cd /home/koyama/code/ST3D/tools
CK=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "no epoch-$EP checkpoint for job $J" >&2; exit 1; }
CK=${CK/\/home\/koyama\/data/\/storage}
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
F=$P/cfgs
C=cfgs/da-ieee-access-analysis/item93
BIND="--bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D"
OUT=/storage/pseudo_labels/item93_$W
H=/home/koyama/data/pseudo_labels/item93_$W
FAIL=0
echo "=== item 93 cut passes $W: teacher $J epoch $EP, $CK; live HEAD $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
gen() {  # cfg out
  singularity exec --nv $BIND "$SIF" python $P/generate_pseudo_labels.py --cfg_file "$1" --teacher_ckpt "$CK" \
    --out_dir "$2" --thresh 0.0001
  local rc=$?; echo "gen $2 exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
}
case $W in
  l2n)  gen $F/item93_37557_on_lyft_val.yaml ${OUT}_lyft_val
        gen $C/centerpoint-item93-s-st3d-lyft2nuscenes.yaml ${OUT}_nuscenes_train;;
  tacc) gen $F/item93_tacc_on_nuscenes_val_n008_15sweeps.yaml ${OUT}_nuscenes_val_n008_15sweeps
        gen $F/item93_tacc_on_nuscenes_val_n015_10sweeps.yaml ${OUT}_nuscenes_val_n015_10sweeps
        gen $C/centerpoint-item93-s-accum-st3d-nuscenes2kitti.yaml ${OUT}_kitti_train
        gen $C/centerpoint-item93-s-accum-st3d-nuscenes2waymo.yaml ${OUT}_waymo_train;;
  w2n)  gen $F/item93_tw2n_on_waymo_val_int5_ringpattern.yaml ${OUT}_waymo_val_int5_ringpattern
        gen $C/centerpoint-item93-s-ringpattern-st3d-waymo2nuscenes.yaml ${OUT}_nuscenes_train;;
  p2n)  ST=$C/centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml
        mkdir -p ${H}_pandaset_val_ringpattern_smoke ${H}_pandaset_val_ringpattern
        singularity exec --nv $BIND "$SIF" python $P/rule_b_pandaset_val.py --cfg_file $ST --teacher_ckpt "$CK" \
          --out_dir ${OUT}_pandaset_val_ringpattern_smoke --check 4 --max_batches 2 | tee ${H}_pandaset_val_ringpattern_smoke/rule_b.txt
        rc=${PIPESTATUS[0]}; echo "rule B smoke exit $rc"
        if [ $rc -eq 0 ]; then
          singularity exec --nv $BIND "$SIF" python $P/rule_b_pandaset_val.py --cfg_file $ST --teacher_ckpt "$CK" \
            --out_dir ${OUT}_pandaset_val_ringpattern --check 20 | tee ${H}_pandaset_val_ringpattern/rule_b.txt
          rc=${PIPESTATUS[0]}; echo "rule B pandaset val exit $rc"
        fi
        [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
        gen $ST ${OUT}_nuscenes_train;;
  *) echo "unknown teacher $W" >&2; exit 1;;
esac
echo "=== item 93 cut passes $W done: $FAIL failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
