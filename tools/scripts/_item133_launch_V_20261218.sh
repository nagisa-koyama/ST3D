#!/bin/bash
# experiments_md 20261003_05 §5 item 133 V (design fixed 2026-12-18 13:10 JST, before any number): occupied voxels and points
# per occupied voxel in the training inputs of O, h^lat (P), h^eq (L) and h^den (C1) on KITTI, Waymo and PandaSet-64, and the
# achieved match of h^eq to h^lat. CPU only, ANALYSIS, descriptive. 1,000 strided TRAIN frames, two views (as trained,
# augmentation off). The calibrated h^eq / h^den rows also write their per-bin rates (item 133 M reads L's).
# Run once: bash scripts/_item133_launch_V_20261218.sh
set -euo pipefail
cd /home/koyama/code/ST3D/tools
IMG=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
OUT=/home/koyama/data/item133/V
mkdir -p $OUT
SI="singularity exec --bind /home/koyama/data/:/storage $IMG"
DA=cfgs/da-ieee-access
S2=cfgs/da-ieee-access-analysis/factorswap-s2
declare -A CFG=(
  [k_O]=$DA/centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml
  [k_P]=$S2/centerpoint-factorswap-s2-p-pattern.yaml
  [k_L]=$S2/centerpoint-factorswap-s2-l-latcount.yaml
  [k_C1]=$S2/centerpoint-factorswap-s2-r3-density.yaml
  [w_O]=$DA/centerpoint-sourceonly-waymo2waymo.yaml
  [w_P]=$DA/centerpoint-ringpattern-waymo2nuscenes.yaml
  [w_L]=$DA/centerpoint-global-toponly-recount-latcount-waymo2nuscenes.yaml
  [w_C1]=$DA/centerpoint-global-toponly-recount-waymo2nuscenes.yaml
  [p_O]=$DA/centerpoint-pandaset-spin2spin.yaml
  [p_P]=$DA/centerpoint-ringpattern-pandaset2nuscenes.yaml
  [p_L]=$DA/centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml
  [p_C1]=$DA/centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml
)
for k in "${!CFG[@]}"; do [ -f "${CFG[$k]}" ] || { echo "missing ${CFG[$k]}" >&2; exit 2; }; done
Q=$(squeue -u koyama -h | wc -l); [ $((Q + 15)) -le 20 ] || { echo "only $((20 - Q)) submissions left, need 15" >&2; exit 2; }
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
H="Item 133 V (T05 §5, design fixed 2026-12-18 13:10 JST; the paper session's B2 for the eleventh review), ANALYSIS, CPU only, no W&B"
declare -A J
for t in k w p; do
  for r in O P L C1; do
    key=${t}_$r
    J[$key]=$(EST_H=2 WANDB_NOTES="$H: occupied voxels and points per voxel of $key (${CFG[$key]}), 1,000 strided TRAIN frames, as trained and augmentation off" \
      scripts/submit.sh --partition=a100,a6000_ada --cpus-per-task=4 --mem=64G --time=08:00:00 --job-name=i133V_$key \
      --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="$SI python3 analysis/item133_voxel_stats.py measure ${CFG[$key]} 1000 $OUT/$key.json" < /dev/null | jid)
    [ -n "${J[$key]}" ] || { echo "submission of $key failed" >&2; exit 3; }
  done
done
declare -A NAME=([k]=KITTI [w]=Waymo [p]=PandaSet-64)
for t in k w p; do
  R=$(EST_H=0.1 WANDB_NOTES="$H: report of ${NAME[$t]} (O, h^lat, h^eq, h^den)" \
    scripts/submit.sh --dependency=afterok:${J[${t}_O]}:${J[${t}_P]}:${J[${t}_L]}:${J[${t}_C1]} --kill-on-invalid-dep=yes \
    --partition=a100,a6000_ada --cpus-per-task=1 --mem=8G --time=00:20:00 --job-name=i133Vr_$t \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="$SI python3 analysis/item133_voxel_stats.py report '${NAME[$t]}' $OUT/${t}_O.json $OUT/${t}_P.json $OUT/${t}_L.json $OUT/${t}_C1.json > $OUT/report_$t.md" \
    < /dev/null | jid)
  echo "item133 V ${NAME[$t]}: O ${J[${t}_O]} P ${J[${t}_P]} L ${J[${t}_L]} C1 ${J[${t}_C1]} -> report $R"
done
