#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 134 (design fixed 2026-12-19 00:27 JST at experiments_md f9acff6, before any band): AP by
# range band of (A) item 133 M's 48 evaluations on S'' and (B) the sparser-source rows of N->K and N->W. Saved result.pkl
# files only, no inference. ANALYSIS: target labels score only.
#
# Run inside the container (singularity exec --nv) on a 1-GPU node, from anywhere:
#   bash scripts/_item134_score_20261219.sh [kitti pandaset waymo]
# KITTI and Waymo use the CUDA IoU kernel (--real-kernel, as their in-run values); PandaSet-64 the CPU op (as item 133's 40969).
# Inputs: /home/koyama/data/item134/manifest.json (A_manifest.json from `item134_rings.py manifest_a` + B_rows.json from
# `manifest_b B_manifest.json`). Outputs: score_<target>.json, then read.txt / read.json over whatever scored.
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
D=/home/koyama/data/item134
TOOL=analysis/item134_rings.py
TARGETS=${*:-kitti pandaset waymo}
declare -A W=([kitti]=8 [pandaset]=6 [waymo]=4)   # Waymo needs about 25 GB per worker (item 110)
echo "=== item134 targets: $TARGETS ($(date '+%F %T'), $(git -C /home/koyama/code/ST3D log -1 --format=%h), host $(hostname)) ==="
nvidia-smi --query-gpu=name --format=csv,noheader || true
rc=0
for t in $TARGETS; do
  rk=--real-kernel; [ "$t" = pandaset ] && rk=
  echo "--- $t (workers ${W[$t]} $rk) $(date '+%T')"
  python3 $TOOL score $D/manifest.json $D/score_$t.json --target $t --workers ${W[$t]} $rk || { echo "item134: $t failed" >&2; rc=1; }
done
S=$(ls $D/score_kitti.json $D/score_pandaset.json $D/score_waymo.json 2>/dev/null)
[ -n "$S" ] && python3 $TOOL read $S --txt $D/read.txt --json $D/read.json > /dev/null || rc=1
echo "=== item134 done: exit $rc ($(date '+%F %T')) ==="
exit $rc
