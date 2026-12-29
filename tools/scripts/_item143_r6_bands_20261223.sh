#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 143 analysis 2, R6 (fixed 2026-12-21 before any EQ number): item 134's band scorer
# (analysis/item134_rings.py, scoring code unchanged; its row list takes EQ) on EQ's saved predictions as trained, KITTI and
# Waymo, with item 134's gate; then item 134's reader over its own score files plus EQ's (B's words on d = EQ - S_A, EQ - ACC
# beside). Saved result.pkl files only, no inference. ANALYSIS: target labels score only.
# Run inside the container (singularity exec --nv) on a 1-GPU node:  bash scripts/_item143_r6_bands_20261223.sh
# Inputs: /home/koyama/data/item143/eq/bands/EQ_rows.json (EQ_manifest_builder.py -> manifest_b). Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
D=/home/koyama/data/item143/eq/bands
B=/home/koyama/data/item134
TOOL=analysis/item134_rings.py
echo "=== item143 R6 ($(date '+%F %T'), $(git -C /home/koyama/code/ST3D log -1 --format=%h), host $(hostname)) ==="
nvidia-smi --query-gpu=name --format=csv,noheader || true
rc=0
python3 $TOOL score $D/EQ_rows.json $D/score_eq_kitti.json --target kitti --workers 8 --real-kernel || { echo "R6: kitti failed" >&2; rc=1; }
python3 $TOOL score $D/EQ_rows.json $D/score_eq_waymo.json --target waymo --workers 4 --real-kernel || { echo "R6: waymo failed" >&2; rc=1; }
python3 $TOOL read $B/score_kitti.json $B/score_pandaset.json $B/score_waymo.json $D/score_eq_kitti.json $D/score_eq_waymo.json \
  --txt $D/read_r6.txt --json $D/read_r6.json > /dev/null || rc=1
echo "=== item143 R6 done: exit $rc ($(date '+%F %T')) ==="
exit $rc
