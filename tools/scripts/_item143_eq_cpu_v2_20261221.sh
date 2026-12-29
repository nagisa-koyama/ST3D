#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 143, analysis 2: CPU checks of the equal-count control (EQ) before any GPU row
# (bug-prevention checklist rules 3, 4, 8; T05's estimate, 40e44d4). ANALYSIS, CPU, no label beyond the source loader's.
#   bash scripts/_item143_eq_cpu_20261221.sh identity|refcheck|boxes|measure_eq|measure_ref|gate NUSCENES_N008|NUSCENES_N015
# identity: EQ at its identity setting against ACC on 40 frames (exit 1 unless every sample is equal);
# refcheck: the 1-sweep reference block against S's loader on 40 frames (exit 1 unless equal);
# boxes: EQ calibrated as train.py; the calibration check, boxes the thinning empties, CenterHead targets (300 frames);
# measure_eq / measure_ref: analysis/arm_point_count_bins.py on EQ / the reference block (300 frames, same frames);
# gate: EQ / S in-grid points per 5-m bin within [0.90, 1.10] over 0-70 m (exit 1 otherwise).
# Outputs /home/koyama/data/item143/eq/v2/. Do not edit while a job runs it.
# v2 (15:49 JST 2026-12-21): the same checks after EQ took MIN_HIST_BIN_FRACTION 0.0 (the first run's gate 41631 read 1.46 x S at
# 0-5 m); a copy, because the first runner was still executing when the config changed.
set -euo pipefail
cd /home/koyama/code/ST3D/tools
PART=${1:?usage: _item143_eq_cpu_20261221.sh <part> <block>}
BLK=${2:?usage: _item143_eq_cpu_20261221.sh <part> <block>}
case "$BLK" in NUSCENES_N008|NUSCENES_N015) ;; *) echo "unknown block $BLK"; exit 2 ;; esac
OUT=/home/koyama/data/item143/eq/v2
mkdir -p "$OUT"
D=cfgs/da-ieee-access-analysis/item143
EQ=$D/centerpoint-item143-eq-nuscenes2waymo.yaml
REF=$D/centerpoint-item143-acc-1sweep-reference.yaml
IDN=$D/centerpoint-item143-eq-identity-nuscenes2waymo.yaml
ACC=cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2waymo.yaml
S=cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes.yaml
export OMP_NUM_THREADS=4
PY=(singularity exec --bind /home/koyama/data/:/storage /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3)
echo "=== item143 EQ $PART $BLK at $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
case "$PART" in
  identity)    "${PY[@]}" analysis/item143_eq_checks.py identity "$IDN" "$ACC" "$BLK" 40 "$OUT/identity_$BLK.json" ;;
  refcheck)    "${PY[@]}" analysis/item143_eq_checks.py refcheck "$REF" "$S" "$BLK" 40 "$OUT/refcheck_$BLK.json" ;;
  boxes)       "${PY[@]}" analysis/item143_eq_checks.py boxes "$EQ" "$BLK" 300 "$OUT/boxes_$BLK.json" ;;
  measure_eq)  "${PY[@]}" analysis/arm_point_count_bins.py measure "$EQ" 300 "$OUT/measure_eq_$BLK.json" "$BLK" ;;
  measure_ref) "${PY[@]}" analysis/arm_point_count_bins.py measure "$REF" 300 "$OUT/measure_ref_$BLK.json" "$BLK" ;;
  gate)        "${PY[@]}" analysis/item143_eq_checks.py gate "$OUT/measure_eq_$BLK.json" "$OUT/measure_ref_$BLK.json" \
                 "$OUT/gate_$BLK.json" ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "=== item143 EQ $PART $BLK done ($(date '+%F %T')) ==="
