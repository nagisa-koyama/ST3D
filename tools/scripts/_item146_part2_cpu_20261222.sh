#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 146 part 2 (W->L_40): CPU checks of the lattice row and its equal-density control before
# any GPU row (bug-prevention checklist rules 4 and 8). ANALYSIS, CPU, no label beyond the source loader's.
#   bash scripts/_item146_part2_cpu_20261222.sh rows|eqboxes|counts
# rows:    identity of RING_PATTERN.ELEVATIONS_DEG on 48 Waymo TRAIN frames (exit 1 unless every sample equals the
#          SPACING_DEG path's), then the lattice row's boxes / rows / targets on 300 frames against the twin;
# eqboxes: the control calibrated as train.py calibrates it; the calibration check, emptied boxes, CenterHead targets (300);
# counts:  analysis/arm_point_count_bins.py measure on both rows (300 frames each), then its gate (exit 1 unless MATCHED).
# Outputs /home/koyama/data/item146/part2/checks/. Do not edit while a job runs it.
set -euo pipefail
cd /home/koyama/code/ST3D/tools
PART=${1:?usage: _item146_part2_cpu_20261222.sh rows|eqboxes|counts}
OUT=/home/koyama/data/item146/part2/checks
mkdir -p "$OUT"
D=cfgs/da-ieee-access-analysis/item146
LAT=$D/centerpoint-item146-w2lyft40-lattice.yaml
EQ=$D/centerpoint-item146-w2lyft40-eqdensity.yaml
TWIN=$D/centerpoint-item146-w-on-lyft40-ruleg.yaml
export OMP_NUM_THREADS=4
PY=(singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
    /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3)
echo "=== item146 part2 $PART at $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
case "$PART" in
  rows)    "${PY[@]}" analysis/item146_part2_checks.py identity "$LAT" 48 "$OUT/identity.json"
           "${PY[@]}" analysis/item146_part2_checks.py boxes "$LAT" "$TWIN" 300 "$OUT/boxes_lattice.json" ;;
  eqboxes) "${PY[@]}" analysis/item146_part2_checks.py eqboxes "$EQ" 300 "$OUT/boxes_eq.json" ;;
  counts)  "${PY[@]}" analysis/arm_point_count_bins.py measure "$LAT" 300 "$OUT/measure_lattice.json"
           "${PY[@]}" analysis/arm_point_count_bins.py measure "$EQ" 300 "$OUT/measure_eq.json"
           "${PY[@]}" analysis/arm_point_count_bins.py gate "$OUT/measure_lattice.json" "$OUT/measure_eq.json" ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "=== item146 part2 $PART done ($(date '+%F %T')) ==="
