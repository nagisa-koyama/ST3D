#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 151: CPU checks of EQ on P_s->P_f (the single-sweep-density control for accumulation)
# before any GPU row (bug-prevention checklist rules 3, 4, 8; item 143 analysis 2's checks on this pair). ANALYSIS, CPU, no
# label beyond the source loader's.
#   bash scripts/_item151_cpu_20261224.sh identity|boxes|measure_eq|measure_ref|gate
# identity:    EQ at its identity setting against the accumulation row on 40 frames (exit 1 unless every sample is equal);
# boxes:       EQ calibrated as train.py; the calibration check, boxes the thinning empties, CenterHead targets (300 frames);
# measure_eq / measure_ref: analysis/arm_point_count_bins.py on EQ / the single-sweep rows' config (300 frames, same frames);
# gate:        EQ / S in-grid points per 5-m bin within [0.90, 1.10] over 0-70 m (exit 1 otherwise).
# No refcheck: the count reference IS the single-sweep rows' config (26389 / 32124). Outputs /home/koyama/data/item151/checks/.
# Do not edit while a job runs it.
set -euo pipefail
cd /home/koyama/code/ST3D/tools
PART=${1:?usage: _item151_cpu_20261224.sh identity|boxes|measure_eq|measure_ref|gate}
OUT=/home/koyama/data/item151/checks
mkdir -p "$OUT"
D=cfgs/da-ieee-access-analysis/item151
EQ=$D/centerpoint-item151-ps2pf-eq.yaml
IDN=$D/centerpoint-item151-ps2pf-eq-identity.yaml
ACC=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml
S=cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml
export OMP_NUM_THREADS=4
PY=(singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
    /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3)
echo "=== item151 $PART at $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
case "$PART" in
  identity)    "${PY[@]}" analysis/item143_eq_checks.py identity "$IDN" "$ACC" - 40 "$OUT/identity.json" ;;
  boxes)       "${PY[@]}" analysis/item143_eq_checks.py boxes "$EQ" - 300 "$OUT/boxes.json" ;;
  measure_eq)  "${PY[@]}" analysis/arm_point_count_bins.py measure "$EQ" 300 "$OUT/measure_eq.json" ;;
  measure_ref) "${PY[@]}" analysis/arm_point_count_bins.py measure "$S" 300 "$OUT/measure_ref.json" ;;
  gate)        "${PY[@]}" analysis/item143_eq_checks.py gate "$OUT/measure_eq.json" "$OUT/measure_ref.json" "$OUT/gate.json" ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "=== item151 $PART done ($(date '+%F %T')) ==="
