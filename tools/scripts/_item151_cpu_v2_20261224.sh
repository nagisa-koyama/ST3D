#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 151, v2 of _item151_cpu_20261224.sh (which stays as the record of 42463-42467). CPU checks of EQ
# on P_s->P_f (the single-sweep-density control for accumulation) before any GPU row. ANALYSIS, CPU, no label beyond the source
# loader's.
#   bash scripts/_item151_cpu_v2_20261224.sh identity|boxes|measure_eq|measure_ref|gate
# What changed from v1, and why:
#   - identity: the check script now finds PandaSet's frame list (`pandaset_infos`); v1 died on `ds.infos` (42463).
#   - boxes / measures: 287 frames at stride 17 instead of 300 at stride 16. PandaSet's train split is 61 sequences of 80 frames in
#     order, and the accumulation row adds the PRECEDING frame, so a sequence's first frame holds one sweep. Stride 16 divides 80,
#     so every fifth measured frame was a sequence start (60 of 300, 20 %; 1.25 % in training), where EQ thins one sweep to about
#     half of S. That alone made v1's gate (42467) read 0.923. Stride 17 is coprime to 80 and meets 4 starts in 287 (1.4 %).
#   The gate itself (band, bins, reference) is unchanged.
# Outputs /home/koyama/data/item151/checks/v2/. Do not edit while a job runs it.
set -euo pipefail
cd /home/koyama/code/ST3D/tools
PART=${1:?usage: _item151_cpu_v2_20261224.sh identity|boxes|measure_eq|measure_ref|gate}
OUT=/home/koyama/data/item151/checks/v2
mkdir -p "$OUT"
N=287
D=cfgs/da-ieee-access-analysis/item151
EQ=$D/centerpoint-item151-ps2pf-eq.yaml
IDN=$D/centerpoint-item151-ps2pf-eq-identity.yaml
ACC=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml
S=cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml
export OMP_NUM_THREADS=4
PY=(singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
    /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3)
echo "=== item151 v2 $PART at $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
case "$PART" in
  identity)    "${PY[@]}" analysis/item143_eq_checks.py identity "$IDN" "$ACC" - 40 "$OUT/identity.json" ;;
  boxes)       "${PY[@]}" analysis/item143_eq_checks.py boxes "$EQ" - "$N" "$OUT/boxes.json" ;;
  measure_eq)  "${PY[@]}" analysis/arm_point_count_bins.py measure "$EQ" "$N" "$OUT/measure_eq.json" ;;
  measure_ref) "${PY[@]}" analysis/arm_point_count_bins.py measure "$S" "$N" "$OUT/measure_ref.json" ;;
  gate)        "${PY[@]}" analysis/item143_eq_checks.py gate "$OUT/measure_eq.json" "$OUT/measure_ref.json" "$OUT/gate.json" ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "=== item151 v2 $PART done ($(date '+%F %T')) ==="
