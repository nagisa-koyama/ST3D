#!/bin/bash
# experiments_md 20261003_05 §5 item 91 (paper session's referee round 6, M1, 2026-12-02; design fixed before any row):
# KITTI's third seed, 668, for the lattice term L - P (h^eq - h^lat), the density term O - C1 (O - h^den) and C1 - P
# (h^den - h^lat). New rows O, P, L at seed 668 in the two-seed rows' recipe (1 GPU x 6, 152 epochs, in-run KITTI val
# moderate with the camera-FOV filter); C1 at seed 668 is 32099 (reused). ANALYSIS (KITTI TRAIN labels train every row).
# With a second argument the row waits afterok on that job (analysis/item91_checks.py).
#   bash scripts/_item91_launch_20261202.sh <O|P|L> [check_job]        (DRY=1 prints the command only)
set -euo pipefail
cd /home/koyama/code/ST3D/tools
ROW=${1:?usage: _item91_launch_20261202.sh <O|P|L> [check_job]}
S=668
case $ROW in
  O) CFG=cfgs/da-ieee-access/centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml; TWIN="26843 / 31817";;
  P) CFG=cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-p-pattern.yaml; TWIN="32283 / 32284";;
  L) CFG=cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-l-latcount.yaml; TWIN="32289 / 32290";;
  *) echo "row must be O, P or L" >&2; exit 2;;
esac
[ -f $CFG ] || { echo "missing $CFG" >&2; exit 2; }
DEP=(); [ -n "${2:-}" ] && DEP=(--dependency=afterok:$2 --kill-on-invalid-dep=yes)
Q=$(squeue -u koyama -h | wc -l)
[ $((Q + 1)) -le 18 ] || { echo "18 submitted jobs already" >&2; exit 2; }
NOTE="Item 91 (T05 §5; paper session's referee round 6 M1; this session's user approved), labelled ANALYSIS (KITTI TRAIN labels): KITTI row $ROW at seed 668, the recipe of $TWIN (1 GPU x 6, 152 epochs). Terms at seed 668 with C1 = 32099: L - P, O - C1, C1 - P, Car BEV R40 IoU 0.7 moderate; three-seed reading: detected if the mean is >= 2 AP with one sign at all three seeds, sign only if the terms differ by more than 3."
CMD=(scripts/submit.sh --gres=gpu:1 --cpus-per-task=10 --mem=96G --partition=a6000_ada,a6000 --exclude=node03
     --time=1-06:00:00 --job-name=i91k${ROW}8 ${DEP[@]+"${DEP[@]}"}
     scripts/run_sourceonly_2gpu.sh $CFG 20261202_item91 i91_kitti_${ROW}_s668 --seed 668)
if [ "${DRY:-0}" = 1 ]; then echo "WANDB_NOTES=\"$NOTE\" ${CMD[*]}"; exit 0; fi
WANDB_NOTES="$NOTE" "${CMD[@]}" < /dev/null
