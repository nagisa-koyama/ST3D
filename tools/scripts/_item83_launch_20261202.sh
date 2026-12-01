#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 83 (design fixed before any row; ANALYSIS; this session's user approved two seeds,
# 2026-12-02): submit ONE LN row. 1 GPU x 6, a6000_ada / a6000, node03 excluded, seed as given. Prints submit.sh's line.
#   bash scripts/_item83_launch_20261202.sh <kitti|pandar64> <O|P|L|C1> <666|667>      (DRY=1 prints the command only)
# Pandar64 O at seed 666 is item 74d's row 37983 and is refused here.
set -u
cd /home/koyama/code/ST3D/tools
T=${1:?target}; K=${2:?row}; S=${3:?seed}
case $S in 666|667) ;; *) echo "seed must be 666 or 667" >&2; exit 2;; esac
D=cfgs/da-ieee-access-analysis/item83
k=$(echo $K | tr 'A-Z' 'a-z')
case $T in
  kitti)    case $K in O|P|L|C1) ;; *) echo "row must be O, P, L or C1" >&2; exit 2;; esac
            CFG=$D/centerpoint-item83-kitti-$k-ln.yaml; TIME=1-06:00:00; MEM=96G; EP=152;;
  pandar64) case $K in
              O) [ $S = 667 ] || { echo "Pandar64 O at seed 666 is item 74d's 37983" >&2; exit 2; }
                 CFG=cfgs/da-ieee-access-analysis/item74/centerpoint-item74-spin2flash-ln.yaml; TIME=1-06:00:00;;
              P) CFG=$D/centerpoint-item83-pandar64-p-ln.yaml; TIME=1-06:00:00;;
              L|C1) CFG=$D/centerpoint-item83-pandar64-$k-ln.yaml; TIME=1-12:00:00;;
              *) echo "row must be O, P, L or C1" >&2; exit 2;;
            esac; MEM=150G; EP=115;;
  *) echo "target must be kitti or pandar64" >&2; exit 2;;
esac
[ -f $CFG ] || { echo "missing $CFG" >&2; exit 2; }
NOTE="Item 83 (T05 §5, design fixed 2026-12-02 00:50 JST; paper session's request, this session's user approved two seeds), ANALYSIS: $T $K row of Table S1 with every BN replaced by per-element LayerNorm, seed $S, $EP epochs, 1 GPU x 6; the lattice term L - P and the density term O - C1 read against the BN terms as trained and under AdaBN by the successor (scripts/_item83_eval_20261202.sh)"
CMD=(scripts/submit.sh --gres=gpu:1 --cpus-per-task=10 --mem=$MEM --partition=a6000_ada,a6000 --exclude=node03
     --time=$TIME --job-name=i83${T:0:1}${K}${S:2:1} scripts/run_sourceonly_2gpu.sh $CFG 20261202_item83 i83_${T}_${K}_s$S --seed $S)
if [ "${DRY:-0}" = 1 ]; then echo "WANDB_NOTES=\"$NOTE\" ${CMD[*]}"; exit 0; fi
WANDB_NOTES="$NOTE" "${CMD[@]}"
