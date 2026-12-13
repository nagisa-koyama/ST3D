#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 121: the scoring successor of one Lyft-64 lattice row (submitted `afterany` on it). The
# epoch-30 checkpoint on Lyft-64 val through the row's own config (DATA_CONFIG_TAR = O_L64's), as trained (`none`) and under
# full AdaBN (`target`: 1,000 strided frames of Lyft-64 TRAIN in the eval-mode view, unperturbed, no labels), by
# analysis/adabn_eval.sh, as the other targets' lattice rows under AdaBN. Logs /home/koyama/data/item121/<tag>.log.
#   bash scripts/_item121_eval_20261213.sh <train job> <p|l> <seed>
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
J=${1:?job}; R=${2:?p|l}; S=${3:?seed}
OUT=/home/koyama/data/item121
D=cfgs/da-ieee-access-analysis/factorswap-lyft64
case $R in p) CFG=$D/centerpoint-factorswap-lyft64-p-ringpattern.yaml;; l) CFG=$D/centerpoint-factorswap-lyft64-l-latcount.yaml;;
  *) echo "row must be p or l" >&2; exit 2;; esac
mkdir -p $OUT
C=$(bash analysis/ckpt_of_job.sh "$J" 30) || { echo "no epoch-30 checkpoint for $J" >&2; exit 1; }
F=0
for st in none target; do
  tag=i121_${R}_s${S}_${J}_$([ $st = none ] && echo none || echo ada)
  echo "=== $tag ($C) ($(date '+%F %T'))"
  WANDB_NOTES="Item 121 (T05 §5 item 121), ANALYSIS, eval only: Lyft-64 lattice row $R (train job $J, seed $S, epoch 30) on Lyft-64 val, $([ $st = none ] && echo 'as trained' || echo 'under full AdaBN, statistics from 1000 strided Lyft-64 TRAIN frames, no labels')." \
    bash analysis/adabn_eval.sh "$CFG" "$C" "$st" 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" < /dev/null > "$OUT/$tag.log" 2>&1
  s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
done
echo "=== item121 scorings of $R s$S done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
