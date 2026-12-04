#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 96 A1 (the paper session, relaying its user 「2実施」, 2026-12-04; design fixed in T05
# before any number): KITTI's seed-668 factor-swap rows (item 91: O 38091, P 38100, L 38102; C1 = 32099) scored on KITTI val
# after FULL AdaBN, exactly as item 42a scored seeds 666 / 667 (scripts/_item42a_evals_20261108.sh part K):
# analysis/adabn_eval.sh <cfg> <ckpt> target 1.0, statistics from 1,000 strided frames of KITTI's unperturbed TRAIN split.
# The first row is the procedure check: O 26843 (seed 666) again, which item 42a scored 80.31 (Car BEV AP_R40, moderate).
# Usage (from ST3D/tools, inside a 1-GPU allocation): bash scripts/_item96_kitti_adabn668_20261204.sh
# Each row logs its own exit status; the next row runs regardless; exit 1 if any row failed. Do not edit while a job runs
# it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
H="Item 96 A1 (T05 §5 item 96; item 42a's procedure at KITTI's third seed), labelled ANALYSIS, eval-only"
O=cfgs/da-ieee-access/centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml
FS=cfgs/da-ieee-access-analysis/factorswap-s2
F=0
while read -r tag cfg job; do
  [ -n "$tag" ] || continue
  echo "=== item96 K $tag (train job $job, epoch 152, $cfg) ($(date '+%F %T')) ==="
  C=$(bash analysis/ckpt_of_job.sh "$job" 152) || { echo "exit 2 (no checkpoint)"; F=$((F+1)); continue; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $tag (train job $job, epoch 152) on KITTI val (moderate, camera-FOV filter) after full AdaBN, statistics from 1000 strided frames of KITTI's unperturbed TRAIN split (no labels). Seed 668 of item 42a's structure = L - P, pattern = C1 - P, density = O - C1; the s666 O row is the procedure check (42a: 80.31)." \
    bash analysis/adabn_eval.sh "$cfg" "$C" target 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" < /dev/null
  s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
done <<EOF
i96_K_O_s666_26843 $O 26843
i96_K_O_s668_38091 $O 38091
i96_K_P_s668_38100 $FS/centerpoint-factorswap-s2-p-pattern.yaml 38100
i96_K_L_s668_38102 $FS/centerpoint-factorswap-s2-l-latcount.yaml 38102
i96_K_C1_s668_32099 $FS/centerpoint-factorswap-s2-r3-density.yaml 32099
EOF
echo "=== item96 A1 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
