#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 97, step 1 (IA-SSD on Waymo; the paper session's user 「進める」 relayed, this session's
# user approved the GPU evaluation 2026-12-04; design fixed in T05 before any number): the five W->N IA-SSD rows of rule PB
# scored on Waymo val (unperturbed) with cfgs/da-ieee-access-analysis/item97/iassd-pb-evalonly-on-waymo.yaml, epoch 7,
# TWICE each (IA-SSD samples its test points at random; the reading takes the mean of the two scorings, as rule PB's rows).
# O = PB control 30417 (s666) / 30882 (s667); P = h^lat 30413 (s666); C1 = h^den 30415 (s666) / 30880 (s667).
# Usage (from ST3D/tools, inside a 1-GPU allocation): bash scripts/_item97_iassd_waymo_evals_20261204.sh
# Refuses while the config still says BUDGET PENDING. Each scoring logs its exit status; exit 1 if any failed.
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access-analysis/item97/iassd-pb-evalonly-on-waymo.yaml
/usr/bin/grep -q 'BUDGET PENDING' $CFG && { echo "item97: $CFG still says BUDGET PENDING" >&2; exit 2; }
F=0
# Procedure check first (T05 item 97): O 30417 rescored on nuScenes val with its own PB config must land within 0.30 AP of its
# recorded mean 21.77 (scorings 21.70 / 21.84, 20261024_05 §10.5). If it fails, nothing of item 97 is read.
C=$(bash analysis/ckpt_of_job.sh 30417 7) || { echo "item97: no checkpoint for 30417"; exit 1; }
echo "=== item97 i97_N_O_s666_30417_check (procedure check, nuScenes val, $C) ($(date '+%F %T')) ==="
WANDB_NOTES="Item 97 step 1 procedure check (T05 §5 item 97), ANALYSIS, eval only: IA-SSD PB W->N control 30417 rescored on nuScenes val with its own config; must reproduce 21.77 within 0.30." \
  bash analysis/eval_checkpoint.sh cfgs/da-ieee-access-pointrcnn/iassd-sourceonly-pb-waymo2nuscenes.yaml "$C" i97_N_O_s666_30417_check 20261204_i97 < /dev/null
s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
for row in "O 666 30417" "O 667 30882" "P 666 30413" "C1 666 30415" "C1 667 30880"; do
  set -- $row
  C=$(bash analysis/ckpt_of_job.sh "$3" 7) || { echo "item97: no checkpoint for $3"; F=$((F+1)); continue; }
  for r in 1 2; do
    tag=i97_W_${1}_s${2}_${3}_r$r
    echo "=== item97 $tag (train job $3, epoch 7, $C) ($(date '+%F %T')) ==="
    WANDB_NOTES="Item 97 step 1 (T05 §5 item 97), labelled ANALYSIS, eval only: IA-SSD W->N PB row $3 ($1, seed $2) scored on Waymo val (unperturbed, rule PB eval budget), scoring $r of 2. O = PB control 30417 / 30882, P = 30413, C1 = 30415 / 30880; density O - C1, C1 - P; oracle bar BEV 60.92 / 3D 46.77 (20261011_07 §3)." \
      bash analysis/eval_checkpoint.sh "$CFG" "$C" "$tag" 20261204_i97 < /dev/null
    s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
  done
done
echo "=== item97 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
