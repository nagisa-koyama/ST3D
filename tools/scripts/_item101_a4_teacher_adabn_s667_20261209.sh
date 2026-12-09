#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 101 (this session's user approved 2026-12-05 「評価する」): the SEED-667 A4 teacher 38469 epoch 20 under
# full AdaBN (the design approved 2026-12-05 names this evaluation "when it lands"), scored as item 44 scored the other teachers (analysis/adabn_eval.sh <cfg> <ckpt> none|target 1.0; statistics from
# 1,000 strided Waymo TRAIN frames, MIX 1.0, no labels). Config: the A4 stage-3 config, whose target block is the row's input
# (rule-G SHIFT_COOR -0.044). Procedure check first: `none` must reproduce T = 49.4961 (bo7gtfth, stage 2 38471) within 0.05 Car BEV.
# Usage (from ST3D/tools, inside a 1-GPU allocation): bash scripts/_item101_a4_teacher_adabn_s667_20261209.sh
# Do not edit while a job runs it. ANALYSIS: Waymo val labels score only.
set -u
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml
C=$(bash analysis/ckpt_of_job.sh 38469 20) || { echo "exit 2 (no checkpoint)"; exit 2; }
echo "checkpoint $C"
F=0
for stats in none target; do
  tag=i101_T_s667_38469_$stats
  echo "=== item101 $tag ($(date '+%F %T')) ==="
  if [ "$stats" = none ]; then
    N="Item 101 (T05 §5 item 101), ANALYSIS, eval-only: procedure check, seed-667 A4 teacher 38469 epoch 20 on Waymo val at rule G WITHOUT AdaBN through the AdaBN path; must reproduce 49.4961 (stage 2 38471) within 0.05."
  else
    N="Item 101 (T05 §5 item 101), ANALYSIS, eval-only: seed-667 A4 teacher 38469 epoch 20 on Waymo val at rule G after full AdaBN (1,000 strided Waymo TRAIN frames, no labels), as item 44 scored 27471; the seed-667 A4 row 38759 (54.52) is read against it, beside 29511 - teacher(AdaBN) of seed 666 (38431)."
  fi
  WANDB_NOTES="$N" bash analysis/adabn_eval.sh "$CFG" "$C" "$stats" 1.0 "$tag" --extra_tag "$tag" --eval_tag "$tag" < /dev/null
  s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
done
echo "=== item101 done: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
