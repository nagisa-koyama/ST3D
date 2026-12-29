#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 89 (design fixed before any number): evaluation only, no training. The nuScenes oracle
# 25743's epoch-20 checkpoint (the source-only control of every gap row) scored on PandarGT val (the new cell) and on
# Pandar64 val (procedure check: must reproduce item 34's E1 rule-A Car BEV within 0.05). One 1-GPU allocation on
# a6000_ada / a6000 (E1 31983 ran on a6000), from ST3D/tools, on the host. The reading is analysis/item89_read.py, a CPU
# successor. Do not edit while a job runs it.
#   bash scripts/_item89_eval_20261202.sh
set -u
cd /home/koyama/code/ST3D/tools
CK=$(bash analysis/ckpt_of_job.sh 25743 20) || { echo "no epoch-20 checkpoint for 25743" >&2; exit 1; }
XT=20261202_item89
F=0
echo "=== PandarGT: 25743 $CK ($(date '+%F %T'))"
bash analysis/eval_checkpoint.sh cfgs/da-ieee-access-analysis/item89/centerpoint-item89-evalonly-nuscenes-oracle-on-pandargt.yaml \
  $CK i89_gt_25743 $XT || F=$((F+1))
echo "=== Pandar64 (procedure check): 25743 ($(date '+%F %T'))"
bash analysis/eval_checkpoint.sh cfgs/da-ieee-access-analysis/factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-nuscenes-oracle-on-pandaset.yaml \
  $CK i89_spin_25743 $XT || F=$((F+1))
echo "=== item89 evaluations done: failures $F ($(date '+%F %T'))"
[ $F -eq 0 ]
