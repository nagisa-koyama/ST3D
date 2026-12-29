#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 73 (design fixed 2026-11-29 01:52 JST, before any number): the procedure check,
# which must pass before any term is read. The reused oracle R1's epoch-115 checkpoints (29328 seed 666, 29603 seed 667)
# go through the item 73 rows' evaluation block (c1-density's DATA_CONFIG_TAR, checked equal to flash2flash's and to
# every row's) on today's code, then rule A in PandarGT's cone (device 1, cone true), as the rows' CPU successors score
# them. Pass: rule-A Car BEV within 0.05 of 81.75 (29328) and 81.50 (29603). Run as one short 1-GPU job on the rows'
# GPU generation (a6000_ada / a6000), from ST3D/tools, on the host (it calls singularity). Output
# /home/koyama/data/item73/proccheck/. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item73/proccheck
mkdir -p $OUT
CFG=cfgs/da-ieee-access-analysis/item73/centerpoint-item73-c1-density.yaml
XT=20261129_item73_proccheck
RES=../output/da-ieee-access-analysis/item73/centerpoint-item73-c1-density/$XT/eval/epoch_115/val
F=0
ROWS=()
for spec in "R1_s666:/home/koyama/data/wandb/run-20261017_211636-tmjprck9/files/ckpt/checkpoint_epoch_115.pth" \
            "R1_s667:/home/koyama/data/wandb/run-20261019_123346-ac1rgzvw/files/ckpt/checkpoint_epoch_115.pth"; do
  label=${spec%%:*}; ck=${spec#*:}
  echo "=== $label: $ck ($(date '+%F %T'))"
  bash analysis/eval_checkpoint.sh $CFG $ck i73pc_$label $XT || F=$((F+1))
  PKL=$(readlink -f $RES/i73pc_$label/result.pkl)
  [ -f "$PKL" ] || { echo "no result.pkl for $label at $RES/i73pc_$label" >&2; F=$((F+1)); continue; }
  ROWS+=("[\"$label\", \"$PKL\", 1, true]")
done
[ ${#ROWS[@]} -gt 0 ] || { echo "no row evaluated" >&2; exit 2; }
{ echo "["; for i in "${!ROWS[@]}"; do [ "$i" -gt 0 ] && echo ","; printf '%s' "${ROWS[$i]}"; done; echo; echo "]"; } > $OUT/rows.json
cat $OUT/rows.json
echo "=== rule A ($(date '+%F %T'))"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif \
  python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows.json --protocols as_scored rule_A \
  > $OUT/protocols_Car.txt || F=$((F+1))
cat $OUT/protocols_Car.txt
echo "=== item73 procedure check done: failures $F; pass = rule-A BEV within 0.05 of 81.75 (R1_s666) / 81.50 (R1_s667) ($(date '+%F %T'))"
[ $F -eq 0 ]
