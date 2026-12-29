#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 141 (the paper session's request of 2026-12-21 ~01:30 JST, relaying its user's 「採点を頼む」;
# design fixed in T05 before any score): item 107's P_s->P_f row redone for the rows that replaced 29327 / 29602 in tab:main,
# the rule's depth N = 2 at 150,000 voxels (41381 / 41382, T05 item 138 (i)). Evaluation only, 1 GPU, ANALYSIS.
#   rows   none and plain (full AdaBN, every BN layer, 1,000 strided PandarGT TRAIN frames, MIX 1.0, no labels) on 41381 / 41382,
#          epoch 115, through their own config (its DATA_CONFIG_TAR is 29327's; tests/test_ps2pf_rule150k_config.py);
#   check  plain on 29327 (item 107's config and checkpoint) under a new tag, against 38562's as-scored 21.2804, first.
# Then rule A in PandarGT's cone on CPU through analysis/b1_score_rows.sh (Car 0.7 / 0.5, Pedestrian), as 41519 / 41520.
# Every scoring writes its own folder (--extra_tag and --eval_tag = i141_s2f_<arm>_<job>).
#   bash scripts/_item141_ps2pf_adabn_20261221.sh       (DRY=1 prints the commands and resolves paths)
# From ST3D/tools, inside a 1-GPU allocation. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
DRY=${DRY:-0}
OUT=/home/koyama/data/item141
EP=115
NEW=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml
OLD=cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep.yaml
# label job config stats
ROWS="chk_plain_29327:29327:$OLD:target none_41381:41381:$NEW:none plain_41381:41381:$NEW:target none_41382:41382:$NEW:none plain_41382:41382:$NEW:target"
tag_of() { echo "i141_s2f_$1"; }
pkl_of() { local c=${2#cfgs/}; echo "/home/koyama/code/ST3D/output/$(dirname $c)/$(basename $c .yaml)/$(tag_of $1)/eval/epoch_$EP/$(tag_of $1)/result.pkl"; }

ev() {   # ev <label> <command...>: log to $OUT/<label>.log; "label bev 3d exit wandb" (moderate column as scored)
  local L=$1; shift
  echo "=== $L ($(date '+%F %T'))"
  "$@" > $OUT/$L.log 2>&1
  local rc=$? T B Z R
  T=$(tr '\r' '\n' < $OUT/$L.log | /usr/bin/grep -A3 'Car AP_R40@0.70, 0.70, 0.70:' | tail -4)
  B=$(printf '%s\n' "$T" | sed -n 's/^bev  AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  Z=$(printf '%s\n' "$T" | sed -n 's/^3d   AP:[0-9.]*, \([0-9.]*\),.*/\1/p' | tail -1)
  R=$(sed -n 's/.*Run data is saved locally in .*run-[0-9_]*-\([a-z0-9]*\).*/\1/p' $OUT/$L.log | head -1)
  echo "$L ${B:-NA} ${Z:-NA} $rc ${R:-NA}" | tee -a $SUM
}

[ "$DRY" = 1 ] || { mkdir -p $OUT; SUM=$OUT/summary.txt; echo "# item 141, started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}" > $SUM; }
SPECS=()
for r in $ROWS; do
  IFS=: read -r L J C S <<< "$r"
  K=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "item141: no epoch-$EP checkpoint for $J" >&2; exit 1; }
  [ -f "$C" ] || { echo "item141: missing config $C" >&2; exit 1; }
  SPECS+=("$L:$(pkl_of $L $C):1:1")
  if [ "$DRY" = 1 ]; then
    echo "bash analysis/adabn_eval.sh $C $K $S 1.0 $(tag_of $L) --extra_tag $(tag_of $L) --eval_tag $(tag_of $L)"
    echo "  -> $(pkl_of $L $C)"
    continue
  fi
  echo "ckpt $L $K" >> $SUM
  WANDB_NOTES="Item 141 (T05 §5, labelled ANALYSIS): P_s->P_f at the rule's depth under test-time AdaBN, $L (checkpoint of $J, epoch $EP, stats $S), item 107's procedure." \
    ev $L bash analysis/adabn_eval.sh $C $K $S 1.0 $(tag_of $L) --extra_tag $(tag_of $L) --eval_tag $(tag_of $L)
done
if [ "$DRY" = 1 ]; then echo "bash analysis/b1_score_rows.sh $OUT $EP ${SPECS[*]}"; exit 0; fi
echo "=== rule A ($(date '+%F %T'))"
bash analysis/b1_score_rows.sh $OUT $EP "${SPECS[@]}"
echo "exit $? rule A" | tee -a $SUM
echo "=== item141 done ($(date '+%F %T'))" | tee -a $SUM
