#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 162: score one W->L_40 checkpoint on Lyft-40 val as the teacher 41865 was scored (item 146 part 2:
# the twin config, SHIFT_COOR by rule G, whole val split): as trained (none) and with the target's statistics (target, 1,000
# strided Lyft-40 TRAIN frames, no labels); then with the source's (source_all, 1,000 Waymo TRAIN frames through the lattice, the
# student's config), item 152's column for the split of the gain. ANALYSIS columns beside the row; labels score only.
#   bash scripts/_item162_evals.sh <job:<jobid>:<epoch> | host ckpt path> <tag>     (inside a 1-GPU allocation)
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SPEC=${1:?ckpt or job:<id>:<epoch>}; TAG=${2:?tag}
TWIN=cfgs/da-ieee-access-analysis/item146/centerpoint-item146-w-on-lyft40-ruleg.yaml
STUDENT=cfgs/da-ieee-access/item162/centerpoint-ringpattern-st3d-waymo2lyft40.yaml
case "$SPEC" in
  job:*) C=$(bash analysis/ckpt_of_job.sh "$(echo "$SPEC" | cut -d: -f2)" "$(echo "$SPEC" | cut -d: -f3)") || { echo "no checkpoint for $SPEC"; exit 2; } ;;
  *) C=$SPEC ;;
esac
[ -s "$C" ] || { echo "no checkpoint $C"; exit 2; }
F=0
for s in none:$TWIN target:$TWIN source_all:$STUDENT; do
  m=${s%%:*}; cfg=${s#*:}; t=i162_${TAG}_$m
  echo "=== item162 $TAG stats $m ($C) ($(date '+%F %T')) ==="
  WANDB_NOTES="Item 162 (T05 §5), eval-only: W->L_40 $TAG on Lyft-40 val, statistics $m; readings fixed in T05 item 162." \
    bash analysis/adabn_eval.sh "$cfg" "$C" $m 1.0 $t --extra_tag $t --eval_tag $t < /dev/null || { echo "$t failed"; F=$((F + 1)); }
done
echo "=== item162 $TAG scored: failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
