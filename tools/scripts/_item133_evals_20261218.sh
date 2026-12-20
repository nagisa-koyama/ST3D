#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 133 (design fixed 2026-12-18 13:10 JST, before any number): the evaluations of M and F,
# run inside a 1-GPU allocation (submitted by scripts/_item133_launch_20261218.sh).
#   M <K|W|P>: item 47's 24 checkpoints scored on S'' (the target's val thinned by h^eq's own training cut), stats `none` and
#              `target` (full AdaBN on 1,000 strided frames of S'' TRAIN, eval-mode view, thinned the same way). Rows, twins and
#              tags from analysis/make_item133_configs.py --rows; the first KITTI row is procedure check 2 (L_K `none` against
#              42a', 66.89 / 66.12).
#   F <cfg>:<job>:<tag> ...: an F row's final checkpoint (epoch 152) after full AdaBN on 1,000 strided frames of the cropped
#              KITTI TRAIN split (`target`).
#   FE <M|B>:  item 133 FE (design fixed 2026-12-19 14:55 JST): F's 12 cropped checkpoints scored on M's KITTI cut (M) or item
#              47's (B), each added to F's config, stats `none` and `target`. Rows from make_item133_configs.py --fe_rows; part M
#              starts with procedure check 2 (F's O seed 666 `none` on F's own config, against its logged 84.30).
#   FRV <A|D|P> [only|skip <job>,<job>,...]: FR's checkpoints (T05 item 133 FR). A: full AdaBN on 1,000 strided frames of the
#              cropped KITTI TRAIN split for every BatchNorm row; D: Appendix A's drop check (procedure check, then cropped O and
#              R9 / R8 on validation clouds cut the way the row trained); P (item 133 FRP): F's cropped O seed 666 unperturbed, then
#              at OSENS-2's four evaluation-time pitches. Rows from make_item133_configs.py --frv_rows; `only` / `skip` keep or
#              drop the rows of the listed training jobs.
# Each row resolves its checkpoint from the training job's log (analysis/ckpt_of_job.sh), logs its exit status, and the next
# row runs regardless; exit 1 if any row failed. Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
cd /home/koyama/code/ST3D/tools
[ $# -ge 2 ] || { echo "usage: _item133_evals_20261218.sh M <K|W|P> | F <cfg>:<job>:<tag> ... | FE <M|B> | FRV <A|D|P> [only|skip <jobs>]" >&2; exit 2; }
H="Item 133 (T05 §5 item 133, design fixed 2026-12-18 13:10 JST), labelled ANALYSIS, eval-only"
declare -A TGT=([K]="S'' = KITTI val thinned by L_K's own RANGE_KEEP (moderate, camera-FOV filter)" \
                [W]="S'' = Waymo val (every 5th frame), TOP LiDAR, thinned by L_W's per-bin rates (RANGE_KEEP)" \
                [P]="S'' = Pandar64 spin val, HDL-32E field of view (RING_FOV_CUT) and L's per-bin rates (RANGE_KEEP); rule A by the CPU successor")
declare -A ST=([none]="with its own BN statistics (no re-estimation)" \
               [target]="after full AdaBN, statistics from 1000 strided frames of the same target's TRAIN split in the eval-mode view (thinned like its val), no labels")
F=0
mode=$1; shift
row() {  # tag cfg job epoch stats note
  echo "=== item133 $1 (train job $3, epoch $4, stats $5, $2) ($(date '+%F %T')) ==="
  local C
  C=$(bash analysis/ckpt_of_job.sh "$3" "$4") || { echo "exit 2 (no checkpoint)"; F=$((F+1)); return; }
  echo "checkpoint $C"
  WANDB_NOTES="$H: $1 (train job $3, epoch $4), $6, ${ST[$5]}." \
    bash analysis/adabn_eval.sh "$2" "$C" "$5" 1.0 "$1" --extra_tag "$1" --eval_tag "$1" < /dev/null
  local s=$?; echo "exit $s"; [ $s -eq 0 ] || F=$((F+1))
}
if [ "$mode" = M ]; then
  part=$1
  rows=$(python3 analysis/make_item133_configs.py --rows "$part") || { echo "item133: no rows for part $part"; exit 2; }
  while read -r tag cfg job epoch stats; do
    [ -n "$tag" ] || continue
    row "$tag" "$cfg" "$job" "$epoch" "$stats" "M on ${TGT[$part]}; mirror = L - P paired by seed, readings fixed in T05 item 133"
  done <<< "$rows"
elif [ "$mode" = F ]; then
  for spec in "$@"; do
    IFS=: read -r cfg job tag <<< "$spec"
    row "$tag" "$cfg" "$job" 152 target "F, KITTI val moderate cropped to the camera field of view; lattice = L - P, density = O - C1 by seed"
  done
elif [ "$mode" = FE ]; then
  part=$1
  rows=$(python3 analysis/make_item133_configs.py --fe_rows "$part") || { echo "item133: no FE rows for part $part"; exit 2; }
  declare -A FEW=([M]="S'' = KITTI val thinned by L_K's own RANGE_KEEP, then cropped to the camera FOV (moderate, FOV filter); mirror = L - P" \
                  [B]="S' = KITTI val thinned to nuScenes' lattice by P_K's RING_THIN, then cropped to the camera FOV (moderate, FOV filter); reverse = P - L")
  while read -r tag cfg job epoch stats; do
    [ -n "$tag" ] || continue
    row "$tag" "$cfg" "$job" "$epoch" "$stats" "FE on ${FEW[$part]}, paired by seed, readings fixed in T05 item 133 FE"
  done <<< "$rows"
elif [ "$mode" = FRV ]; then
  part=$1; sel=${2:-all}; sjobs=${3:-}
  [[ $sel == all || ( ( $sel == only || $sel == skip ) && -n $sjobs ) ]] || { echo "item133 FRV: bad selection '$sel' '$sjobs'"; exit 2; }
  rows=$(python3 analysis/make_item133_configs.py --frv_rows "$part") || { echo "item133: no FRV rows for part $part"; exit 2; }
  declare -A FRVW=([A]="FR (KITTI trained and scored inside the camera FOV), full AdaBN; cost under AdaBN = O_A - X_A by seed, readings fixed in T05 item 133 FR" \
                   [D]="FR drop check (Appendix A): cropped O and the region row on cropped KITTI val cut the way the row trained (EVAL_OSENS2); R - O >= 2 drops the row at that seed" \
                   [P]="FRP, IV-D's pitch reliance of the cropped oracle: F's cropped O seed 666 on cropped KITTI val rotated by OSENS-2's evaluation-time pitch (crop first, then rotation; GT and predictions in the original frame); sensitive if pitched - unperturbed <= -2")
  while read -r tag cfg job epoch stats; do
    [ -n "$tag" ] || continue
    case $sel in
      only) [[ ",$sjobs," == *",$job,"* ]] || continue ;;
      skip) [[ ",$sjobs," == *",$job,"* ]] && continue ;;
    esac
    row "$tag" "$cfg" "$job" "$epoch" "$stats" "${FRVW[$part]}"
  done <<< "$rows"
else
  echo "unknown mode $mode" >&2; exit 2
fi
echo "=== item133 $mode done: $* failures $F ($(date '+%F %T')) ==="
[ $F -eq 0 ]
