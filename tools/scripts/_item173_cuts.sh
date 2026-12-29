#!/usr/bin/env bash
# Item 173 (experiments_md 20261003_05 §5), row 3's label-free cuts from row 2's detector, 1 GPU, no W&B (the N->K twin of
# _item168_cuts.sh; rule B per platform as _a4_stage2_cuts.sh):
#   - nuScenes VAL per platform at the teacher's training depth (n008 at 22 frames, n015 at 17), its training input
#                                                       -> rule B (source-val precision >= 0.50) -> SCORE_THRESH
#   - KITTI TRAIN through row 3's target block           -> rule A (background plateau upper half-maximum) -> NEG_THRESH
# then writes /home/koyama/data/item173/cuts_<tag>/pl.yaml, the config row 3 trains with. No target label is read.
# Usage: bash scripts/_item173_cuts.sh <ckpt host path | job:<id>:<epoch>> <tag>.  Do not edit while a job runs it.
set -u
SPEC=${1:?ckpt or job:<id>:<epoch>}; TAG=${2:?tag}
cd /home/koyama/code/ST3D/tools
case "$SPEC" in
  job:*) J=$(echo "$SPEC" | cut -d: -f2); E=$(echo "$SPEC" | cut -d: -f3); CKPT=$(bash analysis/ckpt_of_job.sh "$J" "$E") || exit 2 ;;
  *) CKPT=$SPEC ;;
esac
[ -s "$CKPT" ] || { echo "no checkpoint $CKPT"; exit 2; }
echo "teacher $CKPT"
C=${CKPT/#\/home\/koyama\/data\//\/storage\/}
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
PL=cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe-accum-pl-nuscenes2kitti.yaml
OUT=/storage/item173/cuts_$TAG; H=/home/koyama/data/item173/cuts_$TAG
[ -e "$H/pl.yaml" ] && { echo "$H/pl.yaml exists already: these cuts were computed before"; exit 1; }
mkdir -p "$H"
run() { singularity exec --nv --bind /home/koyama/data/:/storage "$SIF" python "$@"; }
gen() { run $P/generate_pseudo_labels.py --cfg_file "$1" --teacher_ckpt "$C" --out_dir "$2" --thresh 0.0001 || { echo "gen $2 failed"; exit 1; }; }
gen $P/cfgs/teacher_item173_on_nuscenes_val_n008_22sweeps.yaml $OUT/nuscenes_val_n008
gen $P/cfgs/teacher_item173_on_nuscenes_val_n015_17sweeps.yaml $OUT/nuscenes_val_n015
gen $PL $OUT/kitti_train
echo "=== rule B: SCORE_THRESH (source-val precision, Car) ==="
run $P/source_precision_cut.py $OUT/nuscenes_val_n008/ps_label_e0.pkl --extra_ps $OUT/nuscenes_val_n015/ps_label_e0.pkl --classes Car \
  > "$H/rule_b.txt" || exit 1
cat "$H/rule_b.txt"
echo "=== rule A: NEG_THRESH (background plateau, KITTI train) ==="
run $P/plateau_neg_thresh.py $OUT/kitti_train/ps_label_e0.pkl --classes Car > "$H/rule_a.txt" || exit 1
cat "$H/rule_a.txt"
echo "=== the config of row 3 ==="
run analysis/item168_write_cuts.py --ps $OUT/kitti_train/ps_label_e0.pkl --rule_b "$OUT/rule_b.txt" --rule_a "$OUT/rule_a.txt" \
  --base $PL --out "$OUT/pl.yaml" --item 173 --origin "cuts of $CKPT, job ${SLURM_JOB_ID:-none}" || exit 1
cat "$H/pl.yaml"
echo "=== done ==="
