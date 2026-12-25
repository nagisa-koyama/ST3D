#!/usr/bin/env bash
# Item 159 (experiments_md 20261003_05 §5): the label-free cuts for a W->N start by item 51's pre-declared rules
# (scripts/_item51_cuts_n2k.sh is the N->K twin), 1 GPU, no W&B:
#   - Waymo VAL (interval 5, 7,998 frames, the full cloud: no beam drop, as D0 was scored without its up-sampling)
#                                                       -> rule B (source-val precision, all classes) -> SCORE_THRESH
#   - nuScenes TRAIN through the DTS row's target block (eval mode: no augmentation, no up-sampled points)
#                                                       -> rule A (background plateau upper half-maximum) -> NEG_THRESH
# No target label is read. A SCORE_THRESH below its NEG_THRESH is raised to it (plateau_neg_thresh.py step 6).
# Usage: bash scripts/_item159_cuts_w2n.sh <ckpt host path | job:<id>:<epoch>> <tag>.  Do not edit while a job runs it.
set -u
SPEC=${1:?ckpt or job:<id>:<epoch>}; TAG=${2:?tag}
cd /home/koyama/code/ST3D/tools
case "$SPEC" in
  job:*) J=$(echo "$SPEC" | cut -d: -f2); E=$(echo "$SPEC" | cut -d: -f3); CKPT=$(bash analysis/ckpt_of_job.sh "$J" "$E") || exit 2 ;;
  *) CKPT=$SPEC ;;
esac
[ -s "$CKPT" ] || { echo "no checkpoint $CKPT"; exit 2; }
echo "teacher $CKPT"
CKPT=${CKPT/#\/home\/koyama\/data\//\/storage\/}
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
OUT=/storage/pseudo_labels/item159_${TAG}
FAIL=0
gen() {  # cfg out
  singularity exec --nv --bind /home/koyama/data/:/storage "$SIF" \
    python $P/generate_pseudo_labels.py --cfg_file "$1" --teacher_ckpt "$CKPT" --out_dir "$2" --thresh 0.0001
  r=$?; echo "gen $2 exit $r"; [ $r -eq 0 ] || FAIL=1
}
gen cfgs/da-ieee-access/item159/centerpoint-dts-waymo2nuscenes.yaml ${OUT}_nuscenes_train
gen $P/cfgs/teacher_item159_on_waymo_val_int5.yaml ${OUT}_waymo_val_int5
[ $FAIL -eq 0 ] || exit 1
H=/home/koyama/data/pseudo_labels/item159_${TAG}_cuts; mkdir -p "$H"
echo "=== rule B: SCORE_THRESH (source-val precision, all classes) ==="
singularity exec --bind /home/koyama/data/:/storage "$SIF" python $P/source_precision_cut.py \
  ${OUT}_waymo_val_int5/ps_label_e0.pkl --dataset waymo --infos /home/koyama/code/ST3D/data/waymo/waymo_infos_val.pkl \
  --classes Car Pedestrian Cyclist > "$H/rule_b.txt" || exit 1
cat "$H/rule_b.txt"
echo "=== rule A: NEG_THRESH (background plateau, nuScenes train) ==="
singularity exec --bind /home/koyama/data/:/storage "$SIF" python $P/plateau_neg_thresh.py \
  ${OUT}_nuscenes_train/ps_label_e0.pkl > "$H/rule_a.txt" || exit 1
cat "$H/rule_a.txt"
echo "=== the cuts as the config carries them, and the first-pass counts per frame ==="
singularity exec --bind /home/koyama/data/:/storage "$SIF" python $P/apply_pseudo_label_cuts.py ${OUT}_nuscenes_train/ps_label_e0.pkl \
  --rule_b_log ${OUT}_cuts/rule_b.txt --rule_a_log ${OUT}_cuts/rule_a.txt --out ${OUT}_cuts/ps_label_e0_cut.pkl || exit 1
echo "=== done ==="
