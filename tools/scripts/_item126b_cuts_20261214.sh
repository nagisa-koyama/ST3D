#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 126b: the N->K cuts with rule B measured on 25743 AS TRAINED. CPU only, no target label.
#   1. source_precision_cut.py (current code) on job 28641's pass of 25743 epoch 20 on nuScenes val, 1 sweep; it must give
#      Car 0.2, Pedestrian 0.33, Cyclist 0.41 (28641's record), else exit 3;
#   2. apply_pseudo_label_cuts.py on item 126's KITTI TRAIN pass (cut job 39984, the row's adapted labeller at floor 0.0001)
#      with that rule-B output and 39984's rule-A output: config line, predicted pass-0 counts, and the pass-0 check's
#      reference file.
# Outputs /home/koyama/data/pseudo_labels/item126b_kitti_*. Usage: bash scripts/_item126b_cuts_20261214.sh
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
P=analysis/pseudo_label_threshold
H=/home/koyama/data/pseudo_labels
S=/storage/pseudo_labels
for f in ${H}/item126b_kitti_ruleB_astrained.txt ${H}/item126b_kitti_apply.txt ${H}/item126b_kitti_cut.pkl; do
  [ -e $f ] && { echo "$f exists" >&2; exit 1; }
done
echo "=== item126b cuts on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD) ($(date '+%F %T'))"
$RUN python $P/source_precision_cut.py $S/genuine_st3d_25743_nuscenes_val_1sweep/ps_label_e0.pkl --classes Car Pedestrian Cyclist \
  > ${H}/item126b_kitti_ruleB_astrained.txt 2>&1 || { tail -3 ${H}/item126b_kitti_ruleB_astrained.txt; exit 2; }
tail -8 ${H}/item126b_kitti_ruleB_astrained.txt
got=$(/usr/bin/grep '^cuts:' ${H}/item126b_kitti_ruleB_astrained.txt | tail -1)
want="cuts: {'Car': 0.2, 'Pedestrian': 0.33, 'Cyclist': 0.41}"
[ "$got" = "$want" ] || { echo "rule B differs from 28641's record: '$got' against '$want'" >&2; exit 3; }
echo "rule B equals 28641's record"
$RUN python $P/apply_pseudo_label_cuts.py $S/item126_kitti_target_train/ps_label_e0.pkl \
  --rule_b_log ${H}/item126b_kitti_ruleB_astrained.txt --rule_a_log ${H}/item126_kitti_ruleA.txt \
  --out $S/item126b_kitti_cut.pkl > ${H}/item126b_kitti_apply.txt 2>&1 || { tail -3 ${H}/item126b_kitti_apply.txt; exit 4; }
cat ${H}/item126b_kitti_apply.txt
echo "=== item126b cuts done ($(date '+%F %T'))"
