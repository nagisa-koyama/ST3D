#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 126: the label-free cuts for ST3D++ started from 25743 under AdaBN, by the family's rules
# and unchanged code, for one pair (kitti | waymo). 1 GPU. No target label is read.
#   rule A (NEG_THRESH): the row's own labeller (its config: cfg.MODEL with MODEL_ADABN on the row's target TRAIN split) on the
#                        target TRAIN split at floor 0.0001, then plateau_neg_thresh.py;
#   rule B (SCORE_THRESH): the same adapted network (gen_adapted_teacher_pass.py --stats_cfg <row cfg>) on nuScenes val, 1
#                        sweep, then source_precision_cut.py;
#   then apply_pseudo_label_cuts.py (step 6: a SCORE below its NEG is raised) with the predicted pass-0 counts.
# Output /home/koyama/data/pseudo_labels/item126_<pair>_*. Usage: bash scripts/_item126_cuts_20261213.sh <kitti|waymo>
# Do not edit while a job runs it.
set -u
PAIR=${1:?kitti or waymo}
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access/item51/centerpoint-st3dpp-adabnstart-nuscenes2${PAIR}.yaml
CKPT=$(bash analysis/ckpt_of_job.sh 25743 20) || exit 2
CKPT=${CKPT/#\/home\/koyama\/data\//\/storage\/}
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --nv --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
P=analysis/pseudo_label_threshold
OUT=/storage/pseudo_labels/item126_${PAIR}
HOUT=${OUT/#\/storage\//\/home\/koyama\/data\/}
echo "=== item126 cuts $PAIR on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), start $CKPT ($(date '+%F %T'))"
$RUN python $P/generate_pseudo_labels.py --cfg_file $CFG --teacher_ckpt $CKPT --out_dir ${OUT}_target_train --thresh 0.0001 \
  || { echo "rule A pass failed"; exit 3; }
$RUN python $P/gen_adapted_teacher_pass.py --cfg_file $P/cfgs/teacher_25743_on_nuscenes_val_1sweep.yaml --stats_cfg $CFG \
  --teacher_ckpt $CKPT --out_dir ${OUT}_nuscenes_val_1sweep || { echo "rule B pass failed"; exit 4; }
$RUN python $P/source_precision_cut.py ${OUT}_nuscenes_val_1sweep/ps_label_e0.pkl --classes Car Pedestrian Cyclist \
  > ${HOUT}_ruleB.txt 2>&1 || { tail -3 ${HOUT}_ruleB.txt; exit 5; }
$RUN python $P/plateau_neg_thresh.py ${OUT}_target_train/ps_label_e0.pkl > ${HOUT}_ruleA.txt 2>&1 || { tail -3 ${HOUT}_ruleA.txt; exit 6; }
$RUN python $P/apply_pseudo_label_cuts.py ${OUT}_target_train/ps_label_e0.pkl --rule_b_log ${HOUT}_ruleB.txt \
  --rule_a_log ${HOUT}_ruleA.txt --out ${OUT}_cut.pkl > ${HOUT}_apply.txt 2>&1 || { tail -3 ${HOUT}_apply.txt; exit 7; }
tail -3 ${HOUT}_ruleB.txt; tail -3 ${HOUT}_ruleA.txt; cat ${HOUT}_apply.txt
echo "=== item126 cuts $PAIR done ($(date '+%F %T'))"
