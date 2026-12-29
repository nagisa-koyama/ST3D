#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 105 (N->K at the rule's depths 22 / 17): the cuts of the teacher 29354 (A4 stage 1, W&B
# dladrdz3) for the N->K student, by the pre-declared rules (20261004_01 §5e, decision B), with the tools unchanged.
#   gpu  the teacher AS TRAINED (no AdaBN) on KITTI TRAIN through the student config's own target block, score floor 0.0001,
#        no W&B (generate_pseudo_labels.py overrides the config's cut lines with the floor)
#   cpu  after gpu (a Slurm CPU job, afterok):
#        1. rule B (SCORE_THRESH): REUSED from job 29375 (the same teacher on nuScenes val, n008 at 22 sweeps + n015 at 17;
#           /home/koyama/data/pseudo_labels/a4procdepth_ep20_ruleB.txt); rule B does not depend on the target
#        2. rule A (NEG_THRESH): plateau_neg_thresh.py on the KITTI TRAIN pass
#        3. step 6 (a SCORE below its NEG raised to it): a4_final_cuts.py -> cuts JSON and the two config lines
#        4. the cuts applied to the pass as the row's first pass will (apply_pseudo_label_cuts.py): expected pos_ps_box / ign_ps_box
#        5. target dump, 20 KITTI TRAIN frames with the cut labels, through the student config (checklist rule 4): positives per
#           class = heatmap peaks, ignore band (negative labels) with weight-0 footprint
#        6. the pass loaded every teacher parameter (no "Not updated" line)
# Output /home/koyama/data/pseudo_labels/item105_29354ep20_*. Do not edit while a job runs it.
#   bash scripts/_item105_cuts_20261207.sh gpu          (inside a 1-GPU allocation, from ST3D/tools)
#   bash scripts/_item105_cuts_20261207.sh cpu          (a Slurm CPU job, from ST3D/tools)
set -u
M=${1:?usage: _item105_cuts_20261207.sh <gpu|cpu>}
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
ST=cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2kitti.yaml
BIND="--bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D"
OUT=/storage/pseudo_labels/item105_29354ep20
H=/home/koyama/data/pseudo_labels/item105_29354ep20
RULEB=/storage/pseudo_labels/a4procdepth_ep20_ruleB.txt
echo "=== item 105 cuts ($M); live HEAD $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
case $M in
  gpu)
    CK=$(bash analysis/ckpt_of_job.sh 29354 20) || { echo "no epoch-20 checkpoint for job 29354" >&2; exit 2; }
    echo "teacher: $CK"
    CK=${CK/\/home\/koyama\/data/\/storage}
    singularity exec --nv $BIND "$SIF" python $P/generate_pseudo_labels.py --cfg_file $ST --teacher_ckpt "$CK" \
      --out_dir ${OUT}_kitti_train --thresh 0.0001
    rc=$?; echo "gen ${OUT}_kitti_train exit $rc ($(date '+%T'))"
    exit $rc;;
  cpu)
    RUN="singularity exec $BIND $SIF"
    FAIL=0
    mkdir -p ${H}_cuts
    echo "=== 1. rule B (SCORE_THRESH), reused from job 29375 ==="
    cp /home/koyama/data/pseudo_labels/a4procdepth_ep20_ruleB.txt ${H}_cuts/rule_b_from_29375.txt
    cat ${H}_cuts/rule_b_from_29375.txt
    echo "=== 2. rule A (NEG_THRESH): background plateau, KITTI train ==="
    $RUN python $P/plateau_neg_thresh.py ${OUT}_kitti_train/ps_label_e0.pkl | tee ${H}_cuts/rule_a.txt
    [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
    echo "=== 3. final cuts (rule A step 6) ==="
    $RUN python3 analysis/a4_final_cuts.py $RULEB ${OUT}_cuts/rule_a.txt ${OUT}_cuts/cuts.json | tee ${H}_cuts/final.txt
    [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
    echo "=== 4. cuts applied to the KITTI train pass (the row's first pass) ==="
    $RUN python $P/apply_pseudo_label_cuts.py ${OUT}_kitti_train/ps_label_e0.pkl --rule_b_log $RULEB \
      --rule_a_log ${OUT}_cuts/rule_a.txt --out ${OUT}_cuts/ps_label_e0_cut.pkl | tee ${H}_cuts/apply.txt
    [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
    echo "=== 5. target dump, 20 KITTI train frames, cut labels, $ST ==="
    $RUN python analysis/target_dump.py $ST TAR 20 ${OUT}_cuts/ps_label_e0_cut.pkl 2>&1 | /usr/bin/grep -v " is loaded" \
      | tee ${H}_cuts/target_dump.txt
    [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
    echo "=== 6. teacher load in the pass ==="
    l=${H}_kitti_train/generate.log
    echo "$l: $(/usr/bin/grep -c 'Not updated' $l) 'Not updated' lines; $(/usr/bin/grep -o '==> Done (loaded [0-9/]*)' $l | head -1)" \
      | tee ${H}_cuts/teacher_load.txt
    /usr/bin/grep -h "thresholds overridden\|wrote .*ps_label_e0.pkl" $l | tee -a ${H}_cuts/teacher_load.txt
    /usr/bin/grep -q "Done (loaded 237/237)" $l || FAIL=$((FAIL + 1))
    echo "=== item 105 cuts cpu done: $FAIL step(s) failed ($(date '+%F %T')) ==="
    [ $FAIL -eq 0 ];;
  *) echo "unknown mode $M" >&2; exit 1;;
esac
