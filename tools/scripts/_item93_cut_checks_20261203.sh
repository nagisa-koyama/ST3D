#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93: cut rules, application and checks of one LN teacher, CPU part, after
# scripts/_item93_cuts_20261203.sh (its GPU job id is the second argument, for the swap lines in its log).
#   1. rule B (SCORE_THRESH): source_precision_cut.py on the source-val pass (P_s->N: rule_b_pandaset_val.py's own output)
#   2. rule A (NEG_THRESH): plateau_neg_thresh.py on each target TRAIN pass
#   3. the cuts applied to each target TRAIN pass (rule A step 6 included): the config lines and first-pass label counts
#   4. target dump, 20 target TRAIN frames with the cut labels, through the student config (checklist rule 4)
#   5. check 4 of the design: every pass loaded the teacher (no "Not updated" line) and logged 34 BatchNorm layers replaced
# Output /home/koyama/data/pseudo_labels/item93_<teacher>_cuts/. Do not edit while a job runs it.
#   bash scripts/_item93_cut_checks_20261203.sh <l2n|tacc|w2n|p2n> <GPU cut-pass job>        (a Slurm CPU job, from ST3D/tools)
set -u
W=${1:?usage: _item93_cut_checks_20261203.sh <l2n|tacc|w2n|p2n> <GPU job>}; G=${2:?GPU job}
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
C=cfgs/da-ieee-access-analysis/item93
H=/home/koyama/data/pseudo_labels/item93_$W
S=/storage/pseudo_labels/item93_$W
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p ${H}_cuts
echo "=== item 93 cut checks $W (GPU job $G); live HEAD $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
echo "=== 1. rule B: SCORE_THRESH (the teacher's precision on its labelled SOURCE val, through its stage 1) ==="
case $W in
  l2n)  $RUN python $P/source_precision_cut.py ${S}_lyft_val/ps_label_e0.pkl --dataset lyft --classes Car Pedestrian Cyclist;;
  tacc) $RUN python $P/source_precision_cut.py ${S}_nuscenes_val_n008_15sweeps/ps_label_e0.pkl \
          --extra_ps ${S}_nuscenes_val_n015_10sweeps/ps_label_e0.pkl --classes Car Pedestrian Cyclist;;
  w2n)  $RUN bash -c "cd $P && python source_precision_cut.py ${S}_waymo_val_int5_ringpattern/ps_label_e0.pkl \
          --dataset waymo --infos /home/koyama/code/ST3D/data/waymo/waymo_infos_val.pkl --classes Car Pedestrian Cyclist";;
  p2n)  cat ${H}_pandaset_val_ringpattern/rule_b.txt;;
  *) echo "unknown teacher $W" >&2; exit 1;;
esac > ${H}_cuts/rule_b.txt
cat ${H}_cuts/rule_b.txt
/usr/bin/grep -q "^cuts: " ${H}_cuts/rule_b.txt || { echo "no cuts line from rule B" >&2; exit 1; }
case $W in   # target name, target pass, student config
  l2n)  T="n2n:nuscenes_train:$C/centerpoint-item93-s-st3d-lyft2nuscenes.yaml";;
  tacc) T="n2k:kitti_train:$C/centerpoint-item93-s-accum-st3d-nuscenes2kitti.yaml n2w:waymo_train:$C/centerpoint-item93-s-accum-st3d-nuscenes2waymo.yaml";;
  w2n)  T="n2n:nuscenes_train:$C/centerpoint-item93-s-ringpattern-st3d-waymo2nuscenes.yaml";;
  p2n)  T="n2n:nuscenes_train:$C/centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml";;
esac
FAIL=0
for t in $T; do
  n=${t%%:*}; r=${t#*:}; pass=${r%%:*}; cfg=${r#*:}
  echo "=== 2. rule A: NEG_THRESH (background plateau, $pass) ==="
  $RUN python $P/plateau_neg_thresh.py ${S}_$pass/ps_label_e0.pkl | tee ${H}_cuts/rule_a_$n.txt
  echo "=== 3. cuts applied to the $pass pass ==="
  $RUN python $P/apply_pseudo_label_cuts.py ${S}_$pass/ps_label_e0.pkl --rule_b_log ${S}_cuts/rule_b.txt \
    --rule_a_log ${S}_cuts/rule_a_$n.txt --out ${S}_cuts/ps_label_e0_cut_$n.pkl | tee ${H}_cuts/apply_$n.txt
  [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
  echo "=== 4. target dump, 20 $pass frames, cut labels, $cfg ==="
  $RUN python analysis/target_dump.py $cfg TAR 20 ${S}_cuts/ps_label_e0_cut_$n.pkl 2>&1 | /usr/bin/grep -v " is loaded" \
    | tee ${H}_cuts/target_dump_$n.txt
  [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
done
echo "=== 5. teacher load and the LayerNorm swap in every pass ==="
{
  for d in ${H}_*/; do
    d=${d%/}; [ "$d" = "${H}_cuts" ] && continue
    l=$d/generate.log; [ -f $l ] || l=$d/rule_b.log
    [ -f $l ] || { echo "$d: no log"; continue; }
    echo "$d: $(/usr/bin/grep -c 'Not updated' $l) 'Not updated' lines; $(/usr/bin/grep -o '==> Done (loaded [0-9/]*)' $l | head -1)"
    /usr/bin/grep -h "wrote .*ps_label_e0.pkl\|pre-check\|wrote .* frames" $l
  done
  echo "GPU job $G: $(cat logs/output_${G}_*.txt logs/error_${G}_*.txt 2>/dev/null | tr '\r' '\n' | /usr/bin/grep -c 'BatchNorm layers replaced') swap lines:"
  cat logs/output_${G}_*.txt logs/error_${G}_*.txt 2>/dev/null | tr '\r' '\n' | /usr/bin/grep "norm_swap" | sort | uniq -c
} | tee ${H}_cuts/teacher_load.txt
echo "=== item 93 cut checks $W done: $FAIL step(s) failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
