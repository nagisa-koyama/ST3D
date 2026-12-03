#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 94: cut rules, application and checks for L->N's retrained method row, CPU part, after
# scripts/_item94_cuts_20261203.sh:
#   1. rule B (SCORE_THRESH): source_precision_cut.py on the ADAPTED teacher's Lyft val pass (used); the same on the
#      teacher-as-trained pass (printed beside, never used)
#   2. rule A (NEG_THRESH): plateau_neg_thresh.py on the adapted teacher's nuScenes TRAIN pass
#   3. the cuts applied to that pass (rule A step 6 included): the config lines and the first-pass counts per frame the
#      rows should log (the gate at row start: within 3 % relative, as the R-route's check 8)
#   4. target dump, 20 nuScenes TRAIN frames with the cut labels, through 27594's config (checklist rule 4)
#   5. teacher load (no "Not updated" line) and the [adabn] lines: nuScenes TRAIN statistics in both adapted passes, none
#      in the as-trained pass
#   6. for the record, not a gate: the regenerated nuScenes TRAIN pass against 27594's and 28304's first-pass files at 0.1
# Output /home/koyama/data/pseudo_labels/item94_l2n_cuts/. Do not edit while a job runs it.
#   bash scripts/_item94_cut_checks_20261203.sh          (a Slurm CPU job, from ST3D/tools)
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
ROW=cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-lyft2nuscenes.yaml
H=/home/koyama/data/pseudo_labels/item94_l2n
S=/storage/pseudo_labels/item94_l2n
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p ${H}_cuts
FAIL=0
echo "=== item 94 cut checks; live HEAD $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
echo "=== 1. rule B: SCORE_THRESH (the ADAPTED teacher's precision on Lyft val) ==="
$RUN python $P/source_precision_cut.py ${S}_lyft_val_adabn/ps_label_e0.pkl --dataset lyft --classes Car Pedestrian Cyclist \
  > ${H}_cuts/rule_b.txt
cat ${H}_cuts/rule_b.txt
/usr/bin/grep -q "^cuts: " ${H}_cuts/rule_b.txt || { echo "no cuts line from rule B" >&2; exit 1; }
echo "--- beside, never used: the teacher as trained (source statistics) on Lyft val ---"
$RUN python $P/source_precision_cut.py ${S}_lyft_val_astrained/ps_label_e0.pkl --dataset lyft \
  --classes Car Pedestrian Cyclist > ${H}_cuts/rule_b_astrained_beside.txt
cat ${H}_cuts/rule_b_astrained_beside.txt
echo "=== 2. rule A: NEG_THRESH (background plateau, adapted teacher on nuScenes train) ==="
$RUN python $P/plateau_neg_thresh.py ${S}_nuscenes_train_adabn/ps_label_e0.pkl | tee ${H}_cuts/rule_a.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== 3. cuts applied to the nuScenes TRAIN pass ==="
$RUN python $P/apply_pseudo_label_cuts.py ${S}_nuscenes_train_adabn/ps_label_e0.pkl --rule_b_log ${S}_cuts/rule_b.txt \
  --rule_a_log ${S}_cuts/rule_a.txt --out ${S}_cuts/ps_label_e0_cut.pkl | tee ${H}_cuts/apply.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== 4. target dump, 20 nuScenes TRAIN frames, cut labels, $ROW ==="
$RUN python analysis/target_dump.py $ROW TAR 20 ${S}_cuts/ps_label_e0_cut.pkl 2>&1 | /usr/bin/grep -v " is loaded" \
  | tee ${H}_cuts/target_dump.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== 5. teacher load and AdaBN in every pass ==="
for d in ${H}_nuscenes_train_adabn ${H}_lyft_val_adabn ${H}_lyft_val_astrained; do
  l=$d/generate.log
  [ -f $l ] || { echo "$d: no log"; continue; }
  echo "$d: $(/usr/bin/grep -c 'Not updated' $l) 'Not updated' lines; $(/usr/bin/grep -o '==> Done (loaded [0-9/]*)' $l | head -1)"
  echo "  [adabn] lines: $(/usr/bin/grep -c '\[adabn\]' $l)"
  /usr/bin/grep -h "\[adabn\] statistics from\|\[adabn\] teacher .*re-estimated\|BN statistics:\|wrote .*ps_label_e0.pkl" $l
done | tee ${H}_cuts/teacher_load.txt
echo "=== 6. for the record: the regenerated pass against 27594's and 28304's first-pass files (boxes >= 0.1) ==="
for r in run-20261007_073442-lubwlxht run-20261013_133243-5zr5wu33; do
  echo "--- $r"
  $RUN python $P/compare_ps_files.py ${S}_nuscenes_train_adabn/ps_label_e0.pkl /storage/wandb/$r/files/ps_label/ps_label_e0.pkl 0.1
done 2>&1 | tee ${H}_cuts/against_27594_28304.txt
echo "=== item 94 cut checks done: $FAIL step(s) failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
