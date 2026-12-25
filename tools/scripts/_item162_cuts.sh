#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 162: cut passes and checks for W->L_40 pseudo-labelling from the lattice teacher 41865 (epoch 7,
# as trained), ONE GPU, then the CPU steps in the same allocation. Rules pre-declared (20261004_01 §5e; decision B), tools unchanged:
#   pass rule_a   Lyft-40 TRAIN through the student's target block (floor 0.0001)
#   pass rule_b   Waymo val, interval 5, through the teacher's own source block and lattice (RING_PATTERN.APPLY_AT_EVAL)
#   checks        frames of both passes, teacher load (analysis/item162.py checks)
#   rule B, rule A, step 6 and the predicted first pass; target dump on 20 Lyft-40 TRAIN frames; the student config candidate
# Output /home/koyama/data/item162/{cfgs,passes,cuts}. No W&B, no target label. Exit non-zero if any step fails.
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
H=/home/koyama/data/item162
S=/storage/item162
CK=/storage/wandb/run-20261222_141626-igu6sluc/files/ckpt/checkpoint_epoch_7.pth
BIND="--bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D"
RUN="singularity exec $BIND $SIF"
mkdir -p $H/cfgs $H/passes $H/cuts
FAIL=0
echo "=== item 162 cut passes: 41865 epoch 7 as trained; live HEAD $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
$RUN python analysis/item162.py passes --out_dir $H/cfgs || exit 2
for x in rule_a:rule_a_lyft40_train rule_b:rule_b_waymo_val; do
  n=${x%%:*}; c=${x#*:}
  singularity exec --nv $BIND $SIF python $P/generate_pseudo_labels.py --cfg_file $H/cfgs/$c.yaml --teacher_ckpt $CK \
    --out_dir $S/passes/$n --thresh 0.0001
  rc=$?; echo "pass $n exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
done
[ $FAIL -eq 0 ] || { echo "=== $FAIL pass(es) failed: no cuts ===" >&2; exit 1; }
echo "=== checks: frames and teacher load ==="
$RUN python analysis/item162.py checks --passes $H/passes | tee $H/cuts/checks.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== rule B: SCORE_THRESH (teacher as trained, Waymo val through the lattice) ==="
$RUN python $P/source_precision_cut.py $S/passes/rule_b/ps_label_e0.pkl --dataset waymo --classes Car Pedestrian Cyclist > $H/cuts/rule_b.txt
cat $H/cuts/rule_b.txt
/usr/bin/grep -q "^cuts: " $H/cuts/rule_b.txt || { echo "no cuts line from rule B" >&2; exit 1; }
echo "=== rule A: NEG_THRESH (background plateau, Lyft-40 TRAIN) ==="
$RUN python $P/plateau_neg_thresh.py $S/passes/rule_a/ps_label_e0.pkl | tee $H/cuts/rule_a.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== the cuts applied to the Lyft-40 TRAIN pass (step 6, predicted first pass) ==="
$RUN python $P/apply_pseudo_label_cuts.py $S/passes/rule_a/ps_label_e0.pkl --rule_b_log $S/cuts/rule_b.txt \
  --rule_a_log $S/cuts/rule_a.txt --out $S/cuts/ps_label_e0_cut.pkl | tee $H/cuts/apply.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== target dump, 20 Lyft-40 TRAIN frames, cut labels, the student's target block ==="
$RUN python analysis/target_dump.py $H/cfgs/rule_a_lyft40_train.yaml TAR 20 $S/cuts/ps_label_e0_cut.pkl 2>&1 \
  | /usr/bin/grep -v " is loaded" | tee $H/cuts/target_dump.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
/usr/bin/grep -q "ALL PASS" $H/cuts/target_dump.txt || { echo "the target dump did not pass" >&2; FAIL=$((FAIL + 1)); }
echo "=== student config candidate ==="
$RUN python analysis/item162.py student --apply_log $H/cuts/apply.txt --out $H/cuts/student_candidate.yaml \
  --jobs "Cut passes and checks: job ${SLURM_JOB_ID:-none} (scripts/_item162_cuts.sh); values in item 162." \
  || FAIL=$((FAIL + 1))
echo "=== item 162 cuts done: $FAIL step(s) failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
