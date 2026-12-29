#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 149: cut passes and checks for L->N pseudo-labelling from the lattice teacher 39988 (epoch
# 30, as trained), ONE GPU, then the CPU steps in the same allocation. Rules pre-declared (20261004_01 §5e; decision B), tools
# unchanged:
#   pass rule_a          nuScenes TRAIN through the student's target block (floor 0.0001)
#   pass rule_b_lyft40   Lyft-40 val and Lyft-64 val through the teacher's own platform blocks and its lattice
#   pass rule_b_lyft64   (RING_PATTERN.APPLY_AT_EVAL, the val caches of scripts/_item149_valcaches_20261222.sh)
#   checks               frames of every pass, teacher load (analysis/item149.py checks)
#   rule B, rule A, step 6 and the predicted first pass (source_precision_cut.py with both platforms merged,
#   plateau_neg_thresh.py, apply_pseudo_label_cuts.py); target dump on 20 nuScenes TRAIN frames; the student config candidate
# Output /home/koyama/data/item149/{cfgs,passes,cuts}. No W&B. Exit non-zero if any step fails. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
H=/home/koyama/data/item149
S=/storage/item149
CK=/storage/wandb/run-20261213_223427-itfkc9od/files/ckpt/checkpoint_epoch_30.pth
V40=/home/koyama/data/lyft_rings/v2_40beam_val
V64=/home/koyama/data/lyft_rings/v2_64beam_val
BIND="--bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D"
mkdir -p $H/cfgs $H/passes $H/cuts
FAIL=0
echo "=== item 149 cut passes: 39988 epoch 30 as trained; live HEAD $(git rev-parse --short HEAD) on $(hostname) ($(date '+%F %T')) ==="
singularity exec $BIND $SIF python analysis/item149.py passes --val40 $V40 --val64 $V64 --out_dir $H/cfgs || exit 2
for x in rule_a:rule_a_nuscenes_train rule_b_lyft40:rule_b_lyft40_val rule_b_lyft64:rule_b_lyft64_val; do
  n=${x%%:*}; c=${x#*:}
  singularity exec --nv $BIND $SIF python $P/generate_pseudo_labels.py --cfg_file $H/cfgs/$c.yaml --teacher_ckpt $CK \
    --out_dir $S/passes/$n --thresh 0.0001
  rc=$?; echo "pass $n exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
done
[ $FAIL -eq 0 ] || { echo "=== $FAIL pass(es) failed: no cuts ===" >&2; exit 1; }
RUN="singularity exec $BIND $SIF"
echo "=== checks: frames and teacher load ==="
$RUN python analysis/item149.py checks --passes $H/passes --val40 $V40 --val64 $V64 | tee $H/cuts/checks.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== rule B: SCORE_THRESH (teacher as trained, Lyft val through the lattice, both platforms) ==="
$RUN python $P/source_precision_cut.py $S/passes/rule_b_lyft40/ps_label_e0.pkl --extra_ps $S/passes/rule_b_lyft64/ps_label_e0.pkl \
  --dataset lyft --classes Car Pedestrian Cyclist > $H/cuts/rule_b.txt
cat $H/cuts/rule_b.txt
/usr/bin/grep -q "^cuts: " $H/cuts/rule_b.txt || { echo "no cuts line from rule B" >&2; exit 1; }
echo "=== rule A: NEG_THRESH (background plateau, nuScenes TRAIN) ==="
$RUN python $P/plateau_neg_thresh.py $S/passes/rule_a/ps_label_e0.pkl | tee $H/cuts/rule_a.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== the cuts applied to the nuScenes TRAIN pass (step 6, predicted first pass) ==="
$RUN python $P/apply_pseudo_label_cuts.py $S/passes/rule_a/ps_label_e0.pkl --rule_b_log $S/cuts/rule_b.txt \
  --rule_a_log $S/cuts/rule_a.txt --out $S/cuts/ps_label_e0_cut.pkl | tee $H/cuts/apply.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== target dump, 20 nuScenes TRAIN frames, cut labels, the student's target block ==="
$RUN python analysis/target_dump.py $H/cfgs/rule_a_nuscenes_train.yaml TAR 20 $S/cuts/ps_label_e0_cut.pkl 2>&1 \
  | /usr/bin/grep -v " is loaded" | tee $H/cuts/target_dump.txt
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=$((FAIL + 1))
echo "=== student config candidate ==="
$RUN python analysis/item149.py student --apply_log $H/cuts/apply.txt --out $H/cuts/student_candidate.yaml \
  --jobs "Cut passes and checks: job ${SLURM_JOB_ID:-none} (scripts/_item149_cuts_20261222.sh); values in item 149." \
  || FAIL=$((FAIL + 1))
echo "=== item 149 cuts done: $FAIL step(s) failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
