#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93, P_s->N SEED 667: cut rules, application and checks of the seed-667 LN teacher, CPU
# part, after scripts/_item93_p2n_s667_cuts_20261207.sh (its GPU job id is the argument, for the swap lines in its log).
# A copy of the p2n branch of scripts/_item93_cut_checks_20261203.sh (seed 666: job 38289) with ONLY the directories changed
# (item93_s667_p2n_*):
#   1. rule B (SCORE_THRESH): rule_b_pandaset_val.py's own output of the GPU job
#   2. rule A (NEG_THRESH): plateau_neg_thresh.py on the nuScenes TRAIN pass
#   3. the cuts applied to that pass (rule A step 6 included): the config lines and first-pass label counts
#   4. target dump, 20 nuScenes TRAIN frames with the cut labels, through the P_s->N student config's target block
#      (checklist rule 4; target_dump.py reads DATA_CONFIG_TAR and the head geometry, not the SELF_TRAIN cut lines)
#   5. check 4 of the design: every pass loaded the teacher (no "Not updated" line) and logged 34 BatchNorm layers replaced
# Output /home/koyama/data/pseudo_labels/item93_s667_p2n_cuts/; its apply_n2n.txt "config lines:" line is what
# analysis/item93_p2n_s667_student_cfg.py writes into the seed-667 student config. Do not edit while a job runs it.
#   bash scripts/_item93_p2n_s667_cut_checks_20261207.sh <GPU cut-pass job>        (a Slurm CPU job, from ST3D/tools)
set -u
G=${1:?usage: _item93_p2n_s667_cut_checks_20261207.sh <GPU job>}
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
C=cfgs/da-ieee-access-analysis/item93
H=/home/koyama/data/pseudo_labels/item93_s667_p2n
S=/storage/pseudo_labels/item93_s667_p2n
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
mkdir -p ${H}_cuts
echo "=== item 93 cut checks p2n SEED 667 (GPU job $G); live HEAD $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
echo "=== 1. rule B: SCORE_THRESH (the teacher's precision on its labelled SOURCE val, through its stage 1) ==="
cat ${H}_pandaset_val_ringpattern/rule_b.txt > ${H}_cuts/rule_b.txt
cat ${H}_cuts/rule_b.txt
/usr/bin/grep -q "^cuts: " ${H}_cuts/rule_b.txt || { echo "no cuts line from rule B" >&2; exit 1; }
n=n2n; pass=nuscenes_train; cfg=$C/centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml
FAIL=0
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
echo "=== item 93 cut checks p2n SEED 667 done: $FAIL step(s) failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
