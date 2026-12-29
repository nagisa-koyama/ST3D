#!/usr/bin/env bash
# experiments_md 20261003_05 §5 items 160b and 164: IA-SSD (x4 network) trainings, 1 GPU x 6 (global batch 6), each scored inside its own
# job by _item160b_164_evals.sh. ANALYSIS rows.
#   160b: W P / P64 P = Table 3's scan-pattern runs (38482 / 39299, 38612 / 39301) at their control's point budget;
#   164 : L64 P / L64 L = the scan-pattern run and its equal-density control on Lyft-64, both at 28,672 points.
# LONG GPU TRAINING: only with the experiments session's user's approval, quoted in APPROVAL (refused without it; a request relayed
# by another session is not one).
#   APPROVAL="<the user's words, date>" bash scripts/_item160b_164_launch.sh <W|P64|L64> <P|L> <666|667>    (from ST3D/tools)
#   DRY=1 prints the submission.   DEP=afterok:<job> (optional)
# Refuses a config with uncommitted changes or a pending budget, a 160b config that differs from its twin beyond the budget
# (item156_check.py pre), and a Lyft-64 row before its CPU checks (/home/koyama/data/item164/checks.ok).
# Records /home/koyama/data/item16{0,4}/jobs.tsv ("<target> <row> <seed> <job>"). Do not edit while a submission runs it.
set -eu
U="usage: _item160b_164_launch.sh <W|P64|L64> <P|L> <666|667>"
TGT=${1:?$U}; ROW=${2:?$U}; SEED=${3:?$U}
: "${APPROVAL:?not submitted: quote the approval of the user of the experiments session in APPROVAL}"
case $SEED in 666|667) ;; *) echo "$U" >&2; exit 1 ;; esac
cd /home/koyama/code/ST3D/tools
A=cfgs/da-ieee-access-analysis
CHK=
case $TGT$ROW in
  WP)   IT=160; CFG=$A/item160/iassd-x4-ringpattern-pb20480-waymo2nuscenes.yaml; CPU=10; MEM=150G; LIM=22:00:00; CHK=X4W
        WHAT="Table 3's Waymo scan-pattern run at its control's training budget (20,480 for 16,384), 7 epochs" ;;
  P64P) IT=160; CFG=$A/item160/iassd-x4-ringpattern-pb24576-pandaset2nuscenes.yaml; CPU=10; MEM=150G; LIM=24:00:00; CHK=X4P64
        WHAT="Table 3's Pandar64 scan-pattern run at its control's training budget (24,576 for 20,480), 115 epochs" ;;
  L64P) IT=164; CFG=$A/item164/iassd-x4-ringpattern-pb-lyft64.yaml; CPU=6; MEM=96G; LIM=10:00:00
        WHAT="scan-pattern run on Lyft-64 (nuScenes' lattice), training budget 28,672, 30 epochs" ;;
  L64L) IT=164; CFG=$A/item164/iassd-x4-latcount-pb-lyft64.yaml; CPU=6; MEM=96G; LIM=10:00:00
        WHAT="equal-density control on Lyft-64 (random, per-bin count of the scan-pattern run), training budget 28,672, 30 epochs" ;;
  *) echo "$U" >&2; exit 1 ;;
esac
[ "${DRY:-0}" = 1 ] || [ -z "$(git status --porcelain -- $CFG scripts/_item160b_164_evals.sh)" ] || { echo "uncommitted changes in $CFG or the scorer" >&2; exit 1; }
if /usr/bin/grep -q 'BUDGET PENDING' $CFG; then echo "$CFG: budget pending" >&2; exit 1; fi
if [ $IT = 164 ] && [ ! -e /home/koyama/data/item164/checks.ok ]; then echo "Lyft-64's CPU checks have not passed (_item164_cpu.sh checks)" >&2; exit 1; fi
if [ -n "$CHK" ]; then
  # captured and echoed: `tee /dev/stderr` would truncate a log file that stderr is redirected to
  PRE=$(singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
    /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 analysis/item156_check.py pre $CHK $SEED 2>&1 \
    | /usr/bin/grep -E "^$CHK s|only |order|->|Error" || true)
  echo "$PRE" >&2
  case $PRE in *'-> as declared') ;; *) echo "$CFG differs from its twin beyond the budget; not submitted" >&2; exit 1 ;; esac
fi
REC=/home/koyama/data/item$IT/jobs.tsv; mkdir -p "$(dirname $REC)"; touch $REC
if /usr/bin/grep -qE "^$TGT $ROW $SEED " $REC; then echo "$TGT $ROW $SEED already submitted: $(/usr/bin/grep -E "^$TGT $ROW $SEED " $REC)"; exit 0; fi
export WANDB_NOTES="Item $IT (T05 §5), ANALYSIS (target labels train and score): IA-SSD x4 network, $WHAT, seed $SEED, 1 GPU x 6. Approved by this session's user: $APPROVAL. Read as control - scan pattern by the manuscript's rule (mean >= 2 AP, one sign at both seeds)."
CMD=(scripts/submit.sh --partition=a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:1 --cpus-per-task=$CPU --mem=$MEM --time=$LIM
     ${DEP:+--dependency=$DEP --kill-on-invalid-dep=yes} --job-name=i$IT$TGT$ROW$SEED
     --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt
     --wrap="bash scripts/run_sourceonly_2gpu.sh $CFG 20261226_item$IT i${IT}_${TGT}_${ROW}_x4_s$SEED --seed $SEED; bash scripts/_item160b_164_evals.sh $TGT $ROW $SEED \$SLURM_JOB_ID")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
J=$("${CMD[@]}" | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "submission failed" >&2; exit 1; }
echo "$TGT $ROW $SEED $J" >> $REC
echo "item $IT: $TGT $ROW s$SEED submitted as $J"
