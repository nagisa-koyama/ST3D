#!/usr/bin/env bash
# Item 131 D2 (experiments_md T05 item 131; ANALYSIS, target labels score): score every epoch of one
# self-training row with analysis/eval_checkpoint.sh on 1 GPU, then collect Car AP_R40 per epoch.
#
#   bash analysis/item131_d2_allepochs.sh <row> <cfg> <run_id[,run_id]> [<training log>[,<log>]]
#
# Writes /home/koyama/data/item131/d2/<row>/{plan.tsv,eNN.log,<row>.tsv,summary.txt}. An epoch whose
# log already holds a Car R40 block is skipped, so a rerun of the same command resumes. Like
# eval_checkpoint.sh it runs from the live checkout.
set -uo pipefail
ROW=${1:?row}; CFG=${2:?cfg}; RUNS=${3:?run ids}; INRUN=${4:-}
OUT=/home/koyama/data/item131/d2/$ROW
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
PY="singularity exec --bind /home/koyama/data:/home/koyama/data $SIF python3"
mkdir -p "$OUT"
cd /home/koyama/code/ST3D/tools || exit 2
echo "=== item131 D2 $ROW started $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-none}, code $(git rev-parse --short HEAD)"
$PY analysis/item131_d2_epochs.py plan --runs "$RUNS" > "$OUT/plan.tsv" || { echo "plan failed"; exit 2; }
while IFS=$'\t' read -r EP CKPT; do
  E2=$(printf %02d "$EP")
  LOG=$OUT/e$E2.log
  if [ -s "$LOG" ] && /usr/bin/grep -qF "Car AP_R40@0.70, 0.70, 0.70:" "$LOG"; then
    echo "epoch $EP: already scored"; continue
  fi
  echo "epoch $EP: $(date '+%T') $CKPT"
  bash analysis/eval_checkpoint.sh "$CFG" "$CKPT" "i131d2_e$E2" "i131d2_$ROW" > "$LOG" 2>&1 \
    || echo "epoch $EP: eval_checkpoint.sh exit $?"
done < "$OUT/plan.tsv"
$PY analysis/item131_d2_epochs.py collect --logdir "$OUT" --plan "$OUT/plan.tsv" --out "$OUT/$ROW.tsv" \
  --inrun "$INRUN" | tee "$OUT/summary.txt"
RC=${PIPESTATUS[0]}
echo "=== item131 D2 $ROW done $(date '+%F %T'), collect exit $RC"
exit "$RC"
