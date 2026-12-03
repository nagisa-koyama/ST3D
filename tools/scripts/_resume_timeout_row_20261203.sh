#!/usr/bin/env bash
# Resume a training row that hit, or will hit, its Slurm TimeLimit. Standing rule (memory index): a row that hits its limit is
# RESUMED, not retrained; precedents 32630 and scripts/_item49b_resume_20261122.sh. Run it as the batch script of a job chained
# afterany:<row job>, or at once for a row that has already timed out:
#   bash scripts/_resume_timeout_row_20261203.sh <row job> <final epoch> <cfg> <extra tag> <run name> [the row's train.py args]
# The row's own train.py arguments (--seed, --pretrained_model, ..., a trailing --set) follow; --ckpt <last checkpoint> goes in
# before them, because --set must stay last. train.py --ckpt restores model, optimizer, epoch and iteration, so OneCycle goes
# on where it stopped; only the augmentation draws differ from an uninterrupted run.
# If the row saved its final epoch, nothing is trained and it exits 0: a successor then reads the row itself
# (analysis/ckpt_of_job.sh <row job> <final epoch> succeeds for the row, not for this job).
# A last checkpoint smaller than the one before (cut while being written) is skipped for the one before.
# DRY=1 prints the command only. Do not edit while a job runs it.
set -eu
cd /home/koyama/code/ST3D/tools
J=${1:?row job}; EP=${2:?final epoch}; CFG=${3:?cfg}; TAG=${4:?extra tag}; NAME=${5:?run name}; shift 5
[ -f "$CFG" ] || { echo "resume of $J: missing $CFG" >&2; exit 2; }
if bash analysis/ckpt_of_job.sh "$J" "$EP" >/dev/null 2>&1; then
  echo "resume of $J: checkpoint_epoch_$EP exists; nothing to resume"
  exit 0
fi
FIRST=$(bash analysis/ckpt_of_job.sh "$J" 1)        # exits 2 if the row never saved an epoch
mapfile -t CK < <(ls "$(dirname "$FIRST")"/checkpoint_epoch_*.pth | sort -V | tail -n 2)
LAST=${CK[-1]}
if [ ${#CK[@]} -eq 2 ] && [ "$(stat -c %s "$LAST")" -lt "$(stat -c %s "${CK[0]}")" ]; then
  echo "resume of $J: $(basename "$LAST") is smaller than $(basename "${CK[0]}"); using the earlier one"
  LAST=${CK[0]}
fi
echo "resume of $J: stopped after $(basename "$LAST"); resuming to epoch $EP ($(date '+%F %T'), job ${SLURM_JOB_ID:-none})"
CMD=(bash scripts/run_sourceonly_2gpu.sh "$CFG" "$TAG" "$NAME" --ckpt "${LAST/#\/home\/koyama\/data//storage}" "$@")
if [ "${DRY:-0}" = 1 ]; then echo "${CMD[*]}"; exit 0; fi
exec "${CMD[@]}"
