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
# The row's checkpoint directory is found from its log's W&B run line (as analysis/ckpt_of_job.sh does), NOT through epoch 1:
# a row past --max_ckpt_save_num epochs has rotated its first checkpoints out (38237 kept 11-110; its resume 38284 died on
# the missing epoch 1, 2026-12-06; tests/test_resume_timeout_row.py). ST3D_TOOLS / ST3D_DATA_ROOT exist for that test only.
set -eu
cd "${ST3D_TOOLS:-/home/koyama/code/ST3D/tools}"
DATA=${ST3D_DATA_ROOT:-/home/koyama/data}
J=${1:?row job}; EP=${2:?final epoch}; CFG=${3:?cfg}; TAG=${4:?extra tag}; NAME=${5:?run name}; shift 5
[ -f "$CFG" ] || { echo "resume of $J: missing $CFG" >&2; exit 2; }
LOG=$(ls logs/error_"${J}"_*.txt 2>/dev/null | head -n 1 || true)
[ -n "$LOG" ] || { echo "resume of $J: no logs/error_${J}_*.txt" >&2; exit 2; }
RUN=$(tr '\r' '\n' < "$LOG" | /usr/bin/grep -m 1 -o 'Run data is saved locally in /storage/wandb/run-[0-9_]*-[a-z0-9]*' \
      | sed "s#^Run data is saved locally in /storage#${DATA}#" || true)
[ -n "$RUN" ] || { echo "resume of $J: no W&B run line in $LOG" >&2; exit 2; }
CKDIR=$RUN/files/ckpt
if [ -f "$CKDIR/checkpoint_epoch_$EP.pth" ]; then
  echo "resume of $J: checkpoint_epoch_$EP exists; nothing to resume"
  exit 0
fi
mapfile -t CK < <(ls "$CKDIR"/checkpoint_epoch_*.pth 2>/dev/null | sort -V | tail -n 2)
[ ${#CK[@]} -gt 0 ] || { echo "resume of $J: no checkpoint in $CKDIR (the row never saved an epoch)" >&2; exit 2; }
LAST=${CK[-1]}
if [ ${#CK[@]} -eq 2 ] && [ "$(stat -c %s "$LAST")" -lt "$(stat -c %s "${CK[0]}")" ]; then
  echo "resume of $J: $(basename "$LAST") is smaller than $(basename "${CK[0]}"); using the earlier one"
  LAST=${CK[0]}
fi
echo "resume of $J: stopped after $(basename "$LAST"); resuming to epoch $EP ($(date '+%F %T'), job ${SLURM_JOB_ID:-none})"
CMD=(bash scripts/run_sourceonly_2gpu.sh "$CFG" "$TAG" "$NAME" --ckpt "/storage${LAST#"$DATA"}" "$@")
if [ "${DRY:-0}" = 1 ]; then echo "${CMD[*]}"; exit 0; fi
exec "${CMD[@]}"
