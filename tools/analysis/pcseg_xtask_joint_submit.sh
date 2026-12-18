#!/usr/bin/env bash
# Submit the 16 rows of experiments_md 20261213_01 §6 (joint J and segmentation-only S twins, seed 666), keeping at
# most MAX of them in the queue, pending included. The submission limit is shared with the detection session, which
# keeps two slots free for us. Run it by hand on the master from anywhere in the worktree. It submits what fits and
# exits, so re-run it whenever one of the rows ends.
#   bash analysis/pcseg_xtask_joint_submit.sh [--dry-run]
# A row is skipped when sacct shows a job of its name since SINCE that is pending, running or completed, so re-running
# never submits a row twice. A row whose only jobs failed, timed out or were cancelled is reported and NOT resubmitted:
# that needs a decision.
# Rows the user decided on after they failed are named in DECIDED and are not resubmitted under their own name. A
# rerun is its own row with its own job name (xj_J_a4_r2).
# The reference rows (R_gt, R_64) evaluate their epoch-115 checkpoint in the same job, after training: on their own
# val (the procedure check against the in-run evaluation) and on the other sensor's val (the gaps). So they need no
# separate evaluation job and no extra slot. The evaluations go to OUT/<group>/<config>.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)/tools"
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
MAX=${MAX:-2}
SINCE=2026-12-16
TAG=20261216_xtask_joint
OUT=/storage/pcseg/xtask/joint_s666
export ENTRY=train_mtl.py BATCH=6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# Longest first (step times of smokes 40000 / 40016, §5). Time limit = 1.2 x the A6000 estimate + 1 h.
# job name | group | row | config | time limit
ROWS="xj_J_R_64 J R_64 p1x-64-joint 28:00:00
xj_J_a4 J a4 p1x-64-a4-intensity-joint 28:00:00
xj_J_a4_r2 J a4 p1x-64-a4-intensity-joint 28:00:00
xj_S_R_64 S R_64 p1x-64-segonly 24:00:00
xj_S_a4 S a4 p1x-64-a4-intensity-segonly 24:00:00
xj_J_b0 J b0 p1x-gt-b0-identity-joint 14:00:00
xj_J_a2 J a2 p1x-gt-a2-intensity-joint 14:00:00
xj_J_R_gt J R_gt p1x-gt-joint 14:00:00
xj_J_b1 J b1 p1x-gt-b1-lines-joint 14:00:00
xj_J_a3 J a3 p1x-64-a3-cone-joint 14:00:00
xj_J_a1 J a1 p1x-gt-a1-density-joint 14:00:00
xj_S_b0 S b0 p1x-gt-b0-identity-segonly 17:00:00
xj_S_b1 S b1 p1x-gt-b1-lines-segonly 11:00:00
xj_S_a2 S a2 p1x-gt-a2-intensity-segonly 11:00:00
xj_S_R_gt S R_gt p1x-gt-segonly 11:00:00
xj_S_a3 S a3 p1x-64-a3-cone-segonly 11:00:00
xj_S_a1 S a1 p1x-gt-a1-density-segonly 11:00:00"
# experiments_md 20261213_01 §6.1: both lost to the full /home quota on 2026-12-17; the user chose option 2 on 12-18.
DECIDED="xj_J_R_64 lost (40256), not retrained: its in-run evaluation is read, without the own-val and cross evaluations
xj_J_a4 lost (40257), retrained as xj_J_a4_r2"
RERUN="xj_J_a4_r2 Rerun of xj_J_a4 (40257), which trained all 115 epochs but was lost to the full /home quota on 2026-12-17 (no evaluation, unreadable checkpoint); same config and seed, user 2026-12-18 (20261213_01 §6.1)."

[ $DRY = 1 ] || [ -z "$(git status --porcelain)" ] || { echo "the worktree has uncommitted changes: a job would freeze them" >&2; exit 2; }
inq=$(squeue -u "$USER" -h -o '%j' | /usr/bin/grep -c '^xj_' || true)
free=$((MAX - inq))
echo "rows of this series in the queue: $inq of $MAX"
while read -r name g r cfg lim; do
    decided=$(printf '%s\n' "$DECIDED" | sed -n "s/^$name //p")
    if [ -n "$decided" ]; then echo "  $name: $decided"; continue; fi
    states=$(sacct -u "$USER" -X -n -S "$SINCE" --name="$name" -o State%20 | tr -d ' ' | sort -u | tr '\n' ' ')
    case " $states " in
        *" PENDING "*|*" RUNNING "*|*" COMPLETED "*|*" REQUEUED "*) echo "  $name: $states"; continue;;
    esac
    if [ -n "${states// }" ]; then echo "  $name: $states-> needs a decision, not resubmitted"; continue; fi
    [ "$free" -gt 0 ] || { echo "  $name: waits for a slot"; continue; }
    notes="Joint-training factor terms, experiments_md 20261213_01 §2, §3, §6. Group $g ($( [ $g = J ] && echo 'detection + segmentation, loss sum' || echo 'segmentation only, detector frozen')), row $r of the P1 rows of 20261212_03, CenterPoint trunk + decoder, seed 666, 1 GPU, threads 1. Readings fixed in §3 before any number."
    rerun=$(printf '%s\n' "$RERUN" | sed -n "s/^$name //p")
    [ -z "$rerun" ] || notes="$rerun $notes"
    run=(bash scripts/run_seg.sh "cfgs/pcseg/xtask/$cfg.yaml" "$TAG" "$cfg-s666" --seed 666)
    case $r in R_gt) cross=$cfg-on-64;; R_64) cross=$cfg-on-gt;; *) cross=;; esac
    if [ -n "$cross" ]; then
        notes="$notes Reference row: after training, this job evaluates the epoch-115 checkpoint on its own val (procedure check) and on the other sensor's val (gaps)."
        ev="ENTRY=analysis/pcseg_mtl_eval.py bash scripts/run_seg.sh"
        ck="--ckpt /storage\${C#/home/koyama/data}"
        wrap="${run[*]} || exit 1; C=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID 115) || exit 2; \
$ev cfgs/pcseg/xtask/$cfg.yaml ${TAG}_eval ev-$cfg-s666 $ck --out_dir $OUT/$g/$cfg --arms target || exit 3; \
$ev cfgs/pcseg/xtask/$cross.yaml ${TAG}_eval ev-$cross-s666 $ck --out_dir $OUT/$g/$cross --arms target"
    else
        wrap="${run[*]}"
    fi
    cmd=(scripts/submit.sh --nice=100 --partition=a6000_ada,a6000 --exclude=node01,node02,node03,node13 --gres=gpu:1
         --cpus-per-task=10 --mem=96G --time="$lim" --job-name="$name"
         --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --wrap="$wrap")
    if [ $DRY = 1 ]; then
        echo "  $name: would submit"; printf '    %q' "${cmd[@]}"; echo; echo "    notes: $notes"
    else
        echo "  $name: $(WANDB_NOTES="$notes" "${cmd[@]}" | head -n 1)"
    fi
    free=$((free - 1))
done <<< "$ROWS"
