#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 87 (design fixed before any row; this session's user 2026-12-02 「進めましょう」, BN regime
# 「対照に合わせる」): submit 27468's legal accumulation recipe WITH INTENSITY at one seed (2 GPUs x 3, 20 epochs, PER-GPU BN:
# no --sync_bn, no --ddp_sampler_seed, as the twins 27468 / 27804), then its evaluation successor `afterany`. Records the
# row in /home/koyama/data/item87/row_s<SEED>. Prints both job ids. DRY=1 prints the commands only.
#   bash scripts/_item87_launch_20261202.sh 666|667
set -u
cd /home/koyama/code/ST3D/tools
S=${1:?usage: _item87_launch_20261202.sh 666|667}
case $S in 666) TW=27468 ;; 667) TW=27804 ;; *) echo "seed 666 or 667" >&2; exit 1 ;; esac
OUT=/home/koyama/data/item87
CFG=cfgs/da-ieee-access-intensity/centerpoint-xi-accum-legaldepth-nuscenes2kitti.yaml
NOTE="Item 87 (T05 §5, design fixed 2026-12-02; this session's user approved): 27468's UDA-legal N->K accumulation recipe (Boston 15 / Singapore 10 sweeps) WITH INTENSITY, seed $S, per-GPU BN and the shared frame order as its x,y,z twin $TW (approved exception to --sync_bn / --ddp_sampler_seed); scored raw, with the label-free per-ring test-time intensity map (the method) and the pooled map (analysis) by scripts/_item87_eval_20261202.sh"
CMD=(scripts/submit.sh --gres=gpu:2 --cpus-per-task=16 --mem=150G --partition=a6000_ada,a6000 --exclude=node03
     --time=20:00:00 --job-name=i87xi$S scripts/run_sourceonly_2gpu.sh $CFG 20261202_item87 xi_accum_legaldepth_nuscenes2kitti_seed$S --seed $S)
if [ "${DRY:-0}" = 1 ]; then echo "WANDB_NOTES=\"$NOTE\" ${CMD[*]}"; exit 0; fi
[ -e $OUT/row_s$S ] && { echo "$OUT/row_s$S exists: seed $S already submitted ($(cat $OUT/row_s$S))" >&2; exit 1; }
mkdir -p $OUT
J=$(WANDB_NOTES="$NOTE" "${CMD[@]}" | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "training row not submitted" >&2; exit 1; }
echo $J > $OUT/row_s$S
echo "row $J"
WANDB_NOTES="Item 87 evaluation successor of $J (T05 §5): KITTI rescores of $J at epoch 20 raw, per-ring map and pooled map$( [ $S = 666 ] && echo ', and of 27468 (procedure check)'), then the reading" \
  scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1 \
  --cpus-per-task=8 --mem=96G --time=03:00:00 --job-name=i87ev$S --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/_item87_eval_20261202.sh $S $J"
