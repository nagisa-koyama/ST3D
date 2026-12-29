#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 85 (design fixed before any row): submit the 10-sweep nuScenes control at seed 667 (26966's
# recipe, 2 GPUs x 3, 20 epochs, PER-GPU BN: no --sync_bn, no --ddp_sampler_seed, as 26966 / 27468 / 27804), then its
# evaluation successor `afterany`. Prints both job ids. DRY=1 prints the commands only.
#   bash scripts/_item85_launch_20261202.sh
set -u
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access/centerpoint-accum10-nocomp-nuscenes2kitti.yaml
NOTE="Item 85 (T05 §5, design fixed 2026-12-02; paper session's request after a referee point, both users approved): second seed (667) of the 10-sweep nuScenes control 26966 on N->K, per-GPU BN and the shared frame order as 26966 / 27468 / 27804 (exception to the --sync_bn and --ddp_sampler_seed rules, approved); read as teacher - 10 sweeps per seed (27468 - 26966, 27804 - this row) by scripts/_item85_eval_20261202.sh"
CMD=(scripts/submit.sh --gres=gpu:2 --cpus-per-task=16 --mem=150G --partition=a6000_ada,a6000 --exclude=node03
     --time=16:00:00 --job-name=i85a10s7 scripts/run_sourceonly_2gpu.sh $CFG 20261202_item85 accum10_nocomp_nuscenes2kitti_seed667 --seed 667)
if [ "${DRY:-0}" = 1 ]; then echo "WANDB_NOTES=\"$NOTE\" ${CMD[*]}"; exit 0; fi
J=$(WANDB_NOTES="$NOTE" "${CMD[@]}" | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "training row not submitted" >&2; exit 1; }
echo "row $J"
WANDB_NOTES="Item 85 evaluation successor of $J (T05 §5): KITTI rescores of 26966 and $J at epoch 20 (procedure checks), Waymo val as 27182, then the reading" \
  scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1 \
  --cpus-per-task=8 --mem=96G --time=03:00:00 --job-name=i85ev --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/_item85_eval_20261202.sh $J"
