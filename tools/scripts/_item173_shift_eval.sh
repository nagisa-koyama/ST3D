#!/bin/bash
# experiments_md 20261003_05 §5 item 173 (reading fixed 2026-12-31 before any number): the two starts in DTS's released N->K recipe,
# rescored with KITTI's SHIFT_COOR z at rule G (1.756 m, ground_height_offset.py, job 45283) in place of the recipe's 1.6. EVAL-ONLY,
# ANALYSIS. Each offset is computed, scored once, never swept. The first call repeats the recipe's value, to check this path.
cd /home/koyama/code/ST3D/tools
W=/home/koyama/data/wandb
D=cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe
OURS=$W/run-20261230_044344-jt0mf0ul/files/ckpt/checkpoint_epoch_50.pth
DTS=$W/run-20261229_232702-5ns7vibv/files/ckpt/checkpoint_epoch_50.pth
rc=0
ev() {  # cfg ckpt tag z
  echo "##### $3 z=$4"
  WANDB_NOTES="Item 173 (T05 §5), ANALYSIS, eval-only: start $3, KITTI SHIFT_COOR z = $4 (recipe 1.6, rule G 1.756)" \
    bash analysis/eval_checkpoint.sh "$1" "$2" "$3" 20261231_i173shift --save_to_file --set DATA_CONFIG_TAR.SHIFT_COOR "[0.0,0.0,$4]" || rc=1
}
ev $D-accum-start-nuscenes2kitti.yaml      $OURS our_1600 1.6
ev $D-accum-start-nuscenes2kitti.yaml      $OURS our_1756 1.756
ev $D-dts-start-int255-nuscenes2kitti.yaml $DTS  dts_1756 1.756
ls -la ../output/da-ieee-access/item173/*/20261231_i173shift/eval/epoch_50/val/*/result.pkl
exit $rc
