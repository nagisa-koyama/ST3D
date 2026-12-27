#!/usr/bin/env bash
# Item 168 (experiments_md 20261003_05 §5): our W->N method in DTS's released recipe beside DTS from its last epoch. ANALYSIS rows. Run
# only after _item168_smoke.sh passed AND this session's user approved the five trainings.
#   D  row 1: DTS self-training (B2R's config) x seeds 666 / 667 from 40601 epoch 30, the last epoch. Seed 667 follows 666 (afterany), so
#      that row 2, the longest step, is not kept waiting by the 16-GPU limit.
#   M  row 2: our start (seed 666, 30 epochs) -> cuts from its epoch 30 (1 GPU, afterany) -> row 3: our last step x seeds 666 / 667
#      (afterok) from the same epoch, with the config the cuts job writes.
#   F  beside: the four students scored once at the starts' score floor 0.1 (1 GPU each, afterany).
# Usage: _item168_launch.sh <D|M|F>... ; job ids go to /home/koyama/data/item168/jobs.txt. DRY=1 prints only.
# AFTER=<job id>: row 2 waits for that job to pass (the smoke's start stage).
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item168; mkdir -p $OUT
C=cfgs/da-ieee-access/item168
START=$C/centerpoint-car-dtsrecipe-ringpattern-start-waymo2nuscenes.yaml
B2R=cfgs/da-ieee-access/item132/centerpoint-car-official-dts-waymo2nuscenes-int255.yaml
K30=/storage/wandb/run-20261218_083941-zr1wq6vh/files/ckpt/checkpoint_epoch_30.pth
H="Item 168 (T05 §5; ANALYSIS: DTS's released W->N recipe with CenterPoint, nuScenes intensity / 255; read at the final epoch only, nothing picked on nuScenes val)"
G="--gres=gpu:4 --cpus-per-task=32 --mem=200G --partition=a6000_ada,a6000 --exclude=node[01-03]"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
rec() { [ "${DRY:-0}" = 1 ] && echo "$*" || echo "$(date '+%F %H:%M') $*" | tee -a $OUT/jobs.txt; }
need() { [ -n "$1" ] || { echo "$2 not submitted" >&2; exit 2; }; }

for ROW in "$@"; do
case $ROW in
D)
  R=""
  for S in 666 667; do
    X=""; [ $S = 667 ] && X="--ddp_sampler_seed"
    J=$(BATCH=32 WANDB_NOTES="$H: row 1, DTS self-training as B2R (40961 / 40962) but from the LAST epoch (30) of the DTS Waymo start 40601 instead of its best epoch on nuScenes val, seed $S" \
      run scripts/submit.sh ${R:+--dependency=afterany:${R# } --kill-on-invalid-dep=yes} $G --time=12:00:00 --job-name=i168D$S scripts/run_sourceonly_2gpu.sh $B2R i168_D_s$S i168_D_s$S \
      --pretrained_model $K30 --pretrained_model_teacher $K30 --seed $S $X | jid)
    need "$J" "row 1 seed $S"; R="$R $J"
  done
  rec "D dts_last_epoch$R" ;;
M)
  [ "${DRY:-0}" = 1 ] || [ ! -e $OUT/cuts_start/pl.yaml ] || { echo "the cuts of row 2 exist already" >&2; exit 1; }
  S2=$(BATCH=32 WANDB_NOTES="$H: row 2, our start: 40601's recipe with our scan-pattern downsampling to nuScenes (RING_PATTERN of 27807 / 27840) in place of DTS's random beam drop, seed 666 as 40601" \
    run scripts/submit.sh ${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes} $G --time=30:00:00 --job-name=i168Mst scripts/run_sourceonly_2gpu.sh $START i168_M_start i168_M_start --seed 666 | jid)
  need "$S2" "row 2"
  CU=$(WANDB_NOTES="No W&B: $H: label-free cuts of row 3 from row 2 ($S2) epoch 30, rules B and A, Car" \
    run scripts/submit.sh --dependency=afterany:$S2 --kill-on-invalid-dep=yes --partition=a6000_ada,a6000,rtx8000 --exclude='node[01-03]' \
    --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --job-name=i168cuts --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="bash scripts/_item168_cuts.sh job:$S2:30 start" | jid)
  need "$CU" "cuts (row 2 is $S2)"
  R=""
  for S in 666 667; do
    X=""; [ $S = 667 ] && X="--ddp_sampler_seed"
    J=$(BATCH=32 WANDB_NOTES="$H: row 3, our last step from row 2 ($S2) epoch 30: frozen teacher, one pass, label-free cuts ($CU), one source and one target batch per step, no DTS parts, 15 epochs, seed $S" \
      run scripts/submit.sh --dependency=afterok:$CU --kill-on-invalid-dep=yes $G --time=16:00:00 --job-name=i168M$S \
      scripts/_item168_row3.sh $S2 $S $X | jid)
    need "$J" "row 3 seed $S"; R="$R $J"
  done
  rec "M start $S2 cuts $CU students$R" ;;
F)
  set -- $(/usr/bin/grep '^[0-9: -]* D ' $OUT/jobs.txt | tail -1 | awk '{print $(NF-1), $NF}') $(/usr/bin/grep '^[0-9: -]* M ' $OUT/jobs.txt | tail -1 | awk '{print $(NF-1), $NF}')
  [ $# -eq 4 ] || { echo "need the four students in $OUT/jobs.txt" >&2; exit 2; }
  R=""
  for J in "$@"; do
    E=$(WANDB_NOTES="$H: beside, student $J epoch 15 scored at the starts' floor 0.1 (row 2's config: the same network and nuScenes val)" \
      run scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude='node[01-03]' \
      --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00 --job-name=i168F$J --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="set -e; K=\$(bash analysis/ckpt_of_job.sh $J 15); bash analysis/eval_checkpoint.sh $START \$K i168_floor01_$J i168_floor01_$J" | jid)
    need "$E" "floor scoring of $J"; R="$R $E"
  done
  rec "F floor01$R"; break ;;
*) echo "unknown row $ROW (D, M, F)" >&2; exit 2 ;;
esac
done
