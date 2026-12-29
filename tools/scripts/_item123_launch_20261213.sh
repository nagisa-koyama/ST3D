#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 123: the 15 / 10-sweep rows at Boston 22 / Singapore 17. Submits ONE row with its
# scoring successor (afterany) and records it in /home/koyama/data/item123/<row> (refuses a second submission).
#   r1  IA-SSD S2 A2 at 22 / 17, seed 666 (repeats 30427)   r2  the same, seed 667 (repeats 30515)
#       20 epochs; LAYOUT=G1 (default; this session's user 2026-12-13: no GPU difference from the rows compared): 1 GPU x 6,
#       as A1 (30422 / 30491) and PL-IA; LAYOUT=L1: 2 GPUs x 3 with --sync_bn (and --ddp_sampler_seed at 667); LAYOUT=L2: as
#       30427 / 30515 (2 GPUs x 3, per-GPU BN). Successor: the crop twin twice on the epoch-20 checkpoint (as 30428 / 30516).
#   r3  item 93's LN accumulation detector T_acc at 22 / 17 (repeats 38154), seed 666, 20 epochs, R3_GPUS x (6 / R3_GPUS)
#       frames (R3_GPUS=1, the default: as T_acc and every LN row it is compared with); successor scripts/_item123_eval_r3_20261213.sh (KITTI
#       rescore as the procedure check, Waymo val through the twin).
# The PB configs of r1 / r2 are written from the census (job 39916) before their first submission.
#   DRY=1 bash scripts/_item123_launch_20261213.sh <r1|r2|r3>      prints the commands only
set -u
cd /home/koyama/code/ST3D/tools
R=${1:?usage: _item123_launch_20261213.sh r1|r2|r3}
OUT=/home/koyama/data/item123
P=cfgs/da-ieee-access-pointrcnn
I=cfgs/da-ieee-access-analysis/item123
TAG=20261213_item123
LAYOUT=${LAYOUT:-G1}
R3_GPUS=${R3_GPUS:-1}
COMMON=(--partition=a6000_ada,a6000 --exclude='node[01-03]')
H="Item 123 (T05 §5 item 123; the paper session's request, approved by this session's user)"
case $R in
  r1|r2)
    S=666; [ $R = r2 ] && S=667
    REF=30427; [ $R = r2 ] && REF=30515
    CFG=$P/iassd-accum-procdepth-recount-pb-nuscenes2kitti.yaml
    TWIN=$P/iassd-accum-procdepth-recount-pb-nuscenes2kitti-fovtar.yaml
    FL=(--seed $S)
    case $LAYOUT in
      G1) G=(--gres=gpu:1 --cpus-per-task=10 --time=2-12:00:00); LW="1 GPU x 6 as A1 (30422 / 30491), so no GPU difference from it";;
      L1) G=(--gres=gpu:2 --cpus-per-task=20 --time=36:00:00); FL=(--sync_bn --seed $S); [ $S = 666 ] || FL+=(--ddp_sampler_seed)
          LW="2 GPUs x 3, sync BN";;
      L2) G=(--gres=gpu:2 --cpus-per-task=20 --time=36:00:00); LW="2 GPUs x 3, per-GPU BN as $REF";;
      *) echo "LAYOUT must be G1, L1 or L2" >&2; exit 1;;
    esac
    NOTE="$H: IA-SSD S2 A2 at Boston 22 / Singapore 17, seed $S, the command of $REF with the depths and the rule PB budgets of its own census (job 39916) changed; $LW. Method row (label-free depths and budgets, SOURCE mean_size). Read against A1 (30422 / 30491) under the crop twin, by the manuscript's 2-AP rule."
    CMD=(scripts/submit.sh "${COMMON[@]}" "${G[@]}" --mem=150G --job-name=i123$R
         scripts/run_sourceonly_2gpu.sh $CFG $TAG i123_${R}_A2pd_s$S "${FL[@]}");;
  r3)
    CFG=$I/centerpoint-item123-t-accum-procdepth-nuscenes2kitti.yaml
    case $R3_GPUS in
      1) G=(--gres=gpu:1 --cpus-per-task=10 --time=4-00:00:00);;
      2) G=(--gres=gpu:2 --cpus-per-task=20 --time=2-12:00:00);;
      *) echo "R3_GPUS must be 1 or 2" >&2; exit 1;;
    esac
    NOTE="$H, ANALYSIS: item 93's LayerNorm accumulation detector T_acc (38154) at Boston 22 / Singapore 17, seed 666, 20 epochs, $R3_GPUS GPU(s), global batch 6; one detector for N->K (in-run) and N->W (Waymo twin). Replaces Table tab:lnstack's LN-with-input-method cells (72.47 / 50.88)."
    CMD=(scripts/submit.sh "${COMMON[@]}" "${G[@]}" --mem=150G --job-name=i123r3
         scripts/run_sourceonly_2gpu.sh $CFG $TAG i123_r3_tacc_pd_s666 --seed 666);;
  *) echo "unknown row $R" >&2; exit 1;;
esac
[ -f $CFG ] || { echo "missing $CFG (r1 / r2: write the PB configs from the census first)" >&2; exit 1; }
if [ "${DRY:-0}" = 1 ]; then printf '%q ' WANDB_NOTES="$NOTE" "${CMD[@]}"; echo; exit 0; fi
[ -e $OUT/$R ] && { echo "$OUT/$R exists: $R already submitted ($(cat $OUT/$R))" >&2; exit 1; }
mkdir -p $OUT
J=$(WANDB_NOTES="$NOTE" "${CMD[@]}" < /dev/null | tee -a $OUT/submit.log | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "row not submitted" >&2; exit 3; }
echo $J > $OUT/$R
case $R in
  r1|r2)
    W="set -e; K=\$(bash analysis/ckpt_of_job.sh $J 20); bash analysis/eval_checkpoint.sh $TWIN \$K crop1 ${TAG}_${R}_crop1; bash analysis/eval_checkpoint.sh $TWIN \$K crop2 ${TAG}_${R}_crop2"
    E=$(WANDB_NOTES="$H: crop-twin scorings 1 and 2 of $J ($R), epoch 20, eval only (IA-SSD samples its test points at random; the cell = the mean of the two)" \
      scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes "${COMMON[@]}" --gres=gpu:1 --cpus-per-task=8 \
      --mem=96G --time=01:30:00 --job-name=i123ev$R --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="$W" < /dev/null | tee -a $OUT/submit.log | sed -n 's/^submitted job \([0-9]*\):.*/\1/p');;
  r3)
    E=$(WANDB_NOTES="$H: evaluation successor of $J (r3): KITTI rescore at epoch 20 (procedure check against the in-run value) and Waymo val through the 22 / 17 LN twin" \
      scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes "${COMMON[@]}" --gres=gpu:1 --cpus-per-task=8 \
      --mem=96G --time=04:00:00 --job-name=i123evr3 --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="bash scripts/_item123_eval_r3_20261213.sh $J" < /dev/null | tee -a $OUT/submit.log | sed -n 's/^submitted job \([0-9]*\):.*/\1/p');;
esac
echo "$J successor ${E:-none}" > $OUT/$R
echo "item123 $R: row $J, successor ${E:-none}"
