#!/bin/bash
# experiments_md 20261003_05 §5 item 72 (design fixed 2026-11-29 00:15 JST, before any number; user approved 2026-11-29
# 「承認」, Waymo option (a): every row new, SyncBN on 2 GPUs): the intensity factor swap for Fig. 1. For each target an
# x, y, z, intensity oracle O^i and its swap twin (TRAIN_FACTOR_SWAP.INTENSITY_MAP: training intensity mapped onto
# nuScenes' per-range-ring distribution), at seeds 666 and 667. ANALYSIS (each target's TRAIN labels train the rows;
# nothing feeds a method).
#   kO / kI : KITTI, 1 GPU x 6 as 26843 (152 epochs; in-run KITTI val moderate, FOV filter)
#   wO / wI : Waymo, 2 GPUs x 20 as 27245 / 31624 (7 epochs; in-run Waymo val; an NCCL timeout in the in-run eval
#             reads FAILED and the launcher's recovery scores the final checkpoint)
#   pO / pI : Pandar64, 2 GPUs x 20 as 26389 (115 epochs; in-run spin val, 360 deg), with a CPU successor (afterany)
#             rescoring the in-run epoch-115 result under rule A
# 2-GPU rows pass --sync_bn (user 2026-11-28) and --ddp_sampler_seed (frame order follows the seed). Every row passes
# --seed. With a third argument, the row waits afterok on that job (the CPU checks, scripts/_item72_checks_20261129.sh).
# Term = O^i - swap at the same seed; readings in T05 item 72.
#
# Run once per row from anywhere: bash scripts/_item72_launch_20261129.sh <kO|kI|wO|wI|pO|pI> <666|667> [check_job]
set -euo pipefail
cd /home/koyama/code/ST3D/tools
D=cfgs/da-ieee-access-analysis/item72
RS=/home/koyama/data/item72/rulea
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
ROW=${1:?usage: _item72_launch_20261129.sh <kO|kI|wO|wI|pO|pI> <seed> [check_job]}
S=${2:?seed}
case $S in 666|667) ;; 668) case $ROW in kO|kI) ;; *) echo "seed 668 is KITTI's third seed only (kO / kI)" >&2; exit 2;; esac;;
  *) echo "seed must be 666 or 667 (668 for kO / kI)" >&2; exit 2;; esac
DEP=(); [ -n "${3:-}" ] && DEP=(--dependency=afterok:$3 --kill-on-invalid-dep=yes)
H="Item 72 (T05 §5, design fixed 2026-11-29 00:15 JST; user approved 2026-11-29), labelled ANALYSIS, Fig. 1's intensity row"
SYNC=(--sync_bn --ddp_sampler_seed)
case $ROW in
  kO) CFG=$D/centerpoint-item72-kitti-oracle-xyzi.yaml; EST=18; G=1; C=6; M=96G; TL=1-06:00:00; X=()
      WHAT="(KITTI TRAIN labels) KITTI oracle O^i: 26843's recipe + intensity on both sides";;
  kI) CFG=$D/centerpoint-item72-kitti-imap.yaml; EST=18; G=1; C=6; M=96G; TL=1-06:00:00; X=()
      WHAT="(KITTI TRAIN labels) KITTI swap: O^i's recipe with training intensity mapped onto nuScenes' per ring (nuscenes2kitti_rings)";;
  wO) CFG=cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo-xyzi.yaml; EST=30; G=2; C=20; M=150G; TL=24:00:00; X=("${SYNC[@]}")
      WHAT="(Waymo TRAIN labels) Waymo oracle O^i: waymo2waymo-xyzi (27245's config), SyncBN";;
  wI) CFG=$D/centerpoint-item72-waymo-imap.yaml; EST=30; G=2; C=20; M=150G; TL=24:00:00; X=("${SYNC[@]}")
      WHAT="(Waymo TRAIN labels) Waymo swap: O^i's recipe with training intensity mapped onto nuScenes' per ring (nuscenes2waymo_rings), SyncBN";;
  pO) CFG=cfgs/da-ieee-access/centerpoint-pandaset-spin2spin-xyzi.yaml; EST=25; G=2; C=20; M=150G; TL=24:00:00; X=("${SYNC[@]}")
      WHAT="(PandaSet TRAIN labels) Pandar64 oracle O^i: spin2spin-xyzi (26389's recipe + intensity, 115 epochs), SyncBN";;
  pI) CFG=$D/centerpoint-item72-pandaspin-imap.yaml; EST=25; G=2; C=20; M=150G; TL=24:00:00; X=("${SYNC[@]}")
      WHAT="(PandaSet TRAIN labels) Pandar64 swap: O^i's recipe with training intensity mapped onto nuScenes' per ring (nuscenes2pandaspin_rings), SyncBN";;
  *) echo "unknown row $ROW" >&2; exit 2;;
esac
[ -f $CFG ] || { echo "missing $CFG" >&2; exit 2; }
N=1; case $ROW in p*) N=2;; esac
# Slurm allows 20 submitted jobs per user; 2 stay free for the other sessions (semseg session's request, 2026-11-29 00:58).
Q=$(squeue -u koyama -h | wc -l)
[ $((Q + N)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need $N" >&2; exit 2; }
NOTE="$H: $WHAT. Seed $S. Term = O^i - swap at seed $S, Car BEV R40 IoU 0.7 on the target's unperturbed val; detected if the two-seed mean is >= 2 AP with one sign at both seeds."
[ $S = 668 ] && NOTE="$H: $WHAT. Seed 668, KITTI's third seed (user via the paper session 2026-12-02; T05 item 72, 668 extension). Term = O^i - swap at seed 668; three-seed reading: detected if the mean is >= 2 AP with one sign at all three seeds, sign only if the terms differ by more than 3."
ID=$(EST_H=$EST WANDB_NOTES="$NOTE" scripts/submit.sh --partition=a100,a6000_ada,a6000,rtx8000 --gres=gpu:$G \
     --cpus-per-task=$C --mem=$M --time=$TL --exclude=node03 --job-name=i72$ROW${S#66} ${DEP[@]+"${DEP[@]}"} \
     scripts/run_sourceonly_2gpu.sh $CFG 20261129_item72 i72_${ROW}_s$S --seed $S ${X[@]+"${X[@]}"} < /dev/null | tee /dev/stderr | jid)
[ -n "$ID" ] || { echo "submission of $ROW $S failed" >&2; exit 3; }
if [ $N = 2 ]; then
  mkdir -p $RS
  RR=$(WANDB_NOTES="CPU only, no W&B: item 72 (T05 §5) rule-A / as-scored rescoring of Pandar64 $ROW seed $S, job $ID (in-run epoch-115 result on spin val)" \
    scripts/submit.sh --dependency=afterany:$ID --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 \
    --mem=24G --time=02:00:00 --job-name=i72ra$ROW${S#66} --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="bash analysis/pandaset_rule_a_of_jobs.sh $RS/rulea_${ROW}_s$S.txt '${ROW}_s$S=$ID:115:0:false'" \
    < /dev/null | tee /dev/stderr | jid)
  [ -n "$RR" ] || { echo "submission of the rule-A successor failed ($ROW $S $ID is in; submit it by hand)" >&2; exit 3; }
  echo "item72 $ROW $S: $ID rule-A $RR"
else
  echo "item72 $ROW $S: $ID"
fi
