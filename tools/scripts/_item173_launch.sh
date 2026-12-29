#!/usr/bin/env bash
# Item 173 (experiments_md 20261003_05 §5): our N->K method in DTS's released recipe beside DTS, nuScenes intensity / 255. ANALYSIS rows.
# Run only after _item173_smoke.sh passed; this session's user approved the six trainings (2026-12-29 ~16:08 JST).
#   D  row 1a: DTS's start (seed 666, 50 epochs) -> row 1b: DTS's self-training x seeds 666, then 667, from its epoch 50.
#   M  row 2: our start (seed 666, 50 epochs) -> cuts from its epoch 50 (1 GPU) -> row 3: our last step x seeds 666, then 667.
# The user keeps GPUs for the next paper (12-29): the seeds of a row follow each other, so D and M hold at most 4 GPUs each, 8 together, and
# rtx8000 (node61) is left out.
# Usage: _item173_launch.sh <D|M>... ; job ids go to /home/koyama/data/item173/jobs.txt. DRY=1 prints only.
# AFTER=<job id>: the start waits for that job to pass (a smoke). CPUS / WORKERS / MEM: row 2's loaders (WORKERS per loader and rank; it has two).
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item173; mkdir -p $OUT
D=cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe
H="Item 173 (T05 §5; ANALYSIS: DTS's released N->K recipe with CenterPoint, nuScenes intensity / 255; object scaling [0.75, 1.0] is a KITTI size interval; read at the final epoch only, nothing picked on KITTI val)"
NODES="--partition=a6000_ada,a6000,a100 --exclude=node[01-03]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
rec() { [ "${DRY:-0}" = 1 ] && echo "$*" || echo "$(date '+%F %H:%M') $*" | tee -a $OUT/jobs.txt; }
need() { [ -n "$1" ] || { echo "$2 not submitted" >&2; exit 2; }; }
first=${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes}

students() {  # <dts|ours> <start job> <first dependency> <time> <cpus> <mem> <name> <note>
  local row=$1 st=$2 dep=$3 t=$4 c=$5 m=$6 n=$7 note=$8 s x j
  R=""
  for s in 666 667; do
    x=""; [ $s = 667 ] && x="--ddp_sampler_seed"
    j=$(BATCH=32 WANDB_NOTES="$H: $note, seed $s" run scripts/submit.sh --dependency=$dep --kill-on-invalid-dep=yes $NODES --gres=gpu:4 --cpus-per-task=$c \
      --mem=$m --time=$t --job-name=$n$s scripts/_item173_student.sh $row $st $s $x | jid)
    need "$j" "$row seed $s"; R="$R $j"
    # ours needs the cuts to have passed whichever seed runs first, so its second seed keeps that condition
    if [ $row = ours ]; then dep="$3,afterany:$j"; else dep="afterany:$j"; fi
  done
}

for ROW in "$@"; do
case $ROW in
D)
  S=$(BATCH=32 WANDB_NOTES="$H: row 1a, DTS's start as 40366 (one scan, random beam up-sampling) with the division, seed 666" \
    run scripts/submit.sh $first $NODES --gres=gpu:4 --cpus-per-task=32 --mem=200G --time=16:00:00 --job-name=i173Dst \
    scripts/run_sourceonly_2gpu.sh $D-dts-start-int255-nuscenes2kitti.yaml i173_dts_start i173_dts_start --seed 666 | jid)
  need "$S" "row 1a"
  students dts $S afterany:$S 06:00:00 32 200G i173D "row 1b, DTS's self-training as 40368 / 40369 but from the LAST epoch (50) of row 1a ($S)"
  rec "D start $S students$R" ;;
M)
  [ "${DRY:-0}" = 1 ] || [ ! -e $OUT/cuts_start/pl.yaml ] || { echo "the cuts of row 2 exist already" >&2; exit 1; }
  S=$(BATCH=32 WANDB_NOTES="$H: row 2, our start: nuScenes accumulated over 22 (Boston) / 17 (Singapore) frames in place of DTS's beam up-sampling, at most 150,000 voxels, seed 666 as row 1a" \
    run scripts/submit.sh $first $NODES --gres=gpu:4 --cpus-per-task=${CPUS:-48} --mem=${MEM:-330G} --time=48:00:00 --job-name=i173Mst \
    scripts/run_sourceonly_2gpu.sh $D-accum-start-nuscenes2kitti.yaml i173_ours_start i173_ours_start --seed 666 --workers ${WORKERS:-5} | jid)
  need "$S" "row 2"
  CU=$(WANDB_NOTES="No W&B: $H: label-free cuts of row 3 from row 2 ($S) epoch 50, rules B and A, Car" \
    run scripts/submit.sh --dependency=afterany:$S --kill-on-invalid-dep=yes $NODES --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 \
    --job-name=i173cuts --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --wrap="bash scripts/_item173_cuts.sh job:$S:50 start" | jid)
  need "$CU" "cuts (row 2 is $S)"
  students ours $S afterok:$CU 10:00:00 ${CPUS:-48} ${MEM:-330G} i173M \
    "row 3, our last step from row 2 ($S) epoch 50: frozen teacher, one pass, label-free cuts ($CU), one accumulated source and one KITTI batch per step, no DTS parts, 10 epochs"
  rec "M start $S cuts $CU students$R" ;;
*) echo "unknown row $ROW (D, M)" >&2; exit 2 ;;
esac
done
