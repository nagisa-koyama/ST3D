#!/bin/bash
# experiments_md 20261003_05 §5 item 133 FR (design fixed 2026-12-19 14:20 JST, before any run; this session's user: 24 runs, every
# row at two seeds, the in-box row added): R1's retraining of KITTI's swap rows inside the camera's field of view. ANALYSIS (KITTI
# TRAIN labels train every row). Rows and configs from analysis/make_item133_configs.py --fr_rows.
#   bash scripts/_item133_fr_launch_20261219.sh check
#       CPU check (analysis/item133_fr_subset_check.py, 40 frames, all 12 rows); exit 1 on any failure, so no row starts.
#   bash scripts/_item133_fr_launch_20261219.sh rows <check job> <row><seed> ...      e.g. R6666 R6667 OI666
#       training rows (1 GPU x 6, 152 epochs, in-run evaluation on cropped KITTI val), afterok on the check while the
#       controller knows it (scripts/gate_dep.sh).
set -euo pipefail
cd /home/koyama/code/ST3D/tools
IMG=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
SI="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $IMG"
OUT=/home/koyama/data/item133/FR
H="Item 133 FR (T05 §5, R1's retraining on cropped KITTI, design fixed 2026-12-19 14:20 JST), labelled ANALYSIS"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
room() { local Q; Q=$(squeue -u koyama -h | wc -l); [ $((Q + $1)) -le 20 ] || { echo "only $((20 - Q)) submissions left, need $1" >&2; exit 2; }; }
frrow() { python3 analysis/make_item133_configs.py --fr_rows | awk -v r="$1" -v s="$2" '$1==r && $2==s {print $3, $4, $5}'; }
split_rs() { [[ $1 =~ ^(R6|OI|I|R5|R7|R11|R9|R8|OLN|PLN|LLN|C1LN)(666|667)$ ]] || { echo "bad row $1" >&2; exit 2; }; R=${BASH_REMATCH[1]}; S=${BASH_REMATCH[2]}; }
python3 analysis/make_item133_configs.py --check > /dev/null || { echo "item 133 configs differ from the generator" >&2; exit 2; }
source scripts/gate_dep.sh
declare -A NOTE=([R6]="box scale R6 (GT_DIM_SCALE)" [OI]="the intensity oracle O^i (x, y, z, intensity)" \
                 [I]="the intensity swap (INTENSITY_MAP, on O^i)" [R5]="pitch R5" [R7]="labelled range R7 (GT_IGNORE_BY_RANGE)" \
                 [R11]="weak returns removed R11 (REFLECTION_DROP)" [R9]="background halved R9 (REGION_THIN)" \
                 [R8]="in-box points halved R8 (REGION_THIN)" [OLN]="LN O" [PLN]="LN h^lat (P)" [LLN]="LN h^eq (L)" [C1LN]="LN h^den (C1)")

case "${1:-}" in
check)
  room 1; mkdir -p $OUT
  C=$(WANDB_NOTES="CPU only, no W&B: $H pre-GPU check: cropped rows are exact subsets of their full-cloud rows, R8 / R9 thin half of one side of cropped O, LN rows train on F's data, every swap acts; 40 frames" \
    scripts/submit.sh --partition=a100,a6000_ada --cpus-per-task=8 --mem=96G --time=04:00:00 --job-name=i133FRchk \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="$SI python3 analysis/item133_fr_subset_check.py --frames 40 --out $OUT/fr_subset_check.json" < /dev/null | jid)
  [ -n "$C" ] || { echo "check submission failed" >&2; exit 3; }
  echo "item133 FR check: $C"
  ;;
rows)
  shift; CHECK=${1:?check job}; shift
  room $#
  GD=$(gate_dep "$CHECK")
  dep=""; [ -z "$GD" ] || dep="--dependency=$GD"
  for rs in "$@"; do
    split_rs "$rs"; read -r cfg tag run <<< "$(frrow $R $S)"
    [ -n "$cfg" ] && [ -f "$cfg" ] || { echo "missing config for $rs" >&2; exit 2; }
    extra=""; [ "$S" = 666 ] || extra="--seed $S"
    J=$(EST_H=10 WANDB_NOTES="$H: ${NOTE[$R]}, trained and scored inside KITTI's camera field of view (FOV_POINTS_ONLY in both blocks), seed $S, 1 GPU x 6, 152 epochs; cost against F's cropped oracle of the same seed by the paper's rule, readings fixed in T05 item 133 FR." \
      scripts/submit.sh $dep --kill-on-invalid-dep=yes --partition=a100,a6000_ada,a6000,rtx8000 --gres=gpu:1 --cpus-per-task=6 \
      --mem=96G --time=1-00:00:00 --job-name=i133FR$R$S scripts/run_sourceonly_2gpu.sh $cfg $tag $run $extra < /dev/null | jid)
    [ -n "$J" ] || { echo "submission of $rs failed" >&2; exit 3; }
    echo "item133 FR $rs: $J ($cfg, tag $tag, run $run$( [ -z "$extra" ] || echo ", $extra"))"
  done
  ;;
*)
  sed -n 2,10p "$0" >&2; exit 2
  ;;
esac
