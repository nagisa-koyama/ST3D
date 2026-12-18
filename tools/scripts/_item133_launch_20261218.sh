#!/bin/bash
# experiments_md 20261003_05 §5 item 133 (design fixed 2026-12-18 13:10 JST, before any number; M and F approved by this
# session's user 2026-12-18, F at two seeds): submission of M and F. ANALYSIS (target labels train F and score every row).
#   bash scripts/_item133_launch_20261218.sh M <K|W|P>
#       W / P: CPU loader check (analysis/item133_loader_check.py) first; then CPU procedure check 1 (analysis/item133_thin_check.py,
#       20 frames), then one 1-GPU evaluation job (afterok) running
#       scripts/_item133_evals_20261218.sh M <part> (16 rows: 8 checkpoints x none / target).
#   bash scripts/_item133_launch_20261218.sh F gate
#       CPU count gate on the cropped clouds: arm_point_count_bins.py measure F's P_K and L_K (300 frames each), report, gate
#       (exit 1 unless the in-grid points read MATCHED, 0.9-1.1 per frame and 0.8-1.25 per bin over 0-70 m).
#   bash scripts/_item133_launch_20261218.sh F rows <gate job> [after=<job>] <row><seed> ...    e.g. O666 P666 L666 C1666
#       F training rows (1 GPU x 6, 152 epochs, in-run evaluation on cropped KITTI val), afterok on the gate, and also
#       afterany on <job> when given (to hold a row until a GPU frees).
#   bash scripts/_item133_launch_20261218.sh F adabn <job>[,<job>...] <row><seed>:<train job> ...
#       one 1-GPU evaluation job, afterany on the listed jobs: each row's epoch-152 checkpoint after full AdaBN on 1,000
#       strided frames of the cropped KITTI TRAIN split.
set -euo pipefail
cd /home/koyama/code/ST3D/tools
IMG=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
SI="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $IMG"
OUT=/home/koyama/data/item133
H="Item 133 (T05 §5, design fixed 2026-12-18 13:10 JST; the paper session's eleventh review), labelled ANALYSIS"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
room() { local Q; Q=$(squeue -u koyama -h | wc -l); [ $((Q + $1)) -le 20 ] || { echo "only $((20 - Q)) submissions left, need $1" >&2; exit 2; }; }
fcfg() { python3 analysis/make_item133_configs.py --f_rows | awk -v r="$1" -v s="$2" '$1==r && $2==s {print $3}'; }
ftag() { python3 analysis/make_item133_configs.py --f_rows | awk -v r="$1" -v s="$2" '$1==r && $2==s {print $4, $5}'; }
split_rs() { [[ $1 =~ ^(O|P|L|C1)(666|667|668)$ ]] || { echo "bad row $1" >&2; exit 2; }; R=${BASH_REMATCH[1]}; S=${BASH_REMATCH[2]}; }
python3 analysis/make_item133_configs.py --check > /dev/null || { echo "item 133 configs differ from the generator" >&2; exit 2; }
source scripts/gate_dep.sh

case "${1:-}/${2:-}" in
M/K|M/W|M/P)
  part=$2; mkdir -p $OUT/M; DEP0=""
  if [ $part != K ]; then   # the evaluation-only loader keys on real frames first (bug-prevention rules 8 and 9)
    room 4
    LC=$(WANDB_NOTES="CPU only, no W&B: $H M loader check, part $part (RANGE_KEEP at rate 1 = identity on 40 val frames, determinism, kept share within 0.01, training mode untouched$( [ $part = P ] && echo ', RING_FOV_CUT.APPLY_AT_EVAL = the training channel cut'))" \
      scripts/submit.sh --partition=a100,a6000_ada --cpus-per-task=4 --mem=96G --time=03:00:00 --job-name=i133lc$part \
      --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="$SI python3 analysis/item133_loader_check.py --part $part --frames 40 --out $OUT/M/loader_check_$part.json" < /dev/null | jid)
    [ -n "$LC" ] || { echo "loader check submission failed" >&2; exit 3; }
    DEP0="--dependency=afterok:$LC --kill-on-invalid-dep=yes"
  else
    room 2
  fi
  T=$(WANDB_NOTES="CPU only, no W&B: $H M procedure check 1, part $part (S'' thins both loaders under half on every frame, equal counts per frame across rows, S'' TRAIN in-grid within 10 % of h^eq's gate)" \
    scripts/submit.sh $DEP0 --partition=a100,a6000_ada --cpus-per-task=4 --mem=96G --time=02:00:00 --job-name=i133chk$part \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="$SI python3 analysis/item133_thin_check.py --part $part --frames 20 --out $OUT/M/thin_check_$part.json" < /dev/null | jid)
  [ -n "$T" ] || { echo "check submission failed" >&2; exit 3; }
  declare -A TL=([K]=04:00:00 [W]=08:00:00 [P]=04:00:00)
  E=$(EST_H=2 WANDB_NOTES="$H: M part $part, 16 evaluations (item 47's checkpoints on S'', none / target), after check $T" \
    scripts/submit.sh --dependency=afterok:$T --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1 \
    --cpus-per-task=8 --mem=96G --time=${TL[$part]} --job-name=i133M$part \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="bash scripts/_item133_evals_20261218.sh M $part" < /dev/null | jid)
  [ -n "$E" ] || { echo "evaluation submission failed (check $T in)" >&2; exit 3; }
  RA=""
  if [ $part = P ]; then   # PandaSet-64 by rule A, as item 47 (afterany: a missing row is reported, the rest scored)
    RA=$(WANDB_NOTES="CPU only, no W&B: $H M PandaSet-64 rule A of the 16 rows of $E (analysis/item133_rule_a.py)" \
      scripts/submit.sh --dependency=afterany:$E --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 \
      --mem=32G --time=03:00:00 --job-name=i133rA --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="$SI python3 analysis/item133_rule_a.py --out $OUT/M/rule_a.json" < /dev/null | jid)
    [ -n "$RA" ] || { echo "rule A submission failed (evaluations $E in)" >&2; exit 3; }
  fi
  echo "item133 M $part: ${LC:+loader check $LC -> }check $T -> evaluations $E${RA:+ -> rule A $RA}"
  ;;
F/gate)
  room 1; mkdir -p $OUT/F
  PK=$(fcfg P 666); LK=$(fcfg L 666); A=arm_point_count_bins.py
  G=$(WANDB_NOTES="CPU only, no W&B: $H F count gate on the cropped clouds: P_K vs L_K in-grid points per 5-m bin, 300 frames each; exit 1 unless MATCHED, so no F row starts on DIFFER" \
    scripts/submit.sh --partition=a100,a6000_ada --cpus-per-task=4 --mem=48G --time=03:00:00 --job-name=i133Fgate \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="$SI python3 analysis/$A measure $PK 300 $OUT/F/k-fov-lattice.json && $SI python3 analysis/$A measure $LK 300 $OUT/F/k-fov-latcount.json && $SI python3 analysis/$A report $OUT/F/k-fov-lattice.json $OUT/F/k-fov-latcount.json 'KITTI cropped to the camera FOV, L_K vs P_K (item 133 F)' > $OUT/F/report_k_fov_latcount.md && $SI python3 analysis/$A gate $OUT/F/k-fov-lattice.json $OUT/F/k-fov-latcount.json" \
    < /dev/null | jid)
  [ -n "$G" ] || { echo "gate submission failed" >&2; exit 3; }
  echo "item133 F gate: $G"
  ;;
F/rows)
  shift 2; GATE=${1:?gate job}; shift; AFTER=""
  if [[ ${1:-} == after=* ]]; then AFTER=":${1#after=}"; shift; fi
  room $#
  GD=$(gate_dep "$GATE")   # empty once the controller has forgotten a gate that passed (seed 668, 2026-12-19)
  deps=$GD; [ -z "$AFTER" ] || deps="${deps:+$deps,}afterany$AFTER"
  dep=""; [ -z "$deps" ] || dep="--dependency=$deps"
  declare -A NOTE=([O]="O, the KITTI oracle" [P]="h^lat (P_K), training clouds thinned to nuScenes' scan pattern" \
                   [L]="h^eq (L_K), random thinning to P_K's in-grid count per 1.5-m bin" [C1]="h^den (C1 = R3), nuScenes' points per 1.5-m bin")
  for rs in "$@"; do
    split_rs "$rs"; cfg=$(fcfg $R $S); read -r tag run <<< "$(ftag $R $S)"
    [ -f "$cfg" ] || { echo "missing $cfg" >&2; exit 2; }
    extra=""; [ "$S" = 666 ] || extra="--seed $S"
    J=$(EST_H=10 WANDB_NOTES="$H: F row ${NOTE[$R]}, trained and scored inside KITTI's camera field of view (FOV_POINTS_ONLY in both blocks; thinning before the crop), seed $S, 1 GPU x 6, 152 epochs. lattice = L - P, density = O - C1 by seed; readings fixed in T05 item 133." \
      scripts/submit.sh $dep --kill-on-invalid-dep=yes --partition=a100,a6000_ada,a6000,rtx8000 --gres=gpu:1 --cpus-per-task=6 \
      --mem=96G --time=1-00:00:00 --job-name=i133F$R$S scripts/run_sourceonly_2gpu.sh $cfg $tag $run $extra < /dev/null | jid)
    [ -n "$J" ] || { echo "submission of $rs failed" >&2; exit 3; }
    echo "item133 F $rs: $J ($cfg, tag $tag, run $run$( [ -z "$extra" ] || echo ", $extra"))"
  done
  ;;
F/adabn)
  shift 2; DEPS=${1:?dependency jobs}; shift; room 1
  SPECS=()
  for x in "$@"; do
    split_rs "${x%%:*}"; job=${x##*:}; cfg=$(fcfg $R $S); read -r tag run <<< "$(ftag $R $S)"
    SPECS+=("$cfg:$job:${tag}_adabn")
  done
  E=$(EST_H=1 WANDB_NOTES="$H: F AdaBN evaluations of ${*}, full AdaBN on 1,000 strided frames of cropped KITTI TRAIN" \
    scripts/submit.sh --dependency=afterany:${DEPS//,/:} --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1 \
    --cpus-per-task=8 --mem=96G --time=03:00:00 --job-name=i133FA \
    --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
    --wrap="bash scripts/_item133_evals_20261218.sh F ${SPECS[*]}" < /dev/null | jid)
  [ -n "$E" ] || { echo "AdaBN submission failed" >&2; exit 3; }
  echo "item133 F AdaBN ($*): $E"
  ;;
*)
  sed -n 2,20p "$0" >&2; exit 2
  ;;
esac
