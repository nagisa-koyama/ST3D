#!/bin/bash
# experiments_md 20261003_05 §5 item 73 (design fixed 2026-11-29 01:52 JST, before any number; user approved 2026-11-29,
# 1 GPU per row as the reused oracle R1 29328 / 29603 (user ~02:02 JST)): training-time factor swaps on PandarGT (flash).
# Labelled ANALYSIS (PandaSet TRAIN labels train every row; nothing feeds a method).
#   c1 RANGE_KEEP density | p LATTICE_THIN | l LATTICE_COUNT | r5 pitch | r6 box scale (seed 666 only unless R6_SEED667=1:
#   the design adds 667 only if |term| >= 2) | r7 labelled range | r9 background halved | oi O^i (x, y, z, intensity
#   oracle, flash2flash-xyzi) | im the intensity swap on O^i (nuscenes2pandagt_rings)
#   r7r (item 88, T05 §5): the random label-drop twin of r7, as item 42c
# Every row: R1's recipe (115 epochs, 1 GPU, total batch 6 via the launcher, 10 CPUs, 150G as 29328), --seed, in-run
# evaluation on unperturbed flash val (in the cone), a6000_ada / a6000 only (the procedure check's GPU generation),
# node03 excluded. One rule-A CPU successor per call (afterany on that call's rows): flash, in the cone.
# Term = AP(R1, or O^i for im) - AP(row) at the same seed; readings in T05 item 73.
#
#   bash scripts/_item73_launch_20261129.sh <666|667> <row> [<row> ...]
set -euo pipefail
cd /home/koyama/code/ST3D/tools
D=cfgs/da-ieee-access-analysis/item73
RS=/home/koyama/data/item73/rulea
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
S=${1:?usage: _item73_launch_20261129.sh <666|667> <row> [<row> ...]}; shift
case $S in 666|667) ;; *) echo "seed must be 666 or 667" >&2; exit 2;; esac
[ $# -gt 0 ] || { echo "no rows given" >&2; exit 2; }
H="Item 73 (T05 §5, design fixed 2026-11-29 01:52 JST; user approved 2026-11-29), labelled ANALYSIS (PandaSet TRAIN labels), PandarGT as Fig. 1's fifth target"
cfg_of() {
  case $1 in
    c1) echo "$D/centerpoint-item73-c1-density.yaml|row 1, C1 density: RANGE_KEEP at nuScenes' in-cone points per range bin";;
    p)  echo "$D/centerpoint-item73-p-lattice.yaml|row 2, lattice P: nuScenes' 32-line x 0.332 deg lattice by geometry about the fitted PandarGT origin";;
    l)  echo "$D/centerpoint-item73-l-latcount.yaml|row 3, L: P's per-bin count at random (lattice term = L - P)";;
    r5) echo "$D/centerpoint-item73-r5-pitch.yaml|row 4, pitch: item 34a's nuScenes-minus-PandaSet slope about the fitted origin";;
    r6) echo "$D/centerpoint-item73-r6-labelsize.yaml|row 5, box scale: GT_DIM_SCALE Car 1.0135 / Pedestrian 0.8833";;
    r7) echo "$D/centerpoint-item73-r7-labelrange.yaml|row 6, labelled range: Car GT_IGNORE_BY_RANGE to nuScenes' in-cone histogram";;
    r7r) echo "$D/centerpoint-item73-r7r-labelrandom.yaml|item 88, R7r: Car GT_IGNORE_RANDOM at R7's kept share 0.0990 (count part O - R7r, range selectivity R7r - R7)";;
    r9) echo "$D/centerpoint-item73-r9-bg050.yaml|row 7, background halved: REGION_THIN background KEEP 0.5";;
    oi) echo "cfgs/da-ieee-access/centerpoint-pandaset-flash2flash-xyzi.yaml|row 8 oracle O^i: R1's recipe with intensity on both sides";;
    im) echo "$D/centerpoint-item73-imap.yaml|row 8 swap: O^i's recipe with training intensity mapped onto nuScenes' per ring (nuscenes2pandagt_rings)";;
    *) return 1;;
  esac
}
for R in "$@"; do
  cfg_of $R > /dev/null || { echo "unknown row $R" >&2; exit 2; }
  C=$(cfg_of $R); [ -f "${C%%|*}" ] || { echo "missing ${C%%|*}" >&2; exit 2; }
  if [ $R = r6 ] && [ $S = 667 ] && [ "${R6_SEED667:-0}" != 1 ]; then
    echo "r6 runs at seed 666 only; seed 667 is added only if its term reaches 2 AP (set R6_SEED667=1)" >&2; exit 2
  fi
done
N=$(( $# + 1 ))
# Slurm allows 20 submitted jobs per user; 2 stay free for the other sessions (semseg session's request, 2026-11-29 00:58).
Q=$(squeue -u koyama -h | wc -l)
[ $((Q + N)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need $N" >&2; exit 2; }
# 12 GPU jobs incl. pending (user 2026-11-03); evaluation jobs are exempt. Every training row here has a limit of a day or
# more and every evaluation job (item 71's 10 h one included) less than 12 h, so the limit tells them apart.
G=$(squeue -u koyama -h -o "%b %l" | awk '$1 ~ /gpu/ { n = split($2, t, ":"); if ($2 ~ /-/ || (n == 3 && t[1] + 0 >= 12)) c++ } END { print c + 0 }')
[ $((G + $#)) -le 12 ] || { echo "$G long GPU jobs in the queue; $# more exceed 12" >&2; exit 2; }
IDS=(); SPECS=()
for R in "$@"; do
  C=$(cfg_of $R); CFG=${C%%|*}; WHAT=${C#*|}
  REF="R1 (29328 / 29603)"; [ $R = im ] && REF="O^i at the same seed"
  NOTE="$H: $WHAT. Seed $S. Term = AP($REF) - AP(this row) at seed $S, Car BEV R40 IoU 0.7 on unperturbed flash val in the cone, rule A (CPU successor)."
  # O^i has no term of its own: it is row 8's reference (37841, seed 666, went in with the line above; T05 notes it)
  [ $R = oi ] && NOTE="$H: $WHAT. Seed $S. No term of its own: the reference of row 8's swap (term = AP(O^i) - AP(im) at seed $S), Car BEV R40 IoU 0.7 on unperturbed flash val in the cone, rule A (CPU successor)."
  ID=$(EST_H=12 WANDB_NOTES="$NOTE" scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=10 \
       --mem=150G --time=1-06:00:00 --exclude=node03 --job-name=i73$R${S#66} \
       scripts/run_sourceonly_2gpu.sh $CFG 20261129_item73 i73_${R}_s$S --seed $S < /dev/null | tee /dev/stderr | jid)
  [ -n "$ID" ] || { echo "submission of $R $S failed (${IDS[*]:-none} are in; submit their rule-A successor by hand)" >&2; exit 3; }
  IDS+=($ID); SPECS+=("${R}_s$S=$ID:115:1:true")
done
mkdir -p $RS
TAG=s${S}_$(IFS=_; echo "$*")
DEPS=$(IFS=:; echo "${IDS[*]}")
RR=$(WANDB_NOTES="CPU only, no W&B: item 73 (T05 §5) rule-A / as-scored rescoring on flash val in the cone, seed $S, rows $* (jobs ${IDS[*]})" \
  scripts/submit.sh --dependency=afterany:$DEPS --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 \
  --mem=24G --time=03:00:00 --job-name=i73ra${S#66} --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash analysis/pandaset_rule_a_of_jobs.sh $RS/rulea_$TAG.txt ${SPECS[*]}" < /dev/null | tee /dev/stderr | jid)
[ -n "$RR" ] || { echo "submission of the rule-A successor failed (${IDS[*]} are in; submit it by hand)" >&2; exit 3; }
echo "item73 seed $S: $(for i in "${!IDS[@]}"; do printf '%s=%s ' "${SPECS[$i]%%=*}" "${IDS[$i]}"; done)rule-A $RR -> $RS/rulea_$TAG.txt"
