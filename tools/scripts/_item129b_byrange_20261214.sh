#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 129 (b): the lattice term L - P by range band at seed 667 (IA-SSD item 118's x4 rows,
# CenterPoint item 42a's seed-667 no-AdaBN scorings) on Waymo / KITTI / Lyft-40, read with item 110's seed-666 bands.
# CPU only: saved result.pkl files, no inference. ANALYSIS: target labels score only.
#
# Usage (from ST3D/tools, inside the container, in a CPU allocation):
#   bash scripts/_item129b_byrange_20261214.sh <waymo|kitti|lyft40>
# Steps: the seed-667 manifest (analysis/item129_byrange_s667.py manifest; exit 1 unless every scoring is found, its result.pkl
# exists and its logged value matches item 118's / item 42a's record), item 110's `score` on it (pooled and bands, item 110's
# gate inside), then `read2` against item 110's seed-666 score file. WORKERS overrides the pool size (default: waymo 4,
# kitti 6, lyft40 4; Waymo needs about 25 GB per worker).
# Outputs in /home/koyama/data/item129/: manifest_s667.json, <target>_s667_score.json, <target>_twoseed.txt / .json.
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
T=${1:?usage: _item129b_byrange_20261214.sh <waymo|kitti|lyft40>}
case "$T" in waymo) W=4 ;; kitti) W=6 ;; lyft40) W=4 ;; *) echo "item129b: unknown target $T" >&2; exit 2 ;; esac
W=${WORKERS:-$W}
OUT=/home/koyama/data/item129
MAN=$OUT/manifest_s667_$T.json
S666=/home/koyama/data/item110/${T}_score.json
mkdir -p "$OUT"
echo "=== item129b $T workers $W ($(date '+%F %T'), $(hostname), $(git -C /home/koyama/code/ST3D log -1 --format=%h)) ==="
[ -s "$S666" ] || { echo "item129b: no seed-666 score file $S666" >&2; exit 1; }
python3 analysis/item129_byrange_s667.py manifest "$MAN" || { echo "item129b: manifest check failed, nothing scored" >&2; exit 1; }
python3 analysis/item110_iassd_rings.py score "$MAN" "$T" "$OUT/${T}_s667_score.json" --workers "$W" \
  && python3 analysis/item129_byrange_s667.py read2 "$S666" "$OUT/${T}_s667_score.json" --txt "$OUT/${T}_twoseed.txt"
s=$?
echo "=== item129b $T done: exit $s ($(date '+%F %T')) ==="
exit $s
