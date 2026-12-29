#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 110: IA-SSD's lattice term L - P and density term O - C1 by range band of the box centre,
# item 98's x4 rows at seed 666 (Waymo / KITTI / Lyft-40), with CenterPoint's seed-666 rows (item 42a's no-AdaBN scorings)
# scored by the same code beside. CPU only: saved result.pkl files, no inference. ANALYSIS: target labels score only.
#
# Usage (from ST3D/tools, inside the container, in a CPU allocation):
#   MODE=gate  bash scripts/_item110_iassd_byrange_20261207.sh <waymo|kitti|lyft40>   # pooled (0, inf) only: the procedure check
#   MODE=score bash scripts/_item110_iassd_byrange_20261207.sh <waymo|kitti|lyft40>   # pooled and bands, then the reading
#   DRY=1 ...   prints the commands and the manifest listing (paths, logged values); scores nothing.
# WORKERS overrides the pool size (default: waymo 4, kitti 8, lyft40 6). Waymo needs about 25 GB per worker. One pooled Waymo
# scoring took about 2 h with 6 workers on 8 CPUs (38606, node02) and about 17 min with 2 on 4 (38626, node04).
# Outputs in /home/koyama/data/item110/:
#   manifest_<target>.json, <target>_gate.json (gate), <target>_score.json + <target>.txt / <target>.json (score).
# The manifest step fails (exit 1) if a scoring's log, result.pkl or logged value does not match T05's record.
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
T=${1:?usage: _item110_iassd_byrange_20261207.sh <waymo|kitti|lyft40>}
case "$T" in waymo) W=4 ;; kitti) W=8 ;; lyft40) W=6 ;; *) echo "item110: unknown target $T" >&2; exit 2 ;; esac
W=${WORKERS:-$W}
MODE=${MODE:-gate}
OUT=/home/koyama/data/item110
MAN=$OUT/manifest_$T.json
TOOL=analysis/item110_iassd_rings.py
mkdir -p "$OUT"
echo "=== item110 $T MODE=$MODE workers $W ($(date '+%F %T'), $(git -C /home/koyama/code/ST3D log -1 --format=%h)) ==="

if [ "${DRY:-0}" = 1 ]; then
  echo "[dry] python3 $TOOL manifest $MAN"
  python3 $TOOL manifest "$MAN" > /dev/null; echo "[dry] manifest exit $?"
  python3 $TOOL dry "$MAN" --target "$T"
  if [ "$MODE" = gate ]; then
    echo "[dry] python3 $TOOL gate $MAN $T $OUT/${T}_gate.json --workers $W"
  else
    echo "[dry] python3 $TOOL score $MAN $T $OUT/${T}_score.json --workers $W"
    echo "[dry] python3 $TOOL read $OUT/${T}_score.json --txt $OUT/$T.txt"
  fi
  exit 0
fi

python3 $TOOL manifest "$MAN" || { echo "item110: manifest check failed, nothing scored" >&2; exit 1; }
if [ "$MODE" = gate ]; then
  python3 $TOOL gate "$MAN" "$T" "$OUT/${T}_gate.json" --workers "$W"
  s=$?
elif [ "$MODE" = score ]; then
  python3 $TOOL score "$MAN" "$T" "$OUT/${T}_score.json" --workers "$W" && python3 $TOOL read "$OUT/${T}_score.json" --txt "$OUT/$T.txt"
  s=$?
else
  echo "item110: MODE must be gate or score" >&2; exit 2
fi
echo "=== item110 $T MODE=$MODE done: exit $s ($(date '+%F %T')) ==="
exit $s
