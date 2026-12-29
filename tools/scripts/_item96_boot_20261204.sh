#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 96 A2 / A3 (the paper session, relaying its user 「2実施」, 2026-12-04; design fixed in
# T05 before any number): item 82's paired frame bootstrap (B = 1,000, draw seed 20261202, unchanged) on
#   K   KITTI's lattice / density cells at three seeds, as scored (seed-668 rows of item 91);
#   KA  the same cells under full AdaBN at three seeds (needs item 96 A1's job id as $2);
#   G   PandarGT's count part O - R7r, selectivity R7r - R7 and box scale O - R6 at two seeds (item 88 / 88b), frame and
#       sequence intervals.
# CPU only, inside the container from ST3D/tools:  bash scripts/_item96_boot_20261204.sh <K|KA|G> [A1_JOB]
# Rows already scored by item 82 are copied (never recomputed) into item 96's own output dirs, so item 82's files stay.
# Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
B82=/home/koyama/data/item82/out/rows
OUT=/home/koyama/data/item96
T=analysis/item82_bootstrap.py
part=${1:?usage: _item96_boot_20261204.sh <K|KA|G> [A1_JOB]}
case "$part" in
  K)
    D=$OUT/kitti3; mkdir -p $D/rows
    for k in O P L C1; do for s in 666 667; do cp -n $B82/KITTI__${k}__$s.npz $D/rows/; done; done
    python3 $T rows $D $OUT/manifest_kitti668_asscored.json --seeds 668 --only KITTI || exit 1
    for ab in "L P" "C1 P" "O C1" "C1 L"; do
      for ss in 666,667 666,667,668; do python3 $T seeds $D KITTI $ab $ss; done
    done | tee $D/kitti_three_seeds_asscored.txt
    ;;
  KA)
    J=${2:?KA needs item 96 A1 job id}
    D=$OUT/kitti3; mkdir -p $D/rows
    for k in O P L C1; do for s in 666 667; do cp -n $B82/KITTI__A_${k}__$s.npz $D/rows/; done; done
    python3 analysis/item96_manifests.py adabn $J $OUT/manifest_kitti668_adabn.json || exit 1
    python3 $T rows $D $OUT/manifest_kitti668_adabn.json --seeds 668 --only KITTI || exit 1
    for ab in "A:L A:P" "A:C1 A:P" "A:O A:C1"; do
      for ss in 666,667 666,667,668; do python3 $T seeds $D KITTI $ab $ss; done
    done | tee $D/kitti_three_seeds_adabn.txt
    ;;
  G)
    D=$OUT/pandargt; mkdir -p $D/rows
    cp -n $B82/PandarGT__*.npz $D/rows/
    python3 $T rows $D --item73 --only PandarGT || exit 1
    for ab in "O R7r" "R7r R7" "O R7" "O R6"; do python3 $T seeds $D PandarGT $ab 666,667; done | tee $D/pandargt_item88.txt
    ;;
  *) echo "unknown part $part" >&2; exit 2 ;;
esac
