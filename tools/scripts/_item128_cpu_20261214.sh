#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 128 (the paper session's requests 2 and 3, 2026-12-14; design fixed 17:18 JST): CPU only.
#   supervision: item 92's tool on Lyft-64 (O 31976, P_L64 39935, L_L64 39937, C1 31977; 1,000 strided TRAIN frames,
#                augmentation off), the four rows as parallel processes, then the table. Output /home/koyama/data/item92/out_lyft64.
#   boot:        the Lyft-64 lattice manifest (item128_lyft64_manifest.py), item 82's rows (--only Lyft-64) and cells.
#                Output /home/koyama/data/item82/out_lyft64_lattice (item 82's own output untouched).
# Usage (inside a Slurm CPU job): bash scripts/_item128_cpu_20261214.sh <supervision|boot>. Do not edit while a job runs it.
set -u
STAGE=${1:?supervision or boot}
cd /home/koyama/code/ST3D/tools
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
echo "=== item128 $STAGE on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD) ($(date '+%F %T'))"
case $STAGE in
supervision)
  OUT=/home/koyama/data/item92/out_lyft64
  mkdir -p $OUT/logs
  P=()
  for r in O P L C1; do
    $RUN python analysis/item92_supervision.py measure Lyft-64 $OUT --rows $r > $OUT/logs/Lyft-64__$r.log 2>&1 &
    P+=($!)
  done
  F=0
  for p in "${P[@]}"; do wait $p || F=$((F+1)); done
  echo "rows with a problem or an error: $F"
  $RUN python analysis/item92_supervision.py table $OUT $OUT/item128_supervision_lyft64.json > $OUT/item128_supervision_lyft64.txt 2>&1
  cat $OUT/item128_supervision_lyft64.txt
  [ $F -eq 0 ];;
boot)
  OUT=/home/koyama/data/item82/out_lyft64_lattice
  mkdir -p $OUT
  $RUN python analysis/item128_lyft64_manifest.py $OUT/manifest_lyft64_lattice.json || { echo "manifest failed"; exit 3; }
  $RUN python analysis/item82_bootstrap.py rows $OUT $OUT/manifest_lyft64_lattice.json --only Lyft-64
  R=$?
  $RUN python analysis/item82_bootstrap.py cells $OUT
  echo "rows exit $R"
  [ $R -eq 0 ];;
*) echo "unknown stage" >&2; exit 2;;
esac
echo "=== item128 $STAGE done ($(date '+%F %T'))"
