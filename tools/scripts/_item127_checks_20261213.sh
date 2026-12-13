#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 127: CPU checks of P_L / L_L before any GPU row (the rows are chained afterok on this).
#   1. the v2-40 cache: replay passed (summary), 15,498 frames kept, kept rings inside HDL-32E's view on every frame;
#   2. P_L identity per platform (item121_p_check.py --block; Lyft-64 also L_L's RING_FOV_CUT identity), 48 frames each;
#   3. count match per platform: arm_point_count_bins.py measure P_L / L_L (300 frames) + report -> points MATCHED;
#   4. targets: the check JSONs (P_L vs unthinned) and the measure JSONs (boxes per frame, points per Car box).
# Outputs /home/koyama/data/item127/. Exit non-zero on any failure. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item127
mkdir -p $OUT
P=cfgs/da-ieee-access/centerpoint-ringpattern-v2-lyft2nuscenes.yaml
L=cfgs/da-ieee-access/centerpoint-global-recount-latcount-v2-lyft2nuscenes.yaml
C=cfgs/da-ieee-access-analysis/item127/centerpoint-lyft-nothinning-check.yaml
SUM=/home/koyama/data/lyft_rings/v2_40beam/summary_v2_40beam.json
/usr/bin/grep -q PENDING $P $L && { echo "the configs still hold PENDING hashes"; exit 2; }
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif"
echo "=== item127 checks on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD) ($(date '+%F %T'))"
fail=0
$RUN python3 - "$SUM" <<'PY' || fail=1
import json, sys
s = json.load(open(sys.argv[1]))
lo, hi = s['kept_lev_range_deg']
ok = all(s['replay'].values()) and s['exact_40'] == s['frames'] == 15498 and lo >= -30.67 and hi <= 10.67
print('check 1 cache: replay %s, %d / %d frames at 40, kept rings %.2f .. %.2f deg (HDL-32E -30.67 .. 10.67) -> %s'
      % (all(s['replay'].values()), s['exact_40'], s['frames'], lo, hi, 'PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
PY
$RUN python3 analysis/item121_p_check.py $P $C $OUT/p40_check.json --block LYFT_40BEAM --platform 40 --frames 48 \
  > $OUT/p40_check.txt 2>&1 && echo "check 2 LYFT_40BEAM identity PASS" || { echo "check 2 LYFT_40BEAM identity FAIL"; fail=1; }
$RUN python3 analysis/item121_p_check.py $P $C $OUT/p64_check.json --block LYFT_64BEAM --platform 64 --l_cfg $L --frames 48 \
  > $OUT/p64_check.txt 2>&1 && echo "check 2 LYFT_64BEAM identity (P_L and L_L) PASS" || { echo "check 2 LYFT_64BEAM identity FAIL"; fail=1; }
for B in LYFT_40BEAM LYFT_64BEAM; do
  $RUN python3 analysis/arm_point_count_bins.py measure $P 300 $OUT/p_$B.json $B > $OUT/measure_p_$B.log 2>&1 \
    || { echo "measure P_L $B failed"; fail=1; continue; }
  $RUN python3 analysis/arm_point_count_bins.py measure $L 300 $OUT/l_$B.json $B > $OUT/measure_l_$B.log 2>&1 \
    || { echo "measure L_L $B failed"; fail=1; continue; }
  $RUN python3 analysis/arm_point_count_bins.py report $OUT/p_$B.json $OUT/l_$B.json "item 127 $B" > $OUT/report_$B.md 2>&1
  line=$(/usr/bin/grep -E '^points: lattice / density' $OUT/report_$B.md)
  echo "check 3 $B: $line"
  echo "$line" | /usr/bin/grep -q -- '-> MATCHED' || fail=1
done
echo "=== item127 checks done, fail=$fail ($(date '+%F %T'))"
exit $fail
