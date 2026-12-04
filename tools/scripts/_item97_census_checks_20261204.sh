#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 97 step 1, CPU part (design fixed in T05 before any number): rule PB's eval budget for
# the Waymo-val twin (points entering the budget step on 1,000 strided Waymo TRAIN frames, evaluation mode; val described
# beside, never setting a value), then checks 1-2 of analysis/item97_checks.py (config identity, loader identity on 40 val
# frames). Check 3 (the census value written into the config) runs after the value is written.
# CPU only, from ST3D/tools inside the container:  bash scripts/_item97_census_checks_20261204.sh   Do not edit while it runs.
set -u
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access-analysis/item97/iassd-pb-evalonly-on-waymo.yaml
D=/home/koyama/data/item97
echo "=== item97 census on $(hostname), ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), $(date '+%F %T') ==="
for sp in train val; do
  python3 analysis/iassd_pb_budget_census.py --cfg_file $CFG --block DATA_CONFIG_TAR --split $sp --frames 1000 --workers 8 \
    --out $D/census_twin_DATA_CONFIG_TAR_$sp.json 2>&1 | /usr/bin/grep -v 'is loaded' || exit 1
done
python3 analysis/item97_checks.py --frames 40 2>&1 | /usr/bin/grep -v 'is loaded'
exit ${PIPESTATUS[0]}
