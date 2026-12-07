#!/usr/bin/env bash
# Item 98 phase 3, the PandaSet rows' CPU work in ONE Slurm CPU job (experiments_md 20261003_05 §5 item 98): rule-PB censuses
# (episodes/20261024_05 §1-§2), IA-SSD target dumps and padding checks (bug_prevention_checklist rules 4, 8), the
# calibration check and the config checks for the x4 PandarGT and Pandar64 P / L / C1 rows. A copy of scripts/_item98_kitti_cpu_20261207.sh
# with two changes: its outputs go to /home/koyama/data/item98/phase4_pandaset_cpu, and the done list is per queue file
# ($OUT/done_<queue name>.txt), so two jobs (PandarGT, Pandar64) can run beside each other; the censuses share $OUT/census.
# A `pytest` task kind runs tests from the repo root. It runs INSIDE the container (the job's --wrap is
# `singularity exec ... bash -c 'bash scripts/_item98_pandaset_cpu_20261207.sh <queue> <workers>'`).
#
# The job works through a QUEUE FILE, one task per line, and polls it for new lines (every 60 s), so tasks that need the
# censuses' budgets are appended once those are in the configs. A line is `<kind> <args...>`:
#   census  <cfg> <block> <split>       -> analysis/iassd_pb_budget_census.py, 1,000 strided frames, $OUT/census/<tag>.json
#   dump    <cfg> [target_dump args]    -> analysis/iassd_target_dump.py
#   padding <cfg> [padding_check args]  -> analysis/iassd_padding_check.py
#   py      <script> [args]             -> any python3 tool (checks)
#   pytest  <test files and args>       -> python3 -m pytest from the repo root
#   END                                 -> stop once every earlier line has run
# Each finished line is appended to $OUT/done_<queue name>.txt with its exit code. Lines are read in order and never re-run.
# One thread per worker (OMP/MKL 1), as the census jobs 30387 / 30388 / 38485 / 38512. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
Q=${1:?queue file}
W=${2:-8}
OUT=/home/koyama/data/item98/phase4_pandaset_cpu
mkdir -p "$OUT/census"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== $(date '+%Y-%m-%d %H:%M %Z') on $(hostname), job ${SLURM_JOB_ID:-none}, census tool md5 $(md5sum analysis/iassd_pb_budget_census.py | cut -c1-12), dump $(md5sum analysis/iassd_target_dump.py | cut -c1-12), padding $(md5sum analysis/iassd_padding_check.py | cut -c1-12) ==="
run() { "$@" 2>&1 | /usr/bin/grep -v 'is loaded\|alloc_conf_guard'; return "${PIPESTATUS[0]}"; }
task() {
    local kind=$1; shift
    case "$kind" in
    census) local tag; tag=$(basename "$1" .yaml)__$2__$3
            run python3 analysis/iassd_pb_budget_census.py --cfg_file "$1" --block "$2" --split "$3" --frames 1000 \
                --workers "$W" --out "$OUT/census/$tag.json" ;;
    dump)    run python3 analysis/iassd_target_dump.py --cfg_file "$@" ;;
    padding) run python3 analysis/iassd_padding_check.py --cfg_file "$@" ;;
    py)      run python3 "$@" ;;
    pytest)  ( cd /home/koyama/code/ST3D && run python3 -m pytest -q -p no:cacheprovider "$@" ) ;;
    *) echo "unknown task kind $kind"; return 2 ;;
    esac
}
n=0
while true; do
    line=$(sed -n "$((n + 1))p" "$Q")
    if [ -z "$line" ]; then sleep 60; continue; fi
    n=$((n + 1))
    case "$line" in \#*) continue ;; esac
    [ "$line" = END ] && break
    echo "### $(date '+%H:%M:%S') [$n] $line"
    # shellcheck disable=SC2086
    task $line
    rc=$?
    echo "### $(date '+%H:%M:%S') [$n] exit $rc"
    echo "$(date '+%F %T') rc=$rc $line" >> "$OUT/done_$(basename "$Q" .txt).txt"
done
echo "### queue done $(date '+%H:%M:%S')"
