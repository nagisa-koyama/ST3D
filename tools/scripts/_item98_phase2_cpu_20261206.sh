#!/usr/bin/env bash
# Item 98 phase 2 CPU work in ONE Slurm CPU job (experiments_md 20261003_05 §5 item 98; the queue holds one free submit slot):
# rule-PB censuses (episodes/20261024_05 §1-§2), IA-SSD target dumps and padding checks (bug_prevention_checklist rules 4,
# 8) for the new x4 configs: Waymo L, then the Lyft-40, Lyft-64, Pandar64 and PandarGT oracles.
#
# The job works through a QUEUE FILE, one task per line, and polls it for new lines, so blocks prepared later join the
# same job. A line is `<kind> <args...>`:
#   census  <cfg> <block> <split>       -> analysis/iassd_pb_budget_census.py, 1,000 strided frames, $OUT/census/<tag>.json
#   dump    <cfg> [target_dump args]    -> analysis/iassd_target_dump.py
#   padding <cfg> [padding_check args]  -> analysis/iassd_padding_check.py
#   py      <script> [args]             -> any python3 tool (checks, config writers)
#   END                                 -> stop once every earlier line has run
# Each finished line is appended to $OUT/done.txt with its exit code. Lines are read in order and never re-run.
# One thread per worker (OMP/MKL 1), as the census jobs 30387 / 30388.
#   sbatch ... --wrap="bash scripts/_item98_phase2_cpu_20261206.sh <queue file> <workers>"
# Do not edit while a job runs it; append to the queue file instead.
set -u
cd /home/koyama/code/ST3D/tools
Q=${1:?queue file}
W=${2:-8}
OUT=/home/koyama/data/item98/phase2_cpu
mkdir -p "$OUT/census"
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== $(date '+%Y-%m-%d %H:%M %Z') on $(hostname), job ${SLURM_JOB_ID:-none}, ST3D $(git -C /home/koyama/code/ST3D rev-parse --short HEAD), census tool md5 $(md5sum analysis/iassd_pb_budget_census.py | cut -c1-12) ==="
in_sif() { singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D "$SIF" \
    bash -c "cd /home/koyama/code/ST3D/tools && $*" 2>&1 | /usr/bin/grep -v 'is loaded\|alloc_conf_guard'; return "${PIPESTATUS[0]}"; }
task() {
    local kind=$1; shift
    case "$kind" in
    census) local tag; tag=$(basename "$1" .yaml)__$2__$3
            in_sif python3 analysis/iassd_pb_budget_census.py --cfg_file "$1" --block "$2" --split "$3" --frames 1000 \
                --workers "$W" --out "$OUT/census/$tag.json" ;;
    dump)    in_sif python3 analysis/iassd_target_dump.py --cfg_file "$@" ;;
    padding) in_sif python3 analysis/iassd_padding_check.py --cfg_file "$@" ;;
    py)      in_sif python3 "$@" ;;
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
    echo "$(date '+%F %T') rc=$rc $line" >> "$OUT/done.txt"
done
echo "### queue done $(date '+%H:%M:%S')"
