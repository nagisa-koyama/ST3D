#!/bin/bash
# Probe a RUNNING job from inside its own allocation, without a new job: what limits its speed?
# (experiments_md 20261003_14 §2; user 2026-12-05 「どこに時間がかかっているのだろうか」)
#
#   bash analysis/job_probe.sh <jobid> [seconds]        (run on the master; it enters the job with srun --overlap)
#
# Over one window (default 20 s) it reads, for the job's cgroup only (other jobs on the node excluded):
#   cores used = delta cpu.stat usage_usec / window, against the job's cpuset; CPU / IO / memory pressure (PSI some avg10);
#   bytes read by the job's processes (/proc/<pid>/io rchar: NFS and page-cache reads included);
#   GPU utilisation and power per GPU of the job (nvidia-smi, 1 s samples);
#   the five busiest processes by CPU over the window.
# One line of key=value pairs, then the processes.
set -u
J=${1:?jobid}
W=${2:-20}
exec timeout $((W + 40)) srun --jobid="$J" --overlap --ntasks=1 bash -c '
W='"$W"'
self=$(awk -F: "{print \$3}" /proc/self/cgroup)
cg=/sys/fs/cgroup$(echo "$self" | sed -E "s#(/job_[0-9]+).*#\1#")
ncpu=$(python3 -c "import sys; s=sys.argv[1]; print(sum((int(b)-int(a)+1) if \"-\" in r else 1 for r in s.split(\",\") for a,_,b in [r.partition(\"-\")]))" "$(cat $cg/cpuset.cpus.effective)" 2>/dev/null || echo "?")
pids() { cat $(find "$cg" -name cgroup.procs) 2>/dev/null | sort -u | grep -v -x -F -f <(cat /sys/fs/cgroup$self/cgroup.procs; echo $$); }
rchar() { s=0; for p in $(pids); do r=$(awk "/^rchar/{print \$2}" /proc/$p/io 2>/dev/null); s=$((s + ${r:-0})); done; echo $s; }
ticks() { for p in $(pids); do awk -v p=$p "{print p, \$14 + \$15, \$2}" /proc/$p/stat 2>/dev/null; done; }
u1=$(awk "/usage_usec/{print \$2}" $cg/cpu.stat); r1=$(rchar); ticks > /tmp/probe_t1.$$
nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits -l 1 > /tmp/probe_g.$$ & G=$!
sleep "$W"
kill $G 2>/dev/null
u2=$(awk "/usage_usec/{print \$2}" $cg/cpu.stat); r2=$(rchar); ticks > /tmp/probe_t2.$$
cores=$(awk -v a=$u1 -v b=$u2 -v w=$W "BEGIN{printf \"%.1f\", (b-a)/1e6/w}")
mb=$(awk -v a=$r1 -v b=$r2 -v w=$W "BEGIN{printf \"%.0f\", (b-a)/1e6/w}")
psi() { awk "/^some/{split(\$2,a,\"=\"); print a[2]}" $cg/$1.pressure 2>/dev/null; }
gpu=$(awk -F", " "{u[\$1]+=\$2; p[\$1]+=\$3; m[\$1]=\$4; k[\$1]++} END{for (g in u) printf \"gpu%s=%.0f%%/%.0fW/%.0fGiB \", g, u[g]/k[g], p[g]/k[g], m[g]/1024}" /tmp/probe_g.$$)
echo "node=$(hostname -s) cpus=$ncpu cores_used=$cores read_MBps=$mb psi_cpu=$(psi cpu) psi_io=$(psi io) psi_mem=$(psi memory) $gpu"
join <(sort /tmp/probe_t1.$$) <(sort /tmp/probe_t2.$$) | awk -v w=$W "{printf \"%.0f %s\n\", (\$4-\$2)/w, \$3}" | sort -rn | head -5 | awk "{printf \"  %s%% %s\n\", \$1, \$2}"
rm -f /tmp/probe_t1.$$ /tmp/probe_t2.$$ /tmp/probe_g.$$
'
