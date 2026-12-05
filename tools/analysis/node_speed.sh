#!/bin/bash
# Single-core speed and clock of the node this runs on (experiments_md 20261003_14; user 2026-12-05 「プロファイリングして
# 高速化すれば実験効率があがる」). node01 was found pinned at 800 MHz under load on 2026-12-05 while node04 (same CPU) ran
# its job's cores at 3600 MHz; this checks every node the same way, one 1-CPU job per node:
#
#   for n in node01 node02 ...; do WANDB_NOTES="CPU only, no W&B: node speed" scripts/submit.sh --nodelist=$n \
#       --partition=<its partition> --cpus-per-task=1 --mem=2G --time=00:05:00 --job-name=nspeed \
#       --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --wrap="bash analysis/node_speed.sh"; done
#
# Prints one line: node, CPU model, the clock of this job's core while a busy loop runs on it, the mean clock of all
# cores, load average, and the seconds of a fixed single-thread Python + numpy workload (lower is faster).
set -u
core=$(awk '{print $39}' /proc/self/stat)
( end=$((SECONDS + 4)); while [ $SECONDS -lt $end ]; do :; done ) &
sleep 3
own=$(( $(cat /sys/devices/system/cpu/cpu${core}/cpufreq/scaling_cur_freq 2>/dev/null || echo 0) / 1000 ))
all=$(awk '{s += $1; n++} END {printf "%.0f", s / n / 1000}' /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null)
wait
t=$(OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 singularity exec \
    /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 -c "
import time, numpy as np
rng = np.random.default_rng(0); p = rng.normal(size=(400000, 3)); t0 = time.time()
for k in range(30):
    c, s = np.cos(k * 0.1), np.sin(k * 0.1)
    q = p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); m = (np.abs(q) < 1.0).all(1); p[m] *= 1.0001
x = 0
for i in range(3000000):
    x += i % 7
print('%.2f' % (time.time() - t0))")
model=$(lscpu | sed -n 's/^Model name: *//p' | head -1)
echo "NODESPEED node=$(hostname -s) model=\"$model\" core${core}_busy_MHz=$own all_cores_mean_MHz=$all load=$(cut -d' ' -f1 /proc/loadavg) bench_s=$t"
