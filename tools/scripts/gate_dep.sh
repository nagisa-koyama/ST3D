# Sourced by launchers.  gate_dep <job> prints the sbatch dependency term that holds a job until <job> has succeeded.
#
# While the controller still knows <job> it prints "afterok:<job>". The controller forgets a finished job after MinJobAge
# (300 s on this cluster), and sbatch then refuses afterok on it with "Job dependency problem": item 133 F seed 668 was
# submitted 9 h after its gate 40942 had passed, and nothing was queued (2026-12-19 02:41 JST). For a forgotten job it
# therefore reads sacct: COMPLETED with exit 0:0 prints nothing (no dependency needed); anything else fails.
gate_dep() {
  local job=${1:?gate job} st
  if scontrol show job "$job" > /dev/null 2>&1; then echo "afterok:$job"; return 0; fi
  st=$(sacct -j "$job" -X -n -P -o State,ExitCode 2>/dev/null) || st=""
  [ "$st" = "COMPLETED|0:0" ] && return 0
  echo "gate_dep: job $job is no longer known to the controller and sacct reads '${st:-nothing}', not COMPLETED|0:0" >&2
  return 1
}
