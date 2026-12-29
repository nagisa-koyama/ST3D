"""tools/scripts/gate_dep.sh: the dependency term for a gate job, also after the controller has forgotten the job.

Why (experiments_md 20261003_05 §5 item 133 F, 2026-12-19 02:41 JST): the seed-668 watcher ran
`_item133_launch_20261218.sh F rows 40942 ...` nine hours after the gate 40942 had passed. The launcher always passed
`--dependency=afterok:40942`; the controller had dropped the job (MinJobAge 300 s), sbatch answered "Job dependency
problem", and no row was queued. Run from the repo root (container or host; stdlib only). Fake scontrol / sacct only:
nothing here can submit a job.
"""
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GATE_DEP = REPO / 'tools' / 'scripts' / 'gate_dep.sh'
LAUNCHER = REPO / 'tools' / 'scripts' / '_item133_launch_20261218.sh'


def _gate_dep(tmp_path, known, sacct_line, job='40942'):
    (tmp_path / 'scontrol').write_text('#!/bin/sh\nexit %d\n' % (0 if known else 1))
    (tmp_path / 'sacct').write_text('#!/bin/sh\n%s\n' % ('printf "%s\\n"' % sacct_line if sacct_line else 'true'))
    for f in ('scontrol', 'sacct'):
        (tmp_path / f).chmod(0o755)
    env = dict(os.environ, PATH='%s:%s' % (tmp_path, os.environ['PATH']))
    return subprocess.run(['bash', '-c', 'set -euo pipefail; source "%s"; D=$(gate_dep %s); echo "[$D]"' % (GATE_DEP, job)],
                          env=env, capture_output=True, text=True, timeout=30)


def test_a_known_gate_is_waited_on_with_afterok(tmp_path):
    p = _gate_dep(tmp_path, known=True, sacct_line='RUNNING|0:0')
    assert p.returncode == 0 and p.stdout.strip() == '[afterok:40942]'


def test_a_forgotten_gate_that_passed_needs_no_dependency(tmp_path):
    p = _gate_dep(tmp_path, known=False, sacct_line='COMPLETED|0:0')
    assert p.returncode == 0 and p.stdout.strip() == '[]', p.stderr


def test_a_forgotten_gate_that_failed_stops_the_launch(tmp_path):
    for line in ('FAILED|1:0', 'COMPLETED|1:0', 'CANCELLED by 2010|0:0', 'TIMEOUT|0:0', ''):
        p = _gate_dep(tmp_path, known=False, sacct_line=line)
        assert p.returncode != 0 and p.stdout == '' and 'gate_dep' in p.stderr, line


def test_the_launcher_takes_the_gate_term_from_gate_dep():
    # pre-fix: dep="--dependency=afterok:$GATE" whatever the controller knew
    text = LAUNCHER.read_text()
    assert 'afterok:$GATE' not in text
    assert 'source scripts/gate_dep.sh' in text and 'GD=$(gate_dep "$GATE")' in text
