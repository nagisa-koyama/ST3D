"""tools/scripts/_resume_timeout_row_20261203.sh, run with DRY=1 on a fake row (CPU, no GPU, no Slurm).

The bug (2026-12-06): the script found the row's checkpoint directory through checkpoint_epoch_1. A row trained past
--max_ckpt_save_num epochs has rotated epoch 1 out (38237 kept epochs 11-110 of 115), so its resume 38284 died at start
("checkpoint_epoch_1.pth does not exist") and nothing was resumed. test_first_epochs_rotated_out fails on the pre-fix script.
"""
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'scripts' / '_resume_timeout_row_20261203.sh'
RUN = 'run-20261203_171753-k3ftp0ly'


def make_row(tmp, epochs, sizes=None, job='111', log_run=True):
    tools, data = tmp / 'tools', tmp / 'data'
    (tools / 'logs').mkdir(parents=True)
    (tools / 'cfgs').mkdir()
    (tools / 'cfgs' / 'row.yaml').write_text('x: 1\n')
    line = 'wandb: Run data is saved locally in /storage/wandb/%s\r\n' % RUN if log_run else 'no run line\n'
    (tools / 'logs' / ('error_%s_row.txt' % job)).write_text('start\r' + line + 'train ...\r\n')
    ck = data / 'wandb' / RUN / 'files' / 'ckpt'
    ck.mkdir(parents=True)
    for e in epochs:
        (ck / ('checkpoint_epoch_%d.pth' % e)).write_bytes(b'0' * (sizes or {}).get(e, 100))
    return tools, data


def run(tools, data, *extra, job='111', final=115):
    env = dict(os.environ, ST3D_TOOLS=str(tools), ST3D_DATA_ROOT=str(data), DRY='1')
    return subprocess.run(['bash', str(SCRIPT), job, str(final), 'cfgs/row.yaml', 'tag', 'name', *extra],
                          env=env, capture_output=True, text=True)


def test_first_epochs_rotated_out(tmp_path):
    tools, data = make_row(tmp_path, range(11, 111))
    r = run(tools, data, '--seed', '666')
    assert r.returncode == 0, r.stderr
    cmd = r.stdout.strip().splitlines()[-1]
    assert '--ckpt /storage/wandb/%s/files/ckpt/checkpoint_epoch_110.pth --seed 666' % RUN in cmd
    assert str(data) not in cmd  # a container path, never the host one


def test_epoch_ordering_is_numeric(tmp_path):
    tools, data = make_row(tmp_path, [1, 2, 9, 10])
    r = run(tools, data)
    assert r.returncode == 0, r.stderr
    assert 'checkpoint_epoch_10.pth' in r.stdout.strip().splitlines()[-1]


def test_truncated_last_checkpoint_is_skipped(tmp_path):
    tools, data = make_row(tmp_path, [5, 6], sizes={5: 100, 6: 10})
    r = run(tools, data)
    assert r.returncode == 0, r.stderr
    assert 'checkpoint_epoch_5.pth' in r.stdout.strip().splitlines()[-1]
    assert 'smaller than' in r.stdout


def test_final_epoch_present_means_nothing_to_resume(tmp_path):
    tools, data = make_row(tmp_path, range(16, 116))
    r = run(tools, data)
    assert r.returncode == 0, r.stderr
    assert 'nothing to resume' in r.stdout and '--ckpt' not in r.stdout


@pytest.mark.parametrize('epochs,log_run', [([], True), ([3], False)])
def test_no_checkpoint_or_no_run_line_fails_loudly(tmp_path, epochs, log_run):
    tools, data = make_row(tmp_path, epochs, log_run=log_run)
    r = run(tools, data)
    assert r.returncode == 2
    assert 'resume of 111' in r.stderr


def test_set_stays_last(tmp_path):
    tools, data = make_row(tmp_path, [7])
    r = run(tools, data, '--seed', '667', '--set', 'A', '1')
    cmd = r.stdout.strip().splitlines()[-1]
    assert cmd.endswith('--ckpt /storage/wandb/%s/files/ckpt/checkpoint_epoch_7.pth --seed 667 --set A 1' % RUN)
