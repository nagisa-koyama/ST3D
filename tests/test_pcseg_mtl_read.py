"""The declared per-class reading of the multi-task rows, and how a job's run is found (experiments_md 20261211_01)."""
import os
import sys

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_mtl_read as R  # noqa: E402


@pytest.mark.parametrize('gain_map,gain_xyz,word', [
    (5.0, 1.0, 'supports'), (2.0, 0.0, 'supports'), (5.0, 4.0, 'helps'), (2.5, 0.6, 'helps'), (1.9, -4.0, 'no sign'),
    (-1.9, 0.0, 'no sign'), (-2.0, 0.0, 'cost'), (-5.0, -9.0, 'cost')])
def test_reading(gain_map, gain_xyz, word):
    r = R.reading({'det_xyz': 30.0, 'joint_xyz': 30.0 + gain_xyz, 'det_map': 32.0, 'joint_map': 32.0 + gain_map})
    assert word in r['reading']
    assert r['difference'] == pytest.approx(gain_map - gain_xyz)


def test_run_dir(tmp_path):
    line = 'wandb: Run data is saved locally in /storage/wandb/run-20261211_000000-%s\n'
    (tmp_path / 'error_1_x.txt').write_text(line % 'abc' + 'pcseg multi-task finished: training\n' + line % 'abc')
    (tmp_path / 'error_2_x.txt').write_text(line % 'abc')
    (tmp_path / 'error_3_x.txt').write_text(line % 'abc' + line % 'abd' + 'pcseg multi-task finished\n')
    assert R.run_dir(1, str(tmp_path)).endswith('/run-20261211_000000-abc/files')
    for j in (2, 3, 4):                                             # unfinished, two runs, no log
        with pytest.raises(RuntimeError):
            R.run_dir(j, str(tmp_path))


def test_late_cosine_starts_at_the_second_half():
    rows = [{'epoch': e, 'grad/cos': 1.0 if e + 1 < R.LATE else -1.0, 'loss_det': 0.} for e in range(115)]
    assert R.late_cosine(rows) == {'grad/cos': -1.0}
    assert R.late_cosine([{'epoch': 114, 'loss_det': 0.}]) is None    # detection only


def test_a_row_must_have_trained_its_own_config(tmp_path):
    (tmp_path / 'p64-gt-joint-map.yaml').write_text('')
    (tmp_path / 'config.yaml').write_text('')
    R.check_config('joint_map', str(tmp_path))
    with pytest.raises(RuntimeError):
        R.check_config('joint_xyz', str(tmp_path))
    for cfg in R.ROWS.values():
        assert os.path.exists(os.path.join(TOOLS, 'cfgs/pcseg/mtl', cfg + '.yaml'))
