"""The second network's terms with the target's normalization statistics (experiments_md 20261226_01)."""
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import pcseg_seg_twin_adabn_read as R  # noqa: E402

PLAIN = {'R_gt': 50.0, 'a1': 45.0, 'a2': 45.0, 'b0': 49.0, 'b1': 44.0, 'R_64': 61.0, 'a3': 51.0, 'a4': 56.0}
ADA = {'R_gt': 50.0, 'a1': 46.0, 'a2': 47.5, 'b0': 49.0, 'b1': 48.0, 'R_64': 61.0, 'a3': 51.0, 'a4': 56.0}


def _write(tmp, plain=PLAIN, ada=ADA, **edit):
    for row in R.ROWS:
        for arm, v in (('target', plain), ('target_adabn', ada)):
            d = tmp / row / arm
            d.mkdir(parents=True, exist_ok=True)
            info = {'arm': arm, 'cfg': R.ROWS[row], 'epoch': 115, 'subset': False, 'device': R.DEVICE[row],
                    'adabn': {'frames': 1200, 'layers': 30, 'gap': {}} if arm == 'target_adabn' else None}
            info.update(edit.get(row, {}))
            (d / 'arm.json').write_text(json.dumps(info))
            (d / 'metrics.json').write_text(json.dumps({n: v[row] / 100 for n in R.VALUES.values()}
                                                       | {'seg_cone/points': 10 + R.DEVICE[row]}))
    return {r: {'seg': {k: plain[r] for k in R.VALUES}} for r in R.ROWS}


@pytest.mark.parametrize('share,text', [(1.05, 'more than half remains'), (0.6, 'more than half remains'),
                                        (0.5, 'one seed cannot tell'), (0.4, 'less than half remains'),
                                        (-0.2, 'less than half remains')])
def test_words(share, text):
    assert R.word(share) == text


def test_terms_are_taken_against_their_own_reference(tmp_path):
    out = R.read(str(tmp_path), _write(tmp_path))
    t = out['terms']['mean']
    assert out['checks']['passed']
    assert [round(t[f]['as_trained'], 6) for f in ('a1', 'a2', 'b1', 'a3', 'a4')] == [5, 5, 5, 10, 5]
    assert [round(t[f]['adabn'], 6) for f in ('a1', 'a2', 'b1', 'a3', 'a4')] == [4, 2.5, 1, 10, 5]
    assert out['readings'] == {'a1': 'more than half remains', 'a2': 'one seed cannot tell',
                               'b1': 'less than half remains', 'a3': 'more than half remains',
                               'a4': 'more than half remains'}


def test_nothing_is_read_when_a_check_fails(tmp_path):
    in_run = _write(tmp_path, ada=dict(ADA, R_64=62.5))                  # AdaBN moves an oracle on its own sensor
    assert 'terms' not in R.read(str(tmp_path), in_run)
    in_run = _write(tmp_path)
    in_run['a3']['seg']['mean'] += 0.1                                   # not the evaluation of the training run
    assert 'terms' not in R.read(str(tmp_path), in_run)


def test_another_rows_folder_is_refused(tmp_path):
    in_run = _write(tmp_path, a1={'cfg': 'p1x-gt-segonly'})
    with pytest.raises(RuntimeError, match='another evaluation'):
        R.read(str(tmp_path), in_run)


def test_the_runner_scores_the_rows_the_reader_reads():
    text = (ROOT / 'tools' / 'analysis' / 'pcseg_seg_twin_adabn.sh').read_text()
    rows = dict(re.findall(r'^(\w+) (p1x-\S+) \w{8}$', text, re.M))
    assert rows == R.ROWS
    for cfg in rows.values():
        assert os.path.isfile(ROOT / 'tools' / 'cfgs' / 'pcseg' / 'xtask' / (cfg + '.yaml'))
    base = '/home/koyama/data/wandb'
    if not os.path.isdir(base):
        pytest.skip('no W&B folder here')
    for row, cfg, run in re.findall(r'^(\w+) (p1x-\S+) (\w{8})$', text, re.M):          # the run trained that config
        d, = [x for x in os.listdir(base) if x.endswith('-' + run)]
        assert os.path.isfile(os.path.join(base, d, 'files', cfg + '.yaml')), row
