"""CPU tests for tools/analysis/item150_pl_indicators.py (experiments_md T05 §5 item 150): Car counts per frame by score
level over passes of both formats, the two indicators, rank correlation, separation and the held-out prediction."""
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item150_pl_indicators as I  # noqa: E402


def _box(label, score):
    return [0, 0, 0, 4, 2, 1.5, 0, label, score]


def _write(d, frames, fmt='ps', run='abcd1234'):
    os.makedirs(d, exist_ok=True)
    if fmt == 'ps':
        data = {k: {'gt_boxes': np.array(v, np.float32).reshape(-1, 9)} for k, v in frames.items()}
        pickle.dump(data, open(os.path.join(d, 'ps_label_e0.pkl'), 'wb'))
        log = 'generate.log'
    else:
        data = {k: {'pred': np.array(v, np.float32).reshape(-1, 9), 'gt': None} for k, v in frames.items()}
        pickle.dump(data, open(os.path.join(d, 'rule_b_pass.pkl'), 'wb'))
        log = 'rule_b.log'
    open(os.path.join(d, log), 'w').write('==> Loading parameters from checkpoint /storage/wandb/run-20261010_193142-%s'
                                          '/files/ckpt/checkpoint_epoch_7.pth to GPU\n' % run)


def test_counts_take_car_only_by_score_over_both_formats_and_frames(tmp_path):
    a, b = str(tmp_path / 'a'), str(tmp_path / 'b')
    _write(a, {'f1': [_box(1, 0.9), _box(1, 0.3), _box(2, 0.95), _box(1, 0.1)], 'f2': []})
    _write(b, {('s', 0): [_box(1, 0.6), _box(-1, 0.55)]}, fmt='rb')     # a negative (ignore) Car label counts as Car
    c = I.counts([a, b])
    assert c['frames'] == 3
    assert np.isclose(c['c0.2'], 4 / 3) and np.isclose(c['c0.5'], 3 / 3)
    assert I.pass_teacher(a) == {'abcd1234'} and I.pass_teacher(b) == {'abcd1234'}


def test_indicators():
    ind = I.indicators({'c0.2': 10.0, 'c0.5': 4.0}, {'c0.2': 8.0, 'c0.5': 6.0})
    assert np.isclose(ind['J1'], (4 / 10) / (6 / 8)) and np.isclose(ind['J2'], 4 / 6)


def test_spearman_ranks_and_ties():
    assert I.spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == 1.0
    assert I.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == -1.0
    assert I.spearman([1, 1, 1], [1, 2, 3]) is None
    assert I.ranks([3.0, 1.0, 3.0]).tolist() == [1.5, 0.0, 1.5]


def test_separation_and_prediction():
    w = ['present', 'present', 'level', 'level']
    assert I.separation([5, 6, 1, 2], w) == (True, 'high', 3.5)
    assert I.separation([1, 2, 5, 6], w) == (True, 'low', 3.5)
    assert I.separation([1, 6, 2, 5], w) == (False, None, None)
    assert I.separation([1, 2, 2, 0], w) == (False, None, None)            # a tie is not strict
    assert I.predict(4.0, 'high', 3.5) == 'present' and I.predict(3.0, 'high', 3.5) == 'level'
    assert I.predict(3.0, 'low', 3.5) == 'present' and I.predict(4.0, 'low', 3.5) == 'level'


def test_words_and_recorded_differences():
    assert I.word(2.0) == 'present' and I.word(1.99) == 'level' and I.word(-2.0) == 'lowers'
    d = {n: round(p['PL'] - p['T'], 2) for n, p in I.PAIRS.items()}
    assert d == {'N->K': 2.93, 'N->W': 4.10, 'L->N': 11.42, 'W->N': 0.58, 'P_s->N': 1.45}
