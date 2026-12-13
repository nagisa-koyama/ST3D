"""Item 126's amended pass-0 check (tools/analysis/item126_pass0_check.py): it passes GPU-noise-sized differences and refuses
anything larger (experiments_md T05 §5 item 126). CPU only."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item126_pass0_check as T  # noqa: E402


def files(n_frames=50, per=40, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for f in range(n_frames):
        b = np.zeros((per, 9), np.float32)
        b[:, :3] = rng.uniform(-50, 50, (per, 3))
        b[:, 3:6] = 1.0
        b[:, 7] = rng.choice([1, 2, 3, -1, -3], per)
        b[:, 8] = rng.uniform(0.2, 0.9, per)
        out['f%03d' % f] = {'gt_boxes': b}
    return out


def copy(d):
    return {k: {'gt_boxes': v['gt_boxes'].copy()} for k, v in d.items()}


def test_identical_and_noise_sized_files_pass():
    cut = files()
    assert T.check(cut, copy(cut))['pass']
    row = copy(cut)
    for v in row.values():
        v['gt_boxes'][:, 8] += 3e-4
        v['gt_boxes'][:, :3] += 0.001
    assert T.check(cut, row)['pass']


def test_a_missing_frame_fails():
    cut = files()
    row = copy(cut)
    row.pop('f000')
    assert not T.check(cut, row)['pass']


def test_a_score_shift_above_the_bar_fails():
    cut = files()
    row = copy(cut)
    row['f001']['gt_boxes'][0, 8] += 0.002
    r = T.check(cut, row)
    assert not r['scores_ok'] and not r['pass']


def test_many_changed_boxes_fail_and_a_class_swap_is_not_a_match():
    cut = files()
    row = copy(cut)
    for k in list(row)[:5]:                 # 5 boxes of 2,000 moved far: 0.25 % > 0.1 %
        row[k]['gt_boxes'][0, :3] += 10.0
    r = T.check(cut, row)
    assert not r['unmatched_ok'] and not r['pass']
    row = copy(cut)
    b = row['f002']['gt_boxes']
    b[:, 7] = np.where(np.abs(b[:, 7]) == 1, 2 * np.sign(b[:, 7]), b[:, 7])   # Car -> Pedestrian everywhere in one frame
    assert not T.check(cut, row)['pass']


def test_ignore_band_label_matches_its_class():
    cut = files()
    row = copy(cut)
    d, ua, ub = T.match_frame(row['f003']['gt_boxes'], cut['f003']['gt_boxes'])
    assert ua == ub == 0 and len(d) == len(cut['f003']['gt_boxes'])
