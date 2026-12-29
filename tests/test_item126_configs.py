"""Item 126's ST3D++ rows from 25743 under AdaBN against item 51's ST3D++ rows (experiments_md 20261003_05 §5 item 126).
CPU only. Run from the repo root (cwd tools/ for the configs' relative paths, as the other config tests).

Each new config resolves to item 51's S config plus SELF_TRAIN.MODEL_ADABN {FRAMES 1000, MIX 1.0} and, once the cut job has
run, its SCORE_THRESH / NEG_THRESH, and nothing else."""
import os
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: E402,F401

D = 'cfgs/da-ieee-access/item51/'
PAIRS = {'kitti': (D + 'centerpoint-st3dpp-nuscenes2kitti.yaml', D + 'centerpoint-st3dpp-adabnstart-nuscenes2kitti.yaml'),
         'waymo': (D + 'centerpoint-st3dpp-nuscenes2waymo.yaml', D + 'centerpoint-st3dpp-adabnstart-nuscenes2waymo.yaml')}
CUT_KEYS = {'SCORE_THRESH', 'NEG_THRESH'}


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def resolved(path):
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        c = plain(cfg_from_yaml_file(path, EasyDict()))
    finally:
        os.chdir(cwd)
    c.pop('_BASE_CONFIG_', None)
    return c


def diff(a, b, path=''):
    """Paths whose values differ between two nested dicts."""
    out = []
    for k in sorted(set(a) | set(b)):
        p = path + '.' + k if path else k
        if k not in a or k not in b:
            out.append(p)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out += diff(a[k], b[k], p)
        elif a[k] != b[k]:
            out.append(p)
    return out


@pytest.mark.parametrize('pair', sorted(PAIRS))
def test_new_row_is_item51s_row_plus_model_adabn_and_cuts(pair):
    old, new = (resolved(p) for p in PAIRS[pair])
    d = diff(old, new)
    assert 'SELF_TRAIN.MODEL_ADABN' in d
    assert set(d) <= {'SELF_TRAIN.MODEL_ADABN'} | {'SELF_TRAIN.' + k for k in CUT_KEYS}, d
    assert new['SELF_TRAIN']['MODEL_ADABN'] == {'FRAMES': 1000, 'MIX': 1.0}
    assert new['SELF_TRAIN']['DSNORM'] and new['SELF_TRAIN']['TEACHER_IS_STUDENT']
    assert not new['SELF_TRAIN'].get('MODEL_TEACHER') and not new['SELF_TRAIN'].get('TEACHER_ADABN')
    from pcdet.utils.adabn_utils import model_adabn_problems
    assert model_adabn_problems(EasyDict(new), False) == []


ASTRAINED = D + 'centerpoint-st3dpp-adabnstart-astrainedcuts-nuscenes2kitti.yaml'


def test_item126b_differs_from_item126_kitti_in_score_thresh_only():
    """Item 126b: rule B measured on 25743 as trained (job 28641's pass), rule A and everything else as item 126's N->K row."""
    base, new = resolved(PAIRS['kitti'][1]), resolved(ASTRAINED)
    assert diff(base, new) == ['SELF_TRAIN.SCORE_THRESH']
    assert new['SELF_TRAIN']['SCORE_THRESH'] == [0.20, 0.33, 0.41]
    assert new['SELF_TRAIN']['NEG_THRESH'] == [0.198, 0.244, 0.193]
    # step 6 (a SCORE below its NEG is raised) has nothing to raise
    assert all(s >= n for s, n in zip(new['SELF_TRAIN']['SCORE_THRESH'], new['SELF_TRAIN']['NEG_THRESH']))
    assert new['SELF_TRAIN']['MODEL_ADABN'] == {'FRAMES': 1000, 'MIX': 1.0}
