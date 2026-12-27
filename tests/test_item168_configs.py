"""Item 168 (experiments_md T05 §5): our W->N method in DTS's released recipe. ANALYSIS rows.

Row 2 must differ from DTS's released Waymo start (item 132 B2, job 40601) in the downsampling block alone (plus nuScenes intensity / 255
for scoring), and that block must be our method's (27807 / 27840). Row 3 must keep the recipe of item 132 B2R wherever a setting belongs to
the recipe, and our last step (29334 / 38592) wherever it belongs to the method. The cut writer must raise SCORE to NEG, stop on
a gated-off class and write a config that resolves to row 3 plus the two cuts.
"""
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / 'tools'
START = 'cfgs/da-ieee-access/item168/centerpoint-car-dtsrecipe-ringpattern-start-waymo2nuscenes.yaml'
PL = 'cfgs/da-ieee-access/item168/centerpoint-car-dtsrecipe-ringpattern-pl-waymo2nuscenes.yaml'
RULE_B = 'analysis/pseudo_label_threshold/cfgs/teacher_item168_on_waymo_val_int5.yaml'
DTS_START = 'cfgs/da-ieee-access/item132/centerpoint-car-official-dts-start-waymo2nuscenes.yaml'
B2R = 'cfgs/da-ieee-access/item132/centerpoint-car-official-dts-waymo2nuscenes-int255.yaml'
OURS = 'cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml'
OURS_PL = 'cfgs/da-ieee-access/centerpoint-ringpattern-st3d-waymo2nuscenes.yaml'

sys.path.insert(0, str(T / 'analysis'))


def _load(path):
    cwd = os.getcwd()
    os.chdir(T)
    try:
        return cfg_from_yaml_file(str(path), EasyDict())
    finally:
        os.chdir(cwd)


def _flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if k == '_BASE_CONFIG_':
            continue
        if isinstance(v, dict):
            out.update(_flat(v, prefix + str(k) + '.'))
        else:
            out[prefix + str(k)] = v
    return out


def _diff(a, b):
    a, b = _flat(a), _flat(b)
    return {k for k in set(a) | set(b) if a.get(k, '<absent>') != b.get(k, '<absent>')}


def test_row2_is_dts_start_with_our_downsampling():
    c = _load(START)
    ring = {'DATA_CONFIG.RING_PATTERN.' + k for k in ('TOP_CALIB', 'SPACING_DEG', 'AZ_RES_DEG', 'TOP_ONLY', 'RECOUNT_GT_POINTS')}
    drop = {'DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.' + k for k in ('BEAM_PROB', 'TOP_CALIB', 'SIDE_CALIB')}
    assert _diff(c, _load(DTS_START)) == ring | drop | {'DATA_CONFIG_TAR.INTENSITY_SCALE'}
    assert c.DATA_CONFIG.RING_PATTERN == _load(OURS).DATA_CONFIG.RING_PATTERN
    assert 'TRAIN_BEAM_DOWNSAMPLE' not in c.DATA_CONFIG and c.DATA_CONFIG_TAR.INTENSITY_SCALE == 255.0


def test_row3_keeps_the_recipe_of_b2r():
    c, r = _load(PL), _load(B2R)
    assert _diff(c.OPTIMIZATION, r.OPTIMIZATION) == set()
    assert _diff(c.MODEL, r.MODEL) == set()                               # the student and its released post-processing
    assert _diff(c.DATA_CONFIG_TAR, r.DATA_CONFIG_TAR) == {'DTS_VIEWS.MODE', 'DTS_VIEWS.BEAM_PROB', 'DTS_VIEWS.PHI_THRESHOLD'}
    assert 'DTS_VIEWS' not in c.DATA_CONFIG_TAR and 'DTS' not in c.SELF_TRAIN
    assert _diff(c.SELF_TRAIN.PROG_AUG, r.SELF_TRAIN.PROG_AUG) == set() and c.SELF_TRAIN.PROG_AUG.ENABLED is False
    assert _diff(c.DATA_CONFIG, _load(START).DATA_CONFIG) == set()      # the source batch goes through the scan pattern


def test_row3_keeps_our_last_step():
    c, o = _load(PL).SELF_TRAIN, _load(OURS_PL).SELF_TRAIN
    assert _diff(c.SRC, o.SRC) == set() and _diff(c.TAR, o.TAR) == set() and c.SRC.USE_DATA is True and c.SRC.USE_GRAD is True
    assert c.FROZEN_TEACHER_SINGLE_PASS is True and o.FROZEN_TEACHER_SINGLE_PASS is True and c.TEACHER_IS_STUDENT is False
    assert _diff(c.MODEL_TEACHER, o.MODEL_TEACHER) == {'CLASS_NAMES', 'DENSE_HEAD.CLASS_NAMES_EACH_HEAD'}
    assert c.MODEL_TEACHER.POST_PROCESSING.SCORE_THRESH == 0.0001 == c.MODEL_TEACHER.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH
    assert c.SCORE_THRESH == [None] and c.NEG_THRESH == [None]        # the file alone cannot label
    n, st = _load(PL).OPTIMIZATION.NUM_EPOCHS, c
    assert [e for e in range(n) if e in st.UPDATE_PSEUDO_LABEL or (e % st.UPDATE_PSEUDO_LABEL_INTERVAL == 0 and e)] == [0]


def test_rule_b_config_is_waymo_val_through_the_scan_pattern():
    c, s = _load(RULE_B), _load(START)
    assert s.DATA_CONFIG.DATA_SPLIT.test == 'val' and s.DATA_CONFIG.SAMPLED_INTERVAL.test == 5      # already so in the family
    assert _diff(c.DATA_CONFIG_TAR, s.DATA_CONFIG) == {
        'DATA_SPLIT.train', 'SAMPLED_INTERVAL.train', 'USE_PSEUDO_LABEL', 'RING_PATTERN.APPLY_AT_EVAL'}
    assert c.DATA_CONFIG_TAR.RING_PATTERN.APPLY_AT_EVAL is True and c.DATA_CONFIG_TAR.SAMPLED_INTERVAL.train == 5
    assert _diff(c.SELF_TRAIN.MODEL_TEACHER, _load(PL).SELF_TRAIN.MODEL_TEACHER) == set()


def test_one_class_cuts():
    from item168_write_cuts import one_class_cuts
    assert one_class_cuts({'Car': 0.19}, {'Car': 0.1754}) == (0.19, 0.175)
    assert one_class_cuts({'Car': 0.13}, {'Car': 0.147}) == (0.147, 0.147)  # rule A step 6: no ignore band


def _write(tmp_path, cut_b, cut_a):
    box = lambda s: [0, 0, 0, 4, 2, 1.5, 0, 1, s]                            # noqa: E731
    ps = {'f0': {'gt_boxes': np.array([box(0.6), box(0.18), box(0.01)])}, 'f1': {'gt_boxes': np.zeros((0, 9))}}
    pickle.dump(ps, open(tmp_path / 'ps.pkl', 'wb'))
    (tmp_path / 'b.txt').write_text("cuts: {'Car': %s}\n" % cut_b)
    (tmp_path / 'a.txt').write_text("NEG_THRESH: {'Car': %s}\n" % cut_a)
    r = subprocess.run([sys.executable, 'analysis/item168_write_cuts.py', '--ps', str(tmp_path / 'ps.pkl'), '--rule_b', str(tmp_path / 'b.txt'),
                        '--rule_a', str(tmp_path / 'a.txt'), '--base', PL, '--out', str(tmp_path / 'pl.yaml')], cwd=T, capture_output=True, text=True)
    return r


def test_written_config_is_row3_plus_the_cuts(tmp_path):
    r = _write(tmp_path, 0.19, 0.175)
    assert r.returncode == 0, r.stderr
    assert 'positives 0.500, ignored 0.500' in r.stdout
    c = _load(tmp_path / 'pl.yaml')
    assert _diff(c, _load(PL)) == {'SELF_TRAIN.SCORE_THRESH', 'SELF_TRAIN.NEG_THRESH'}
    assert c.SELF_TRAIN.SCORE_THRESH == [0.19] and c.SELF_TRAIN.NEG_THRESH == [0.175]


def test_a_gated_class_writes_nothing(tmp_path):
    r = _write(tmp_path, 1.01, 0.175)
    assert r.returncode == 1 and not (tmp_path / 'pl.yaml').exists()


@pytest.mark.parametrize('name', ['cuts', 'smoke', 'launch', 'row3'])
def test_scripts_parse(name):
    assert subprocess.run(['bash', '-n', str(T / 'scripts' / ('_item168_%s.sh' % name))]).returncode == 0
