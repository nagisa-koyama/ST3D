"""Item 173 (experiments_md T05 §5): our N->K method in DTS's released recipe, nuScenes intensity / 255 in every row. ANALYSIS rows.

Rows 1a / 1b must be DTS's released start and self-training (item 132 A2, jobs 40366 / 40368 / 40369) with the division alone. Row 2 must be
row 1a wherever a setting belongs to the recipe and item 105's accumulation (nuScenes' two platforms at 22 / 17 frames) wherever it belongs to
the method. Row 3 must keep A2's recipe and the last step of item 168's row 3 (our method's). The rule-B configs must serve the teacher its training
input on nuScenes val.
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
from pcdet.datasets.motion_compensation import should_compensate

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / 'tools'
D = 'cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe-'
DTS_START, DTS = D + 'dts-start-int255-nuscenes2kitti.yaml', D + 'dts-int255-nuscenes2kitti.yaml'
START, PL = D + 'accum-start-nuscenes2kitti.yaml', D + 'accum-pl-nuscenes2kitti.yaml'
A2_START = 'cfgs/da-ieee-access/item132/centerpoint-car-official-dts-start-nuscenes2kitti.yaml'
A2 = 'cfgs/da-ieee-access/item132/centerpoint-car-official-dts-nuscenes2kitti.yaml'
OURS = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml'
OURS_PL = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2kitti.yaml'
W2N_PL = 'cfgs/da-ieee-access/item168/centerpoint-car-dtsrecipe-ringpattern-pl-waymo2nuscenes.yaml'
RULE_B = 'analysis/pseudo_label_threshold/cfgs/teacher_item173_on_nuscenes_val_%s.yaml'
PLATFORMS = {'NUSCENES_N008': ('n008', 22), 'NUSCENES_N015': ('n015', 17)}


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


@pytest.mark.parametrize('new, released', [(DTS_START, A2_START), (DTS, A2)])
def test_dts_rows_are_the_released_ones_with_the_division(new, released):
    c = _load(new)
    assert _diff(c, _load(released)) == {'DATA_CONFIG.INTENSITY_SCALE'} and c.DATA_CONFIG.INTENSITY_SCALE == 255.0
    assert 'INTENSITY_SCALE' not in c.DATA_CONFIG_TAR                    # KITTI is 0-1 as stored


@pytest.mark.parametrize('key', sorted(PLATFORMS))
def test_row2_source_is_our_accumulation_in_the_recipe(key):
    vehicle, depth = PLATFORMS[key]
    c, ours, dts = _load(START), _load(OURS).DATA_CONFIGS[key], _load(DTS_START).DATA_CONFIG
    s = c.DATA_CONFIGS[key]
    # against DTS's start: the up-sampling is replaced by our accumulation, and the voxel limit is the one that sets its depths
    assert _diff(s, dts) == {'TRAIN_BEAM_UPSAMPLE.BEAM_PROB', 'TRAIN_BEAM_UPSAMPLE.PHI_THRESHOLD', 'VEHICLE', 'MAX_SWEEPS',
                             'GT_BOXES_MOTION_COMPENSATION', 'INFO_PATH.train', 'INFO_PATH.test', 'DATA_PROCESSOR'}
    assert s.VEHICLE == vehicle and s.MAX_SWEEPS == depth == ours.MAX_SWEEPS and s.GT_BOXES_MOTION_COMPENSATION is True
    assert 'TRAIN_BEAM_UPSAMPLE' not in s and s.INTENSITY_SCALE == 255.0
    vox, ref = s.DATA_PROCESSOR[-1], dts.DATA_PROCESSOR[-1]
    assert vox.MAX_NUMBER_OF_VOXELS == {'train': 150000, 'test': 150000} and ref.MAX_NUMBER_OF_VOXELS == {'train': 80000, 'test': 90000}
    assert s.DATA_PROCESSOR[:-1] == dts.DATA_PROCESSOR[:-1]
    assert {k: v for k, v in vox.items() if k != 'MAX_NUMBER_OF_VOXELS'} == {k: v for k, v in ref.items() if k != 'MAX_NUMBER_OF_VOXELS'}
    # against our method: only what the recipe sets
    assert _diff(s, ours) == {'SHIFT_COOR', 'INTENSITY_SCALE', 'DATA_AUGMENTOR.DISABLE_AUG_LIST', 'DATA_AUGMENTOR.AUG_CONFIG_LIST',
                              'DATA_PROCESSOR', 'POINT_FEATURE_ENCODING.used_feature_list'}


def test_row2_keeps_the_rest_of_the_recipe():
    c, d = _load(START), _load(DTS_START)
    assert 'DATA_CONFIG' not in c and list(c.DATA_CONFIGS) == list(_load(OURS).DATA_CONFIGS)
    assert _diff(c.MODEL, d.MODEL) == set() and list(c.CLASS_NAMES) == ['Car'] and c.ONTOLOGY == d.ONTOLOGY
    assert _diff(c.DATA_CONFIG_TAR, d.DATA_CONFIG_TAR) == set()        # scored on the same clouds
    assert _diff(c.OPTIMIZATION, d.OPTIMIZATION) <= {'LR_DECAY', 'LR_CLIP', 'LR_WARMUP', 'WARMUP_EPOCH'}     # not read by adam_onecycle
    assert 'SELF_TRAIN' not in c


def test_row3_keeps_the_recipe_of_a2():
    c, r = _load(PL), _load(A2)
    assert _diff(c.OPTIMIZATION, r.OPTIMIZATION) <= {'LR_DECAY', 'LR_CLIP', 'LR_WARMUP', 'WARMUP_EPOCH'}
    assert c.OPTIMIZATION.NUM_EPOCHS == 10 and c.OPTIMIZATION.LR == 0.0015
    assert _diff(c.MODEL, r.MODEL) == set()                               # the student and its released post-processing
    assert _diff(c.DATA_CONFIG_TAR, r.DATA_CONFIG_TAR) == {'DTS_VIEWS.NUM_BEAMS', 'DTS_VIEWS.KEEP_PROB', 'DTS_VIEWS.TEACHER_KEEP_PROB'}
    assert 'DTS_VIEWS' not in c.DATA_CONFIG_TAR and 'DTS' not in c.SELF_TRAIN and c.SELF_TRAIN.PROG_AUG.ENABLED is False
    assert _diff(c.DATA_CONFIGS, _load(START).DATA_CONFIGS) == set()    # the source batch is the start's


def test_row3_is_the_last_step_of_item_168_and_of_our_method():
    c, w, o = _load(PL).SELF_TRAIN, _load(W2N_PL).SELF_TRAIN, _load(OURS_PL).SELF_TRAIN
    assert _diff(c, w) == set()
    assert _diff(c.SRC, o.SRC) == set() and _diff(c.TAR, o.TAR) == set() and c.SRC.USE_DATA is True and c.SRC.USE_GRAD is True
    assert c.FROZEN_TEACHER_SINGLE_PASS is True and o.FROZEN_TEACHER_SINGLE_PASS is True and c.TEACHER_IS_STUDENT is False
    assert _diff(c.MODEL_TEACHER, o.MODEL_TEACHER) == {'CLASS_NAMES', 'DENSE_HEAD.CLASS_NAMES_EACH_HEAD'}
    assert c.SCORE_THRESH == [None] and c.NEG_THRESH == [None]            # the file alone cannot label
    n = _load(PL).OPTIMIZATION.NUM_EPOCHS
    assert [e for e in range(n) if e in c.UPDATE_PSEUDO_LABEL or (e % c.UPDATE_PSEUDO_LABEL_INTERVAL == 0 and e)] == [0]


@pytest.mark.parametrize('key', sorted(PLATFORMS))
def test_rule_b_config_is_nuscenes_val_as_the_teacher_trained(key):
    vehicle, depth = PLATFORMS[key]
    c, s = _load(RULE_B % ('%s_%dsweeps' % (vehicle, depth))), _load(START).DATA_CONFIGS[key]
    # motion compensation reads boxes and is refused on a pseudo-label pass (smoke 44927 died there): left out, as in our method's rule-B configs
    assert _diff(c.DATA_CONFIG_TAR, s) == {'DATA_SPLIT.train', 'INFO_PATH.train', 'USE_PSEUDO_LABEL', 'GT_BOXES_MOTION_COMPENSATION'}
    assert should_compensate(c.DATA_CONFIG_TAR, True) is False
    ours = _load('analysis/pseudo_label_threshold/cfgs/teacher_a4procdepth_on_nuscenes_val_%s_%dsweeps.yaml' % (vehicle, depth)).DATA_CONFIG_TAR
    assert 'GT_BOXES_MOTION_COMPENSATION' not in ours and ours.MAX_SWEEPS == depth and ours.INFO_PATH == c.DATA_CONFIG_TAR.INFO_PATH
    assert c.DATA_CONFIG_TAR.DATA_SPLIT.train == 'val' and c.DATA_CONFIG_TAR.INFO_PATH.train == ['nuscenes_infos_200sweeps_val.pkl']
    assert _diff(c.SELF_TRAIN.MODEL_TEACHER, _load(PL).SELF_TRAIN.MODEL_TEACHER) == set()


def test_written_config_is_row3_plus_the_cuts(tmp_path):
    box = lambda s: [0, 0, 0, 4, 2, 1.5, 0, 1, s]                            # noqa: E731
    pickle.dump({'f0': {'gt_boxes': np.array([box(0.6), box(0.18), box(0.01)])}}, open(tmp_path / 'ps.pkl', 'wb'))
    (tmp_path / 'b.txt').write_text("cuts: {'Car': 0.19}\n")
    (tmp_path / 'a.txt').write_text("NEG_THRESH: {'Car': 0.175}\n")
    r = subprocess.run([sys.executable, 'analysis/item168_write_cuts.py', '--ps', str(tmp_path / 'ps.pkl'), '--rule_b', str(tmp_path / 'b.txt'),
                        '--rule_a', str(tmp_path / 'a.txt'), '--base', PL, '--out', str(tmp_path / 'pl.yaml'), '--item', '173'],
                       cwd=T, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    c = _load(tmp_path / 'pl.yaml')
    assert _diff(c, _load(PL)) == {'SELF_TRAIN.SCORE_THRESH', 'SELF_TRAIN.NEG_THRESH'} and 'item 173' in (tmp_path / 'pl.yaml').read_text()
    assert c.SELF_TRAIN.SCORE_THRESH == [0.19] and c.SELF_TRAIN.NEG_THRESH == [0.175]


@pytest.mark.parametrize('name', ['cuts', 'smoke', 'launch', 'student'])
def test_scripts_parse(name):
    assert subprocess.run(['bash', '-n', str(T / 'scripts' / ('_item173_%s.sh' % name))]).returncode == 0
