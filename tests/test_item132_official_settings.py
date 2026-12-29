"""Item 132: prior methods at their RELEASED settings on our pairs (experiments_md T05 §5 item 132). ANALYSIS rows.

Checks, against the releases' own files (CVMI-Lab/ST3D @ 8100ff4 and WoodwindHu/DTS @ 4aad196, read-only copies in
/home/koyama/data/released_repos), that the resolved item 132 configs carry the released data, augmentation, voxel,
post-processing, optimizer and self-training values, with the model kept as item 131 (O)'s one-class CenterPoint:
  A1  ST3D on N->K                 (ST3D  da-nuscenes-kitti_models/secondiou_st3d/secondiou_st3d_car.yaml)
  A2  DTS on N->K, and its start   (DTS   da-nuscenes-kitti_models/secondiou_dts/dts.yaml, secondiou_old_anchor_ros_rbrs.yaml)
  B1  ST3D on W->N, and its start  (ST3D  da-waymo-nus_models/secondiou_st3d/secondiou_st3d.yaml, secondiou/secondiou.yaml)
  B2  DTS on W->N, and its start   (DTS   da-waymo-nus_models/secondiou_dts/dts.yaml, secondiou/secondiou_rbrs.yaml)
and that `mask_boxes_outside_length`, which no row of ours had run before B1's start, drops exactly the boxes outside the
length range and keeps each kept box's class column.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file

ROOT = Path(__file__).resolve().parent.parent
ST3D_REL = Path('/home/koyama/data/released_repos/ST3D/tools/cfgs')
DTS_REL = Path('/home/koyama/data/released_repos/DTS/tools/cfgs')
D = 'cfgs/da-ieee-access/item132/'
O_START = 'cfgs/da-ieee-access/item131/centerpoint-car-official-start-nuscenes2kitti.yaml'
A1 = D + 'centerpoint-car-official-st3d-nuscenes2kitti.yaml'
A2_START = D + 'centerpoint-car-official-dts-start-nuscenes2kitti.yaml'
A2 = D + 'centerpoint-car-official-dts-nuscenes2kitti.yaml'
B_START = D + 'centerpoint-car-official-start-waymo2nuscenes.yaml'
B1 = D + 'centerpoint-car-official-st3d-waymo2nuscenes.yaml'
B2_START = D + 'centerpoint-car-official-dts-start-waymo2nuscenes.yaml'
B2 = D + 'centerpoint-car-official-dts-waymo2nuscenes.yaml'

needs_release = pytest.mark.skipif(not (ST3D_REL.exists() and DTS_REL.exists()), reason='released copies not present')


def _load(path):
    old = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(old)


def _rel(root, name):
    return yaml.safe_load(open(root / name))


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return x


def _flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key + '.'))
        else:
            out[key] = v
    return out


def _enabled(aug):
    """The augmentations that run: AUG_CONFIG_LIST minus DISABLE_AUG_LIST (DataAugmentor's rule)."""
    aug = _plain(aug)
    off = set(aug.get('DISABLE_AUG_LIST', []))
    return [e for e in aug['AUG_CONFIG_LIST'] if e['NAME'] not in off]


def _optimization(ours, released, epochs):
    for k, v in released.items():
        if k == 'BATCH_SIZE_PER_GPU':
            continue
        assert _plain(ours[k]) == v, k
    assert released['BATCH_SIZE_PER_GPU'] == 4 and ours.BATCH_SIZE_PER_GPU == 8     # 8 GPUs x 4 -> 4 GPUs x 8
    assert ours.NUM_EPOCHS == epochs and ours.NUM_EPOCHS_TO_EVAL == epochs           # every epoch scored in-run


def _post(c, score):
    for pp in (c.MODEL.DENSE_HEAD.POST_PROCESSING, c.MODEL.POST_PROCESSING):
        assert pp.SCORE_THRESH == score
        assert pp.NMS_CONFIG.NMS_TYPE == 'nms_gpu' and pp.NMS_CONFIG.NMS_THRESH == 0.01
        assert pp.NMS_CONFIG.NMS_PRE_MAXSIZE == 4096 and pp.NMS_CONFIG.NMS_POST_MAXSIZE == 500
        assert not pp.get('PER_CLASS_NMS', False)


def _features(c, root, src_file, tar_file):
    """The input features are the release's dataset files' (DTS: x, y, z, intensity; ST3D: x, y, z), at each loader's raw
    intensity scale (no INTENSITY_SCALE), and the source and target agree."""
    src, tar = _rel(root, src_file), _rel(root, tar_file)
    assert list(c.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list) == src['POINT_FEATURE_ENCODING']['used_feature_list']
    assert list(c.DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list) == tar['POINT_FEATURE_ENCODING']['used_feature_list']
    assert not c.DATA_CONFIG.get('INTENSITY_SCALE', None) and not c.DATA_CONFIG_TAR.get('INTENSITY_SCALE', None)


def _model_is_o_start_but_post(c):
    base, new = _flatten(_load(O_START).MODEL), _flatten(c.MODEL)
    diff = {k for k in set(base) | set(new) if base.get(k, '<absent>') != new.get(k, '<absent>')}
    assert diff <= {'DENSE_HEAD.POST_PROCESSING.SCORE_THRESH', 'POST_PROCESSING.SCORE_THRESH'}, diff


def _self_training_keys(ours, r, keys):
    for k in keys:
        assert _plain(ours[k]) == r[k], k
    assert str(ours.INIT_PS) == str(r['INIT_PS']) == 'None'
    for k in ('USE_DATA', 'USE_GRAD', 'LOSS_WEIGHT'):
        assert ours.SRC[k] == r['SRC'][k], k
    assert ours.TAR.USE_DATA is True and ours.TAR.LOSS_WEIGHT == r['TAR']['LOSS_WEIGHT']
    assert 'DSNORM' not in r and not ours.get('DSNORM', False)
    assert 'MODEL_ADABN' not in ours


# --- A1: ST3D on N->K ------------------------------------------------------------------------------------------------
@needs_release
def test_a1_st3d_n2k_matches_the_release():
    c, r = _load(A1), _rel(ST3D_REL, 'da-nuscenes-kitti_models/secondiou_st3d/secondiou_st3d_car.yaml')
    o = _load(O_START)
    assert list(c.CLASS_NAMES) == ['Car'] and r['DATA_CONFIG_TAR']['CLASS_NAMES'] == ['Car']
    for blk in ('DATA_CONFIG', ):
        assert _plain(c[blk]) == _plain(o[blk])                       # the source block is (O)'s start's
    assert list(c.DATA_CONFIG_TAR.SHIFT_COOR) == r['DATA_CONFIG_TAR']['SHIFT_COOR'] == [0.0, 0.0, 1.6]
    assert c.DATA_CONFIG_TAR.FOV_POINTS_ONLY is False and c.DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER is True
    assert _plain(c.DATA_CONFIG_TAR.DATA_AUGMENTOR) == r['DATA_CONFIG_TAR']['DATA_AUGMENTOR']
    assert c.DATA_CONFIG_TAR.USE_PSEUDO_LABEL is True
    _post(c, r['MODEL']['POST_PROCESSING']['SCORE_THRESH'])
    assert r['MODEL']['POST_PROCESSING']['SCORE_THRESH'] == 0.2
    _model_is_o_start_but_post(c)
    _features(c, ST3D_REL, 'dataset_configs/da_nuscenes_kitti_dataset.yaml', 'dataset_configs/da_kitti_dataset.yaml')
    _optimization(c.OPTIMIZATION, r['OPTIMIZATION'], 30)
    _self_training_keys(c.SELF_TRAIN, r['SELF_TRAIN'], ('SCORE_THRESH', 'NEG_THRESH', 'UPDATE_PSEUDO_LABEL',
                                                         'UPDATE_PSEUDO_LABEL_INTERVAL', 'MEMORY_ENSEMBLE', 'PROG_AUG'))
    assert c.SELF_TRAIN.SRC.USE_DATA is False                          # target only, as released
    assert c.SELF_TRAIN.TEACHER_IS_STUDENT is True and c.SELF_TRAIN.FROZEN_TEACHER_SINGLE_PASS is False


# --- A2: DTS on N->K and its start -----------------------------------------------------------------------------------
@needs_release
def test_a2_dts_start_is_o_start_plus_the_released_upsampling():
    c, o = _load(A2_START), _load(O_START)
    st3d_start = _rel(ST3D_REL, 'da-nuscenes-kitti_models/secondiou/secondiou_old_anchor_ros.yaml')
    rel = _rel(DTS_REL, 'da-nuscenes-kitti_models/secondiou/secondiou_old_anchor_ros_rbrs.yaml')
    # the two released start files differ only in the up-sampling entry and an inert flag
    rel_aug = [e for e in rel['DATA_CONFIG']['DATA_AUGMENTOR']['AUG_CONFIG_LIST'] if e['NAME'] != 'random_beam_upsample']
    assert rel_aug == st3d_start['DATA_CONFIG']['DATA_AUGMENTOR']['AUG_CONFIG_LIST']
    assert rel['DATA_CONFIG']['INTERPOLATION_UPSAMPLE'] is False
    assert rel['OPTIMIZATION'] == st3d_start['OPTIMIZATION'] and rel['MODEL']['POST_PROCESSING'] == \
        st3d_start['MODEL']['POST_PROCESSING']
    up = [e for e in rel['DATA_CONFIG']['DATA_AUGMENTOR']['AUG_CONFIG_LIST'] if e['NAME'] == 'random_beam_upsample'][0]
    assert up['BEAM'] == 32 and set(up['BEAM_PROB']) == {0.5} and len(up['BEAM_PROB']) == 32
    assert _plain(c.DATA_CONFIG.TRAIN_BEAM_UPSAMPLE) == {'BEAM_PROB': 0.5, 'PHI_THRESHOLD': up['PHI_THRESHOLD']}
    a, b = _flatten(_plain(c)), _flatten(_plain(o))
    diff = {k for k in set(a) | set(b) if a.get(k, '<absent>') != b.get(k, '<absent>')
            and not k.endswith('_BASE_CONFIG_')}                     # bookkeeping: which file a block came from
    assert diff == {'DATA_CONFIG.TRAIN_BEAM_UPSAMPLE.BEAM_PROB', 'DATA_CONFIG.TRAIN_BEAM_UPSAMPLE.PHI_THRESHOLD',
                    'DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list',
                    'DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list'}, diff
    _features(c, DTS_REL, 'dataset_configs/da_nuscenes_kitti_dataset.yaml', 'dataset_configs/da_kitti_dataset.yaml')


@needs_release
def test_a2_dts_n2k_matches_the_release():
    c, r = _load(A2), _rel(DTS_REL, 'da-nuscenes-kitti_models/secondiou_dts/dts.yaml')
    tar = r['DATA_CONFIG_TAR']
    assert list(c.DATA_CONFIG_TAR.SHIFT_COOR) == tar['SHIFT_COOR'] and tar['CLASS_NAMES'] == ['Car']
    down = tar['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][0]
    assert down['NAME'] == 'random_beam_downsample' and down['BEAM'] == 64 and tar['TEACHER_RBRS'] is True
    assert _plain(c.DATA_CONFIG_TAR.DTS_VIEWS) == {'NUM_BEAMS': 64, 'KEEP_PROB': down['BEAM_PROB'],
                                                   'TEACHER_KEEP_PROB': down['BEAM_PROB']}
    rest = dict(tar['DATA_AUGMENTOR'], AUG_CONFIG_LIST=tar['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][1:])
    assert _plain(c.DATA_CONFIG_TAR.DATA_AUGMENTOR) == rest
    _post(c, r['MODEL']['POST_PROCESSING']['SCORE_THRESH'])
    _model_is_o_start_but_post(c)
    _features(c, DTS_REL, 'dataset_configs/da_nuscenes_kitti_dataset.yaml', 'dataset_configs/da_kitti_dataset_mt.yaml')
    _optimization(c.OPTIMIZATION, r['OPTIMIZATION'], 10)
    st, rs = c.SELF_TRAIN, r['SELF_TRAIN']
    _self_training_keys(st, rs, ('SCORE_THRESH', 'NEG_THRESH', 'UPDATE_PSEUDO_LABEL', 'UPDATE_PSEUDO_LABEL_INTERVAL',
                                 'PROG_AUG'))
    assert st.MEMORY_ENSEMBLE.ENABLED is False and rs['MEMORY_ENSEMBLE']['ENABLED'] is False
    assert st.FROZEN_TEACHER_SINGLE_PASS is True and st.TEACHER_IS_STUDENT is False
    m = r['MODEL']
    assert st.DTS.EMA_MODEL_ALPHA == m['EMA_MODEL_ALPHA']
    assert _plain(st.DTS.CONSISTENCY_LOSS) == m['CONSISTENCY_LOSS']
    assert st.DTS.INTER_GRAPH_THRESHOLD == m['INTER_GRAPH_THRESHOLD']
    # the frozen teacher is the student's architecture with the same one class and the released post-processing
    t, s = _flatten(_plain(st.MODEL_TEACHER)), _flatten(_plain(c.MODEL))
    assert list(st.MODEL_TEACHER.CLASS_NAMES) == ['Car']
    only_teacher = {k for k in t if k not in s}
    assert only_teacher == {'CLASS_NAMES', 'ONTOLOGY'}, only_teacher
    assert {k for k in s if t.get(k, '<absent>') != s[k]} == set()


# --- B1: ST3D on W->N and its Waymo start ----------------------------------------------------------------------------
@needs_release
def test_b_start_matches_the_released_waymo_pretraining():
    c = _load(B_START)
    r = _rel(ST3D_REL, 'da-waymo-nus_models/secondiou/secondiou.yaml')
    wb = _rel(ST3D_REL, 'dataset_configs/da_waymo_nuscenes_dataset.yaml')
    nb = _rel(ST3D_REL, 'dataset_configs/da_nuscenes_dataset.yaml')
    assert list(c.CLASS_NAMES) == ['Car'] and r['CLASS_NAMES'] == ['Vehicle']
    assert _plain(c.MODEL.DENSE_HEAD.CLASS_NAMES_EACH_HEAD) == [['Car']]
    assert _plain(c.DATA_CONFIG.DATA_PROCESSOR) == r['DATA_CONFIG']['DATA_PROCESSOR']
    assert c.DATA_CONFIG.DATA_PROCESSOR[0].NAME == 'mask_boxes_outside_length'
    assert _enabled(c.DATA_CONFIG.DATA_AUGMENTOR) == _enabled(wb['DATA_AUGMENTOR'])
    assert all(e['NAME'] != 'gt_sampling' for e in _enabled(c.DATA_CONFIG.DATA_AUGMENTOR))
    assert _plain(c.DATA_CONFIG.SAMPLED_INTERVAL) == wb['SAMPLED_INTERVAL']
    assert list(c.DATA_CONFIG.POINT_CLOUD_RANGE) == wb['POINT_CLOUD_RANGE']
    assert list(c.DATA_CONFIG.SHIFT_COOR) == [0.0, 0.0, 0.0] and 'SHIFT_COOR' not in wb
    assert list(c.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list) == ['x', 'y', 'z']
    tar = c.DATA_CONFIG_TAR
    assert tar.DATASET == 'NuScenesDataset' and tar.MAX_SWEEPS == r['DATA_CONFIG_TAR']['MAX_SWEEPS'] == 1
    assert list(tar.SHIFT_COOR) == r['DATA_CONFIG_TAR']['SHIFT_COOR']
    assert _plain(tar.DATA_PROCESSOR) == nb['DATA_PROCESSOR']
    assert list(tar.POINT_CLOUD_RANGE) == nb['POINT_CLOUD_RANGE']
    assert list(tar.POINT_FEATURE_ENCODING.used_feature_list) == ['x', 'y', 'z']
    _post(c, r['MODEL']['POST_PROCESSING']['SCORE_THRESH'])
    _features(c, ST3D_REL, 'dataset_configs/da_waymo_nuscenes_dataset.yaml', 'dataset_configs/da_nuscenes_dataset.yaml')
    _optimization(c.OPTIMIZATION, r['OPTIMIZATION'], 30)
    assert 'SELF_TRAIN' not in c
    a, b = _flatten(_plain(c.MODEL)), _flatten(_plain(_load(O_START).MODEL))
    assert {k for k in set(a) | set(b) if a.get(k, '<absent>') != b.get(k, '<absent>')} == set()


def test_waymo_vehicle_and_nuscenes_car_are_the_only_car_sources():
    from pcdet.utils.ontology_mapping import get_ontology_mapping
    assert {k for k, v in get_ontology_mapping('waymo', 'kitti').items() if v == 'Car'} == {'Vehicle'}
    assert {k for k, v in get_ontology_mapping('nuscenes', 'kitti').items() if v == 'Car'} == {'car'}


@needs_release
def test_b1_st3d_w2n_matches_the_release():
    c, r = _load(B1), _rel(ST3D_REL, 'da-waymo-nus_models/secondiou_st3d/secondiou_st3d.yaml')
    nb = _rel(ST3D_REL, 'dataset_configs/da_nuscenes_dataset.yaml')
    assert 'DATA_AUGMENTOR' not in r['DATA_CONFIG_TAR']                 # the release's target uses the base list
    assert _plain(c.DATA_CONFIG_TAR.DATA_AUGMENTOR) == {
        'DISABLE_AUG_LIST': nb['DATA_AUGMENTOR']['DISABLE_AUG_LIST'],
        'AUG_CONFIG_LIST': _enabled(nb['DATA_AUGMENTOR'])}
    assert c.DATA_CONFIG_TAR.USE_PSEUDO_LABEL is True
    assert list(c.DATA_CONFIG_TAR.SHIFT_COOR) == r['DATA_CONFIG_TAR']['SHIFT_COOR']
    _post(c, r['MODEL']['POST_PROCESSING']['SCORE_THRESH'])
    _optimization(c.OPTIMIZATION, r['OPTIMIZATION'], 15)
    _self_training_keys(c.SELF_TRAIN, r['SELF_TRAIN'], ('SCORE_THRESH', 'NEG_THRESH', 'UPDATE_PSEUDO_LABEL',
                                                         'UPDATE_PSEUDO_LABEL_INTERVAL', 'PROG_AUG'))
    assert c.SELF_TRAIN.MEMORY_ENSEMBLE.ENABLED is False and r['SELF_TRAIN']['MEMORY_ENSEMBLE']['ENABLED'] is False
    # one pass only: the loop regenerates at epoch e if e in UPDATE_PSEUDO_LABEL or (e % INTERVAL == 0 and e != 0)
    st = c.SELF_TRAIN
    passes = [e for e in range(c.OPTIMIZATION.NUM_EPOCHS)
              if e in st.UPDATE_PSEUDO_LABEL or (e % st.UPDATE_PSEUDO_LABEL_INTERVAL == 0 and e != 0)]
    assert passes == [0]
    s, b = _flatten(_plain(c.DATA_CONFIG)), _flatten(_plain(_load(B_START).DATA_CONFIG))
    assert s == b                                                        # the source block is the start's


# --- B2: DTS on W->N and its Waymo start --------------------------------------------------------------------------
@needs_release
def test_b2_dts_start_is_b1s_start_plus_the_released_beam_drop_and_intensity():
    c, b = _load(B2_START), _load(B_START)
    r = _rel(DTS_REL, 'da-waymo-nus_models/secondiou/secondiou_rbrs.yaml')
    st3d = _rel(ST3D_REL, 'da-waymo-nus_models/secondiou/secondiou.yaml')
    down = [e for e in r['DATA_CONFIG']['DATA_AUGMENTOR']['AUG_CONFIG_LIST'] if e['NAME'] == 'random_beam_downsample'][0]
    assert down['BEAM'] == 200 and len(down['BEAM_PROB']) == 200 and 'FILTER_GT_BOXES' not in down
    assert [float(v) for v in c.DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.BEAM_PROB] == [float(v) for v in down['BEAM_PROB']]
    # the rest of the released augmentation is B1's start's (ST3D's base list), with the same disabled entries
    wb = _rel(ST3D_REL, 'dataset_configs/da_waymo_nuscenes_dataset.yaml')
    rest = dict(r['DATA_CONFIG']['DATA_AUGMENTOR'],
                AUG_CONFIG_LIST=[e for e in r['DATA_CONFIG']['DATA_AUGMENTOR']['AUG_CONFIG_LIST'] if e is not down])
    assert _enabled(rest) == _enabled(wb['DATA_AUGMENTOR']) == _enabled(c.DATA_CONFIG.DATA_AUGMENTOR)
    for k in ('OPTIMIZATION', 'MODEL'):
        assert r[k] == st3d[k], k                                         # the two release start files agree
    _features(c, DTS_REL, 'dataset_configs/da_waymo_nuscenes_dataset.yaml', 'dataset_configs/da_nuscenes_dataset.yaml')
    a, bb = _flatten(_plain(c)), _flatten(_plain(b))
    diff = {k for k in set(a) | set(bb) if a.get(k, '<absent>') != bb.get(k, '<absent>') and not k.endswith('_BASE_CONFIG_')}
    assert diff == {'DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.BEAM_PROB', 'DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.TOP_CALIB',
                    'DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.SIDE_CALIB',
                    'DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list',
                    'DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list'}, diff
    assert c.DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.SIDE_CALIB.startswith('/home/koyama/data/')


@needs_release
def test_b2_dts_w2n_matches_the_release():
    c, r = _load(B2), _rel(DTS_REL, 'da-waymo-nus_models/secondiou_dts/dts.yaml')
    tar = r['DATA_CONFIG_TAR']
    assert tar['DATASET'] == 'NuScenesDatasetMT' and not tar.get('TEACHER_RBRS', False)   # the teacher: original frame
    up = tar['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][0]
    assert up['NAME'] == 'random_beam_upsample' and up['BEAM'] == 32 and set(up['BEAM_PROB']) == {0.5}
    assert _plain(c.DATA_CONFIG_TAR.DTS_VIEWS) == {'MODE': 'upsample', 'BEAM_PROB': 0.5, 'PHI_THRESHOLD': up['PHI_THRESHOLD']}
    rest = dict(tar['DATA_AUGMENTOR'], AUG_CONFIG_LIST=tar['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][1:])
    assert _enabled(c.DATA_CONFIG_TAR.DATA_AUGMENTOR) == _enabled(rest)
    assert list(c.DATA_CONFIG_TAR.SHIFT_COOR) == tar['SHIFT_COOR'] and c.DATA_CONFIG_TAR.MAX_SWEEPS == tar['MAX_SWEEPS'] == 1
    assert c.DATA_CONFIG_TAR.USE_PSEUDO_LABEL is True
    _features(c, DTS_REL, 'dataset_configs/da_waymo_nuscenes_dataset.yaml', 'dataset_configs/da_nuscenes_dataset.yaml')
    _post(c, r['MODEL']['POST_PROCESSING']['SCORE_THRESH'])
    _optimization(c.OPTIMIZATION, r['OPTIMIZATION'], 15)
    st, rs = c.SELF_TRAIN, r['SELF_TRAIN']
    _self_training_keys(st, rs, ('SCORE_THRESH', 'NEG_THRESH', 'UPDATE_PSEUDO_LABEL', 'UPDATE_PSEUDO_LABEL_INTERVAL',
                                 'PROG_AUG'))
    assert st.MEMORY_ENSEMBLE.ENABLED is False and rs['MEMORY_ENSEMBLE']['ENABLED'] is False
    assert st.FROZEN_TEACHER_SINGLE_PASS is True and st.TEACHER_IS_STUDENT is False
    m = r['MODEL']
    assert st.DTS.EMA_MODEL_ALPHA == m['EMA_MODEL_ALPHA'] and _plain(st.DTS.CONSISTENCY_LOSS) == m['CONSISTENCY_LOSS']
    assert st.DTS.INTER_GRAPH_THRESHOLD == m['INTER_GRAPH_THRESHOLD']
    t, s = _flatten(_plain(st.MODEL_TEACHER)), _flatten(_plain(c.MODEL))
    assert {k for k in t if k not in s} == {'CLASS_NAMES', 'ONTOLOGY'}
    assert {k for k in s if t.get(k, '<absent>') != s[k]} == set()
    assert _flatten(_plain(c.DATA_CONFIG)) == _flatten(_plain(_load(B2_START).DATA_CONFIG))   # the start's source block
    passes = [e for e in range(c.OPTIMIZATION.NUM_EPOCHS)
              if e in st.UPDATE_PSEUDO_LABEL or (e % st.UPDATE_PSEUDO_LABEL_INTERVAL == 0 and e != 0)]
    assert passes == [0]


B2R = D + 'centerpoint-car-official-dts-waymo2nuscenes-int255.yaml'
B2_START_EVAL255 = 'cfgs/da-ieee-access-analysis/item132/centerpoint-car-official-dts-start-waymo2nuscenes-eval-intensity255.yaml'


@pytest.mark.parametrize('twin, base', [(B2R, B2), (B2_START_EVAL255, B2_START)])
def test_b2r_changes_only_nuscenes_intensity_scale(twin, base):
    """B2R (this session's user, 2026-12-18: 「255で割って再開」) and the start's rescoring twin: the released values with ONE
    change, nuScenes intensity / 255 on the target block (the start trains on Waymo tanh intensity, 0-1)."""
    a, b = _flatten(_plain(_load(twin))), _flatten(_plain(_load(base)))
    diff = {k for k in set(a) | set(b) if a.get(k, '<absent>') != b.get(k, '<absent>') and not k.endswith('_BASE_CONFIG_')}
    assert diff == {'DATA_CONFIG_TAR.INTENSITY_SCALE'}, diff
    assert a['DATA_CONFIG_TAR.INTENSITY_SCALE'] == 255.0
    assert a['DATA_CONFIG_TAR.DATASET'].startswith('NuScenes') and 'DATA_CONFIG.INTENSITY_SCALE' not in a
    assert 'intensity' in a['DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list']


# --- mask_boxes_outside_length (first used by B's start) -------------------------------------------------------------
def test_mask_boxes_outside_length_drops_only_boxes_outside_the_range():
    from pcdet.datasets.processor.data_processor import DataProcessor
    f = DataProcessor.mask_boxes_outside_length.__get__(object.__new__(DataProcessor))
    boxes = np.array([[0, 0, 0, 0.5, 1.8, 1.5, 0, 1],      # too short
                      [5, 0, 0, 1.0, 1.8, 1.5, 0, 1],      # at the lower bound: kept
                      [9, 0, 0, 4.5, 1.9, 1.6, 0, 1],      # kept
                      [9, 9, 0, 10.0, 2.5, 3.0, 0, 1],     # at the upper bound: kept
                      [-9, 0, 0, 12.0, 2.5, 3.5, 0, 1]],   # a long bus: dropped
                     dtype=np.float32)
    out = f({'gt_boxes': boxes.copy(), 'points': np.zeros((3, 3), np.float32)}, config={'LENGTH_RANGE': [1.0, 10.0]})
    assert out['gt_boxes'][:, 3].tolist() == [1.0, 4.5, 10.0]
    assert out['gt_boxes'][:, 7].tolist() == [1.0, 1.0, 1.0] and out['points'].shape == (3, 3)
    empty = f({'gt_boxes': np.zeros((0, 8), np.float32)}, config={'LENGTH_RANGE': [1.0, 10.0]})
    assert empty['gt_boxes'].shape == (0, 8)


def test_mask_boxes_outside_length_keeps_ignore_labels():
    """A negative class label (pseudo-label ignore band) is a sentinel: the length mask must not touch the class column."""
    from pcdet.datasets.processor.data_processor import DataProcessor
    f = DataProcessor.mask_boxes_outside_length.__get__(object.__new__(DataProcessor))
    boxes = np.array([[0, 0, 0, 4.0, 1.8, 1.5, 0, -1], [1, 0, 0, 20.0, 1.8, 1.5, 0, -1]], dtype=np.float32)
    out = f({'gt_boxes': boxes}, config={'LENGTH_RANGE': [1.0, 10.0]})
    assert out['gt_boxes'][:, 7].tolist() == [-1.0]
