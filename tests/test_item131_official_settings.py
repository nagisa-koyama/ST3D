"""Item 131 (O): every setting but the model as released (experiments_md T05 §5 item 131 (O)). ANALYSIS rows.

Checks, against the release's own files (CVMI-Lab/ST3D @ 8100ff4, copy in /home/koyama/data/released_repos/ST3D),
that the resolved (O) configs carry the released data, augmentation, voxel, post-processing, optimizer and
self-training values, that the model is item 51's CenterPoint with one class, that the one-class head keeps the
pseudo-label ignore band out of the positives, and that the start pick reads the training log correctly.
"""
import os
import sys
from pathlib import Path

import pytest
import torch
import yaml
from easydict import EasyDict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_center_head_ignore_regions import _box, _head, _pix, FMAP  # noqa: E402

from pcdet.config import cfg_from_yaml_file  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REL = Path('/home/koyama/data/released_repos/ST3D/tools/cfgs')
START = 'cfgs/da-ieee-access/item131/centerpoint-car-official-start-nuscenes2kitti.yaml'
ST = 'cfgs/da-ieee-access/item131/centerpoint-car-official-st3dpp-nuscenes2kitti.yaml'
ITEM51 = 'cfgs/da-ieee-access/item51/centerpoint-st3dpp-nuscenes2kitti.yaml'

needs_release = pytest.mark.skipif(not REL.exists(), reason='released ST3D copy not present')


def _load(path):
    old = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(old)


def _rel(name):
    return yaml.safe_load(open(REL / name))


def _flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key + '.'))
        else:
            out[key] = v
    return out


def _plain(x):
    """EasyDict / list tree -> plain dict / list, for == against yaml.safe_load."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return x


@pytest.fixture(scope='module')
def start():
    return _load(START)


@pytest.fixture(scope='module')
def st():
    return _load(ST)


def _common_data_checks(c):
    nus, kit = _rel('dataset_configs/da_nuscenes_kitti_dataset.yaml'), _rel('dataset_configs/da_kitti_dataset.yaml')
    assert list(c.CLASS_NAMES) == ['Car']
    assert _plain(c.MODEL.DENSE_HEAD.CLASS_NAMES_EACH_HEAD) == [['Car']]
    assert list(c.DATA_CONFIG.SHIFT_COOR) == [0.0, 0.0, 1.8]
    assert list(c.DATA_CONFIG_TAR.SHIFT_COOR) == [0.0, 0.0, 1.6]
    assert c.DATA_CONFIG.MAX_SWEEPS == 1
    assert _plain(c.DATA_CONFIG.DATA_PROCESSOR) == nus['DATA_PROCESSOR']
    assert _plain(c.DATA_CONFIG_TAR.DATA_PROCESSOR) == kit['DATA_PROCESSOR']
    assert list(c.DATA_CONFIG.POINT_CLOUD_RANGE) == nus['POINT_CLOUD_RANGE']
    assert list(c.DATA_CONFIG_TAR.POINT_CLOUD_RANGE) == kit['POINT_CLOUD_RANGE']
    assert c.DATA_CONFIG.FILTER_MIN_POINTS_IN_GT == nus['FILTER_MIN_POINTS_IN_GT']
    assert _plain(c.DATA_CONFIG.INFO_PATH) == nus['INFO_PATH']
    assert list(c.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list) == ['x', 'y', 'z']
    assert list(c.DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list) == ['x', 'y', 'z']
    assert c.DATA_CONFIG_TAR.FOV_POINTS_ONLY is False
    assert c.DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER is True
    for pp in (c.MODEL.DENSE_HEAD.POST_PROCESSING, c.MODEL.POST_PROCESSING):
        assert pp.SCORE_THRESH == 0.1
        assert pp.NMS_CONFIG.NMS_TYPE == 'nms_gpu'
        assert pp.NMS_CONFIG.NMS_THRESH == 0.01
        assert pp.NMS_CONFIG.NMS_PRE_MAXSIZE == 4096 and pp.NMS_CONFIG.NMS_POST_MAXSIZE == 500
        assert not pp.get('PER_CLASS_NMS', False)          # one class: class-agnostic = per class


def _optimization_checks(ours, released):
    for k, v in released.items():
        if k == 'BATCH_SIZE_PER_GPU':
            continue
        assert _plain(ours[k]) == v, k
    # the release: 8 GPUs x 4; ours: 4 GPUs x 8 (BATCH=32 at the launcher)
    assert released['BATCH_SIZE_PER_GPU'] == 4 and ours.BATCH_SIZE_PER_GPU == 8


@needs_release
def test_start_matches_the_released_pretraining(start):
    rel = _rel('da-nuscenes-kitti_models/secondiou/secondiou_old_anchor_ros.yaml')
    _common_data_checks(start)
    assert _plain(start.DATA_CONFIG.DATA_AUGMENTOR) == rel['DATA_CONFIG']['DATA_AUGMENTOR']
    _optimization_checks(start.OPTIMIZATION, rel['OPTIMIZATION'])
    assert start.OPTIMIZATION.NUM_EPOCHS == 50 and start.OPTIMIZATION.NUM_EPOCHS_TO_EVAL == 50
    assert 'SELF_TRAIN' not in start


@needs_release
def test_st3dpp_matches_the_released_self_training(st):
    rel = _rel('da-nuscenes-kitti_models/secondiou_st3d/secondiou_st3d++_ros_car.yaml')
    _common_data_checks(st)
    assert _plain(st.DATA_CONFIG.DATA_AUGMENTOR) == rel['DATA_CONFIG']['DATA_AUGMENTOR']
    assert _plain(st.DATA_CONFIG_TAR.DATA_AUGMENTOR) == rel['DATA_CONFIG_TAR']['DATA_AUGMENTOR']
    assert st.DATA_CONFIG_TAR.USE_PSEUDO_LABEL is True
    _optimization_checks(st.OPTIMIZATION, rel['OPTIMIZATION'])
    assert st.OPTIMIZATION.NUM_EPOCHS_TO_EVAL == 30

    ours, r = st.SELF_TRAIN, rel['SELF_TRAIN']
    for k in ('SCORE_THRESH', 'NEG_THRESH', 'UPDATE_PSEUDO_LABEL', 'UPDATE_PSEUDO_LABEL_INTERVAL', 'DSNORM',
              'MEMORY_ENSEMBLE', 'PROG_AUG'):
        assert _plain(ours[k]) == r[k], k
    assert str(ours.INIT_PS) == str(r['INIT_PS']) == 'None'
    for k in ('USE_DATA', 'USE_GRAD', 'LOSS_WEIGHT'):
        assert ours.SRC[k] == r['SRC'][k], k
    assert r['SRC']['SEP_LOSS_WEIGHTS'] == [0.0, 1.0, 0.0]           # [cls, box, iou]
    assert _plain(ours.SRC.SEP_LOSS_WEIGHTS) == {'HM_CLASS_WEIGHTS': [0.0], 'LOC_WEIGHT': 1.0}
    assert ours.TAR.LOSS_WEIGHT == r['TAR']['LOSS_WEIGHT'] and r['TAR']['SEP_LOSS_WEIGHTS'] == [1.0, 1.0, 1.0]
    assert 'SEP_LOSS_WEIGHTS' not in ours.TAR                         # absent = every term at 1
    # the released loop: the model under training labels the target every 2 epochs, no AdaBN start
    assert ours.TEACHER_IS_STUDENT is True and ours.FROZEN_TEACHER_SINGLE_PASS is False
    assert ours.EPOCH_FOLLOWS == 'target'
    assert 'MODEL_ADABN' not in ours


def test_the_model_is_item51s_centerpoint_with_one_class(start, st):
    base, new = _flatten(_load(ITEM51).MODEL), _flatten(st.MODEL)
    diff = {k for k in set(base) | set(new) if base.get(k, '<absent>') != new.get(k, '<absent>')}
    assert diff == {'DENSE_HEAD.CLASS_NAMES_EACH_HEAD',
                    'DENSE_HEAD.POST_PROCESSING.SCORE_THRESH', 'DENSE_HEAD.POST_PROCESSING.NMS_CONFIG.NMS_THRESH',
                    'POST_PROCESSING.SCORE_THRESH', 'POST_PROCESSING.NMS_CONFIG.NMS_THRESH'}
    assert _flatten(start.MODEL) == new


def test_only_the_nuscenes_car_class_becomes_car():
    from pcdet.utils.ontology_mapping import get_ontology_mapping
    m = get_ontology_mapping('nuscenes', 'kitti')
    assert {k for k, v in m.items() if v == 'Car'} == {'car'}       # trucks, buses, trailers are dropped


def test_one_class_head_keeps_the_ignore_band_out_of_the_positives():
    """Pseudo-label ignore band = negative label (-1 for Car). With one class numpy's names[-1] IS 'Car', so a
    regression of the 2026-10-06 bug would turn it into a positive Car here."""
    head = _head()
    head.class_names, head.class_names_each_head = ['Car'], [['Car']]
    gt = torch.tensor([[_box(-6, -6, 1), _box(6, 6, -1), [0.0] * 8]], dtype=torch.float32)
    t = head.assign_targets(gt, feature_map_size=FMAP)
    hm, mask = t['heatmaps'][0][0], t['heatmap_masks'][0][0]
    assert hm.shape[0] == 1
    assert int(hm.eq(1).sum()) == 1 and hm[0][_pix(-6, -6)] == 1
    assert hm[0][_pix(6, 6)] < 1 and mask[_pix(6, 6)] == 0 and mask[_pix(-6, -6)] == 1
    assert int(t['masks'][0].sum()) == 1


# --- the start pick -------------------------------------------------------------------------------------------------
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item131_O_start_pick as pk  # noqa: E402


def _block(epoch, bev, d3, path='/storage/wandb/run-x-abc/files/ckpt'):
    return '\n'.join([
        'INFO  ==> Loading parameters from checkpoint %s/checkpoint_epoch_%d.pth to GPU' % (path, epoch),
        'Car AP_R40@0.70, 0.70, 0.70:',
        'bbox AP:90.0, 80.0, 70.0',
        'bev  AP:%.4f, %.4f, %.4f' % (bev + 5, bev, bev - 5),
        '3d   AP:%.4f, %.4f, %.4f' % (d3 + 5, d3, d3 - 5),
        'aos  AP:1.0, 1.0, 1.0',
        'Car AP_R40@0.70, 0.50, 0.50:',
        'bbox AP:90.0, 80.0, 70.0',
        'bev  AP:%.4f, %.4f, %.4f' % (bev + 9, bev + 8, bev + 7),
        '3d   AP:%.4f, %.4f, %.4f' % (d3 + 9, d3 + 8, d3 + 7),
        'aos  AP:1.0, 1.0, 1.0',
    ])


def test_pick_takes_the_highest_moderate_bev_earliest_on_ties():
    text = '\n'.join([_block(1, 50.0, 10.0), _block(2, 60.0, 12.0), _block(3, 60.0, 30.0)])
    best, s, rows, _ = pk.pick(text, 3)
    assert best == 2 and s['final_bev'] == 60.0 and [r[0] for r in rows] == [1, 2, 3]
    assert pk.checkpoint_paths(text)[2] == '/home/koyama/data/wandb/run-x-abc/files/ckpt/checkpoint_epoch_2.pth'


def test_pick_refuses_a_missing_epoch_and_the_later_scoring_wins():
    text = '\n'.join([_block(1, 50.0, 10.0), _block(3, 55.0, 12.0)])
    with pytest.raises(ValueError, match=r'\[2\]'):
        pk.pick(text, 3)
    text = '\n'.join([_block(1, 70.0, 10.0), _block(2, 60.0, 12.0), _block(1, 40.0, 9.0)])
    assert pk.pick(text, 2)[0] == 2
