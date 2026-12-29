"""CPU tests for item 162 (experiments_md 20261003_05 §5): Lyft as a pseudo-labelled TARGET, and tools/analysis/item162.py's configs.

Pins, per the bug-prevention checklist (rules 1, 4, 9):
- with USE_PSEUDO_LABEL in training mode no real Lyft label is left: the boxes are the pseudo-labels', names in the MODEL
  vocabulary (a real 'car' would raise in the ontology map or show up in the boxes);
- ignore-band boxes keep their NEGATIVE class label through prepare_data, with the right class;
- pseudo-boxes are in the shifted loader frame and are not shifted a second time;
- a pseudo-box without a point is dropped, whatever its sign, and no per-box count reaches the batch;
- a frame whose pseudo-label list is empty loads; a frame the file does not hold fails loudly;
- evaluation mode serves the real labels, so scoring is untouched;
- the target loss's sentinel: the ignored boxes get no heatmap peak and a zero-weight centre in CenterHead's targets;
- the pass and student configs equal the teacher's blocks and 29334's SELF_TRAIN apart from the declared keys.
"""
import copy
import os
import pickle
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from easydict import EasyDict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets.lyft.lyft_dataset import LyftDataset  # noqa: E402
import item162 as I  # noqa: E402
import test_lyft_ring_pattern as T40  # noqa: E402

SHIFT = np.array([0.0, 0.0, 1.68], np.float32)


@pytest.fixture(autouse=True)
def _in_tools(monkeypatch):
    monkeypatch.chdir(ROOT / 'tools')


def _load(path):
    c = EasyDict()
    cfg_from_yaml_file(path, c)
    return c


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = T40._infos_and_root(tmp_path, monkeypatch, seed=7)
    e['root'] = tmp_path
    e['teacher'] = _load(I.TEACHER_CFG)
    dc = copy.deepcopy(e['teacher'].DATA_CONFIG_TAR)
    dc.DATA_PATH = str(tmp_path)
    dc.USE_PSEUDO_LABEL = True
    dc.DATA_AUGMENTOR = EasyDict(DISABLE_AUG_LIST=['placeholder'], AUG_CONFIG_LIST=[])
    dc.DATA_PROCESSOR = [p for p in dc.DATA_PROCESSOR if p.NAME != 'shuffle_points']
    e['dc'] = dc
    return e


def _dataset(e, training=True):
    return LyftDataset(dataset_cfg=e['dc'], class_names=e['teacher'].CLASS_NAMES, training=training, root_path=None,
                       logger=mock.MagicMock(), model_ontology=e['teacher'].ONTOLOGY)


def _pseudo(e):
    """Pseudo-labels in the SHIFTED loader frame around real wall points: Car positive, Car ignored, Pedestrian ignored,
    Cyclist positive, and two boxes that hold no point (one positive, one ignored)."""
    pts = e['rows'][:, :3] + SHIFT
    pts = pts[(np.abs(pts[:, 2]) < 1.5)]
    az = np.arctan2(pts[:, 1], pts[:, 0])
    rows = []
    for deg, label, score in ((30, 1, 0.8), (100, -1, 0.25), (170, -2, 0.24), (-60, 3, 0.7)):
        p = pts[np.argmin(np.abs(az - np.radians(deg)))]
        rows.append([p[0], p[1], p[2], 1.0, 1.0, 1.0, 0.1, label, score])
    rows.append([5.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1, 0.9])     # inside the 20 m wall: no point
    rows.append([0.0, 5.0, 0.0, 1.0, 1.0, 1.0, 0.0, -2, 0.25])
    return np.array(rows, np.float32)


def test_the_target_batch_holds_only_the_pseudo_labels(env):
    ds = _dataset(env)
    assert len(ds) == 1                                             # LIDAR_CONFIG 40: the 64-beam frame is left out
    ps = _pseudo(env)
    ds.set_pseudo_labels({env['stem40']: {'gt_boxes': ps.copy()}})
    d = ds[0]
    got = d['gt_boxes']
    assert got.shape == (4, 8)
    np.testing.assert_allclose(got[:, :7], ps[:4, :7], atol=1e-5)   # the loader frame, not shifted again
    assert got[:, 7].tolist() == [1.0, -1.0, -2.0, 3.0]             # the ignore band stays negative, class kept
    real = env['infos'][0]['gt_boxes'][:, :3] + SHIFT
    assert np.min(np.linalg.norm(got[:, None, :3] - real[None], axis=-1)) > 0.05     # no real box among them
    assert 'num_points_in_gt' not in d
    assert d['pos_ps_bbox'].tolist() == [2.0, 0.0, 1.0] and d['ign_ps_bbox'].tolist() == [1.0, 2.0, 0.0]


def test_an_empty_frame_loads_and_a_missing_one_fails(env):
    ds = _dataset(env)
    ds.set_pseudo_labels({env['stem40']: {'gt_boxes': np.zeros((0, 9), np.float32)}})
    assert ds[0]['gt_boxes'].shape[0] == 0
    ds.set_pseudo_labels({'another_frame': {'gt_boxes': np.zeros((0, 9), np.float32)}})
    with pytest.raises(ValueError, match='Cannot find pseudo label'):
        ds[0]


def test_evaluation_mode_serves_the_real_labels(env):
    ds = _dataset(env, training=False)
    with mock.patch.object(LyftDataset, 'prepare_data', side_effect=lambda data_dict: data_dict):
        d = ds[0]
    np.testing.assert_allclose(d['gt_boxes'][:, :3], env['infos'][0]['gt_boxes'][:, :3] + SHIFT, atol=1e-5)
    assert d['gt_names'].tolist() == ['car', 'car'] and 'gt_scores' not in d


def test_ignored_boxes_get_no_peak_and_a_zero_weight_centre(env):
    from pcdet.models.dense_heads.center_head import CenterHead
    ds = _dataset(env)
    ds.set_pseudo_labels({env['stem40']: {'gt_boxes': _pseudo(env)}})
    gt = ds[0]['gt_boxes']
    cfg, dc = env['teacher'], env['dc']
    head = CenterHead.__new__(CenterHead)
    torch.nn.Module.__init__(head)
    head.model_cfg = cfg.MODEL.DENSE_HEAD
    head.class_names, head.class_names_each_head = list(cfg.CLASS_NAMES), [list(cfg.CLASS_NAMES)]
    head.point_cloud_range = np.array(dc.POINT_CLOUD_RANGE, np.float32)
    head.voxel_size = [p for p in dc.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels'][0].VOXEL_SIZE
    t = head.assign_targets(torch.from_numpy(gt[None]).float().clone(), feature_map_size=[376, 376])
    hm, mask = t['heatmaps'][0][0], t['heatmap_masks'][0][0]
    assert [int(hm[c].eq(1).sum()) for c in range(3)] == [1, 0, 1]
    for b in gt[gt[:, 7] < 0]:
        r, c = int((b[1] + 75.2) / 0.4), int((b[0] + 75.2) / 0.4)
        assert mask[r, c] == 0 and hm[:, r, c].max() < 1


def test_self_train_is_the_waymo_to_nuscenes_rows_block_but_for_the_cuts(tmp_path):
    out = tmp_path / 'student.yaml'
    out.write_text(I.student_text([0.2, 0.3, 0.4], [0.1, 0.2, 0.3], 'pos_ps_box=(1, 2, 3) ign_ps_box=(1, 2, 3)'))
    s, t = I.plain(_load(str(out))), I.plain(_load(I.TEACHER_CFG))
    tmpl = I.plain(_load(I.TEMPLATE_CFG))
    st = s.pop('SELF_TRAIN')
    assert st.pop('SCORE_THRESH') == [0.2, 0.3, 0.4] and st.pop('NEG_THRESH') == [0.1, 0.2, 0.3]
    want = tmpl['SELF_TRAIN']
    want.pop('SCORE_THRESH'), want.pop('NEG_THRESH')
    assert st == want and st['PROG_AUG']['UPDATE_AUG'] == [2, 4, 5]
    assert s['DATA_CONFIG_TAR'].pop('USE_PSEUDO_LABEL') is True
    assert s == t                                                    # everything else is the teacher's row
    assert s['OPTIMIZATION'] == tmpl['OPTIMIZATION'] and s['MODEL'] == tmpl['MODEL']


def test_pass_configs():
    t = _load(I.TEACHER_CFG)
    a, b, base = I.rule_a_cfg(t), I.rule_b_cfg(t), I.plain(t)
    assert a['DATA_CONFIG_TAR'].pop('USE_PSEUDO_LABEL') is True
    assert a['DATA_CONFIG_TAR'] == base['DATA_CONFIG_TAR'] and a['DATA_CONFIG_TAR']['DATA_SPLIT']['train'] == 'train'
    w = b['DATA_CONFIG_TAR']
    assert w.pop('USE_PSEUDO_LABEL') is True and w['RING_PATTERN'].pop('APPLY_AT_EVAL') is True
    assert w.pop('DATA_SPLIT') == {'train': 'val', 'test': 'val'} and w.pop('SAMPLED_INTERVAL') == {'train': 5, 'test': 5}
    src = base['DATA_CONFIG']
    src.pop('DATA_SPLIT'), src.pop('SAMPLED_INTERVAL')
    assert w == src and len(w['RING_PATTERN']['ELEVATIONS_DEG']) == 40


def test_lyft40_stems_are_the_loader_filter():
    infos = [{'lidar_path': 'lidar/host-a004_lidar1_1.bin'}, {'lidar_path': 'lidar/host-a101_lidar1_2.bin'},
             {'lidar_path': 'lidar/host-a102_lidar1_3.bin'}, {'lidar_path': 'lidar/host-a011_lidar1_4.bin'}]
    assert I.HOSTS_64 == LyftDataset.LIDAR_64_HOSTS
    assert I.lyft40_stems(infos) == {'host-a004_lidar1_1', 'host-a011_lidar1_4'}


def test_the_committed_student_config():
    if not os.path.exists(I.STUDENT_CFG):
        pytest.skip('the cut passes have not run')
    s, t = I.plain(_load(I.STUDENT_CFG)), I.plain(_load(I.TEACHER_CFG))
    st = s.pop('SELF_TRAIN')
    score, neg = st['SCORE_THRESH'], st['NEG_THRESH']
    assert all(0 < n <= x <= 1.01 for x, n in zip(score, neg)) and st == I.self_train(_load(I.TEACHER_CFG), score, neg)
    assert s['DATA_CONFIG_TAR'].pop('USE_PSEUDO_LABEL') is True and s == t
