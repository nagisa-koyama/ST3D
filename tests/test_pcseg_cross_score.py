"""Scoring a PandaSet model on nuScenes (experiments_md episodes/20261227_02 §5.1): the raw vocabularies, the 8-class
tables, the axis turn, the per-frame count tables and their merge (bug_prevention_checklist rules 1, 2, 4, 8)."""
import json
import os
import sys

import numpy as np
import pytest

from pcseg import IGNORE
from pcseg import cross_score as cs
from pcseg.class_map import (MAPS, NUSCENES16_TO_3DLP8, NUSCENES_LIDARSEG16_NAMES, NUSCENES_RAW32_NAMES,
                             PANDASET_3DLP8_NAMES, PANDASET_3DLP8_RAW_TO_NAME, PANDASET_SCALR17_NAMES,
                             PANDASET_SCALR17_RAW_TO_NAME, SCALR17_TO_3DLP8, build_class_map)
from pcseg.losses_metrics import ConfusionMatrix

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
INDEX = '/home/koyama/data/pcseg/nuscenes_lidarseg_index_v1.json'
LIDARSEG = '/home/koyama/data/nuscenes_lidarseg_v1_0'
NUSCENES = '/home/koyama/data/nuscenes_full_v_1_0/v1.0-trainval'
HEIGHTS = '/home/koyama/data/pcseg/nuslat/ground_height.json'
_have_data = all(os.path.exists(p) for p in (INDEX, LIDARSEG, NUSCENES))
needs_data = pytest.mark.skipif(not _have_data, reason='nuScenes data or the pcseg index absent')

# 3DLabelProp mapping/ns.py, "pandaset" (github.com/JulesSanchez/3DLabelProp at 202127f), verbatim.
PUBLISHED_LABELS = ["2-wheeled", "Pedestrian", "Driveable Ground", "Sidewalk", "Other Ground", "Manmade", "Vegetation",
                    "4-Wheeled"]
PUBLISHED_SOURCE_TO_COMMON = {-1: -1, 0: 5, 1: 0, 2: 7, 3: 7, 4: 7, 5: 0, 6: 1, 7: 5, 8: 7, 9: 7, 10: 2, 11: 4, 12: 3,
                              13: 4, 14: 5, 15: 6}
PUBLISHED_NAME = dict(zip(PUBLISHED_LABELS, PANDASET_3DLP8_NAMES))


def _tools(name):
    cwd = os.getcwd()
    os.chdir(TOOLS)                                                        # the configs' _BASE_CONFIG_ are relative
    try:
        import train_seg
        return train_seg, train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name)
    finally:
        os.chdir(cwd)


# --- class tables ----------------------------------------------------------------------------------------------------

def test_nuscenes_side_of_the_8_classes_equals_the_published_table():
    assert PUBLISHED_NAME['2-wheeled'] == 'two_wheeled' and PUBLISHED_NAME['4-Wheeled'] == 'four_wheeled'
    for i, name in enumerate(NUSCENES_LIDARSEG16_NAMES):
        assert NUSCENES16_TO_3DLP8[name] == PUBLISHED_NAME[PUBLISHED_LABELS[PUBLISHED_SOURCE_TO_COMMON[i]]], name
    m16, m8 = build_class_map('nuscenes_lidarseg16'), build_class_map('nuscenes_3dlp8')
    a, b = m16(np.arange(32)), m8(np.arange(32))
    assert np.array_equal(a == IGNORE, b == IGNORE)                        # what the 16 classes ignore stays ignored
    for raw in np.flatnonzero(a != IGNORE):
        assert m8.names[b[raw]] == NUSCENES16_TO_3DLP8[m16.names[a[raw]]]


def test_output_side_follows_the_published_pandaset_table():
    """Every raw class with a place in both PandaSet tables goes to the same common class through the model's 17 classes,
    but for the raw classes that share the output other_vehicle with the vehicles."""
    assert set(SCALR17_TO_3DLP8) == set(PANDASET_SCALR17_NAMES)
    assert set(SCALR17_TO_3DLP8.values()) == set(PANDASET_3DLP8_NAMES)
    differ = {raw for raw, n17 in PANDASET_SCALR17_RAW_TO_NAME.items()
              if n17 is not None and SCALR17_TO_3DLP8[n17] != PANDASET_3DLP8_RAW_TO_NAME[raw]}
    assert differ == {21, 27, 28, 29}                                      # pedicab; train, trolley, tram
    assert {PANDASET_SCALR17_RAW_TO_NAME[r] for r in differ} == {'other_vehicle'}


@pytest.mark.skipif(not os.path.isfile(os.path.join(LIDARSEG, 'v1.0-trainval', 'category.json')),
                    reason='nuScenes-lidarseg absent')
def test_raw32_names_equal_category_json():
    cats = json.load(open(os.path.join(LIDARSEG, 'v1.0-trainval', 'category.json')))
    assert [n for _, n in sorted((c['index'], c['name']) for c in cats)] == NUSCENES_RAW32_NAMES


@pytest.mark.parametrize('name,n', [('nuscenes_raw32', 32), ('pandaset_raw43', 43)])
def test_raw_maps_are_the_identity_and_raise_outside(name, n):
    m = MAPS[name]()
    assert m.num_classes == n and np.array_equal(m(np.arange(n)), np.arange(n))
    for bad in (-1, n, 255):
        with pytest.raises(ValueError):
            m(np.array([bad]))


# --- count tables and merge ------------------------------------------------------------------------------------------

def test_count_table_and_merge_equal_a_confusion_matrix_of_the_merged_labels():
    rng = np.random.default_rng(0)
    raw, pred = rng.integers(0, 32, 20000), rng.integers(0, 17, 20000)
    table = cs.count_table(pred, raw, 32, 17)
    assert table.sum() == 20000 and table[31, 16] == ((raw == 31) & (pred == 16)).sum()
    m8 = build_class_map('nuscenes_3dlp8')
    got = cs.merge(table, m8, PANDASET_SCALR17_NAMES, SCALR17_TO_3DLP8)
    ref = ConfusionMatrix(8)
    to8 = np.array([m8.names.index(SCALR17_TO_3DLP8[n]) for n in PANDASET_SCALR17_NAMES])
    ref.update(to8[pred], m8(raw))                                         # masks IGNORE
    assert np.array_equal(got, ref.mat)
    assert got.sum() == (m8(raw) != IGNORE).sum()


def test_count_table_raises_on_sentinels_and_bad_ranges():
    ok = np.zeros(3, dtype=np.int64)
    for pred, raw in ((ok, np.array([0, -1, 2])), (ok, np.array([0, 32, 2])), (np.array([0, -1, 2]), ok),
                      (np.array([0, 17, 2]), ok), (ok, np.zeros(2, dtype=np.int64))):
        with pytest.raises(ValueError):
            cs.count_table(pred, raw, 32, 17)
    assert cs.count_table([], [], 32, 17).sum() == 0


def test_merge_raises_on_a_table_that_misses_an_output_or_has_another_shape():
    m8 = build_class_map('nuscenes_3dlp8')
    t = np.ones((32, 17), dtype=np.int64)
    part = {k: v for k, v in SCALR17_TO_3DLP8.items() if k != 'road'}
    with pytest.raises(ValueError):
        cs.merge(t, m8, PANDASET_SCALR17_NAMES, part)
    with pytest.raises(ValueError):
        cs.merge(t.T, m8, PANDASET_SCALR17_NAMES, SCALR17_TO_3DLP8)
    with pytest.raises(ValueError):
        cs.merge(t, build_class_map('pandaset_3dlp8'), PANDASET_SCALR17_NAMES, SCALR17_TO_3DLP8)


def test_evaluate_cross_splits_the_batch_into_frames():
    """Two frames of unequal length: each table holds its own frame's points, through the inverse map."""
    import torch

    class Fake(torch.nn.Module):
        def forward(self, b):
            return torch.nn.functional.one_hot(b['feat'][:, 0].long(), 17).float()
    batch = {'frame_key': ['a', 'b'], 'grid_coord': torch.zeros(5, 3, dtype=torch.int32),
             'feat': torch.tensor([[0.], [1.], [2.], [3.], [16.]]), 'offset': torch.tensor([2, 5]),
             'segment': torch.zeros(5, dtype=torch.long), 'inverse': torch.tensor([0, 0, 1, 2, 3, 4, 4]),
             'origin_segment': torch.tensor([5, 6, 7, 8, 9, 31, 31]), 'origin_offset': torch.tensor([3, 7])}
    keys, t = cs.evaluate_cross(Fake(), [batch], 32, 17, torch.device('cpu'))
    assert keys == ['a', 'b'] and t.shape == (2, 32, 17)
    assert t[0].sum() == 3 and t[0, 5, 0] == t[0, 6, 0] == t[0, 7, 1] == 1
    assert t[1].sum() == 4 and t[1, 8, 2] == t[1, 9, 3] == 1 and t[1, 31, 16] == 2
    with pytest.raises(ValueError):
        cs.evaluate_cross(Fake(), [batch], 32, 16, torch.device('cpu'))


# --- axes, height, datasets ------------------------------------------------------------------------------------------

def test_turn_axes_is_a_rotation_and_none_is_the_identity():
    from pcseg.nuscenes_seg import turn_axes
    xyz = np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32)
    assert turn_axes(xyz, None) is xyz
    r = turn_axes(np.eye(3), 'x_forward').T                                # columns: where x, y, z go
    assert np.allclose(np.linalg.det(r), 1) and np.allclose(r @ r.T, np.eye(3))
    assert np.allclose(turn_axes(xyz, 'x_forward'), xyz @ r.T)
    assert turn_axes(xyz, 'x_forward').dtype == np.float32
    with pytest.raises(ValueError):
        turn_axes(xyz, 'y_forward')


@pytest.mark.skipif(not os.path.isfile(os.path.join(NUSCENES, 'v1.0-trainval', 'calibrated_sensor.json')),
                    reason='nuScenes tables absent')
def test_the_turned_x_axis_is_the_cars_forward_axis():
    """nuScenes' ego frame has x forward, y left. The LIDAR_TOP calibration takes the turned axes onto it within 3 deg."""
    from pyquaternion import Quaternion
    from pcseg.nuscenes_seg import turn_axes
    d = os.path.join(NUSCENES, 'v1.0-trainval')
    top = {s['token'] for s in json.load(open(os.path.join(d, 'sensor.json'))) if s['channel'] == 'LIDAR_TOP'}
    cal = [c for c in json.load(open(os.path.join(d, 'calibrated_sensor.json'))) if c['sensor_token'] in top]
    assert len(cal) >= 10
    r = turn_axes(np.eye(3), 'x_forward').T                                # stored -> turned
    for c in cal:
        ego_from_turned = Quaternion(c['rotation']).rotation_matrix @ r.T
        ang = np.rad2deg(np.arccos((np.trace(ego_from_turned) - 1) / 2))
        assert ang < 3, (c['token'], ang)


@needs_data
def test_target_config_over_44_frames():
    """The target clouds are G0's points turned and raised, the labels are the raw bytes, and the frames are the whole
    val split; without AXES the reader is unchanged."""
    from pcseg.nuscenes_seg import NuScenesSeg
    train_seg, cfg = _tools('target-nuscenes-as-pandaset64')
    val, stats = train_seg.build_datasets(cfg)['val'], train_seg.build_stats_dataset(cfg)
    _, g0 = _tools('spunet-nuscenes')
    ref = train_seg.build_datasets(g0)['val']
    assert len(val) == 6019 and not val.training and val.axes == 'x_forward'
    assert len(stats) == 28130 and stats.split == 'train' and not stats.training and stats.axes == 'x_forward'
    assert np.array_equal(stats.shift, val.shift) and ref.axes is None
    for i in np.linspace(0, 6018, 44).round().astype(int):
        c, s, raw, key = val.load(int(i))
        c0, s0, seg0, key0 = ref.load(int(i))
        disk = np.fromfile(os.path.join(NUSCENES, val.frames[i][1]), dtype=np.float32).reshape(-1, 5)
        lab = np.fromfile(os.path.join(LIDARSEG, val.frames[i][2]), dtype=np.uint8)
        assert key == key0 == val.frames[i][0] and np.array_equal(raw, lab)
        assert np.array_equal(c0, disk[:, :3]) and np.array_equal(s, s0)   # identity setting: as stored
        assert np.array_equal(c[:, 0], disk[:, 1]) and np.array_equal(c[:, 1], -disk[:, 0])
        assert np.allclose(c[:, 2], disk[:, 2] + 1.807, atol=1e-5)
        assert np.array_equal(build_class_map('nuscenes_lidarseg16')(raw), seg0)
    with pytest.raises(ValueError):
        NuScenesSeg(dict(val.cfg, FACTOR_OPS={'INTENSITY': {}}), False)


@pytest.mark.skipif(not os.path.isfile(HEIGHTS), reason='ground heights absent')
def test_the_height_is_rule_g_of_the_measured_grounds():
    _, cfg = _tools('target-nuscenes-as-pandaset64')
    _, src = _tools('spunet-pandaset64-xyz')
    h = json.load(open(HEIGHTS))
    assert src.DATA.SHIFT_COOR == [0.0, 0.0, h['S_src']]
    assert abs(h['g_src'] + h['S_src'] - h['g_tgt'] - h['rule_G']) < 1e-9
    assert cfg.DATA.SHIFT_COOR == [0.0, 0.0, round(h['rule_G'], 3)]


def test_script_checks_the_two_configs():
    import score_cross
    _, model = _tools('spunet-pandaset64-xyz')
    _, target = _tools('target-nuscenes-as-pandaset64')
    _, raw64 = _tools('target-pandaset64-raw')
    score_cross.check_configs(model, target)
    score_cross.check_configs(model, raw64)
    assert dict(raw64.DATA, CLASS_MAP=None) == dict(model.DATA, CLASS_MAP=None)
    _, with_intensity = _tools('spunet-pandaset64')
    _, merged = _tools('spunet-nuscenes')
    with pytest.raises(ValueError):
        score_cross.check_configs(with_intensity, target)
    with pytest.raises(ValueError):
        score_cross.check_configs(model, merged)
