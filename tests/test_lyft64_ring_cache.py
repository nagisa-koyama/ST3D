"""CPU tests for RING_PATTERN on Lyft-64 (experiments_md 20261003_05 §5 item 121): the v2 cache tool
(tools/analysis/lyft64_ring_cache.py) and the loader key RING_PATTERN.PLATFORM (pcdet/datasets/lyft/lyft_dataset.py).

Pins, per the bug-prevention checklist:
- cache alignment: the tool's entry for a synthetic moving 64-beam .bin (laser-major, motion-compensated, previous and
  next poses) is accepted by the loader's raw cloud, and its ring ids are the true lasers;
- the tool refuses rings that are not stored-order segments;
- PLATFORM '64': only 64-beam frames enter, the mask is the cache's RING_PATTERN on the RAW scan before SHIFT_COOR, and the
  labels pass untouched;
- refusals: PLATFORM 64 under LIDAR_CONFIG 40, N_RINGS that is not the platform's, an unknown platform, and a 40-beam
  frame's entry under N_RINGS 64; absent PLATFORM keeps the 40-beam behaviour (tests/test_lyft_ring_pattern.py).
"""
import copy
import os
import pickle
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from easydict import EasyDict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
import lyft64_ring_cache as T  # noqa: E402  (the cache tool)
import lyft_deskew_rings as ldr  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets.lyft import lyft_ring_pattern as RP  # noqa: E402
from pcdet.datasets.lyft.lyft_dataset import LyftDataset  # noqa: E402
from test_lyft_rings_v2 import scan  # noqa: E402
from test_lyft_ring_pattern import LEV40, wall_scan  # noqa: E402

PRM = {'period': 0.1, 'ref': 1.0, 'az_start': -1.6499929524499515}
CFG_P = 'cfgs/da-ieee-access/centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml'
STEM64 = 'host-a101_lidar1_1000000000000000002'
STEM40 = 'host-a004_lidar1_1000000000000000001'


def moving64(seed=0):
    """A moving 64-beam scan as Lyft stores it (test_lyft_rings_v2.scan), as .bin rows; (rows, true ring, frame)."""
    xyz, ring, fr, _ = scan(n_lasers=64, spacing=0.42, el_top=2.0, step=0.4, seed=seed, junk=20,
                            offsets=np.linspace(-2.0, 2.0, 64), wiggle=(0.4, -0.3))
    rows = np.c_[xyz, np.full(len(xyz), 100.0), np.ones(len(xyz))].astype(np.float32)
    return rows, ring, fr


def tool_entry(tmp_path, monkeypatch, rows, fr, name=STEM64):
    """Write `rows` as a Lyft .bin and run the CACHE TOOL's own per-frame code on it."""
    (tmp_path / 'lidar').mkdir(exist_ok=True)
    rows.astype(np.float32).tofile(str(tmp_path / 'lidar' / (name + '.bin')))
    f = dict(fr, lidar_path='lidar/%s.bin' % name, token='tok_' + name)
    monkeypatch.setattr(ldr, 'ROOT', str(tmp_path) + '/')
    T.init_worker([f], PRM)
    return T.one_frame(0)


def test_tool_entry_holds_the_true_lasers_and_is_accepted_by_the_loader_cloud(tmp_path, monkeypatch):
    rows, ring, fr = moving64()
    stem, rec, entry = tool_entry(tmp_path, monkeypatch, rows, fr)
    assert stem == STEM64 and rec['rings'] == 64 and rec['next_pose'] and rec['tilt_deg'] is not None
    np.testing.assert_array_equal(RP.ring_ids(entry['counts']), ring)
    from test_lyft_ring_pattern import loader_points
    pts = loader_points(tmp_path, {'lidar_path': 'lidar/%s.bin' % STEM64, 'sweeps': []})
    RP.check_entry(STEM64, entry, pts, 64)
    with pytest.raises(AssertionError, match='recovered rings'):
        RP.check_entry(STEM64, entry, pts, 40)


def test_tool_refuses_rings_that_are_not_stored_order_segments():
    assert T.segments(np.array([0, 0, 1, 1, 2]), 3).tolist() == [2, 2, 1]
    for bad, n in ((np.array([0, 1, 0, 1]), 2), (np.array([1, 1, 2]), 3), (np.array([0, 0, 2]), 3)):
        with pytest.raises(AssertionError):
            T.segments(bad, n)


def _root(tmp_path, monkeypatch):
    """A synthetic Lyft root: one 64-beam moving scan (cached by the v2 tool, listed) and one 40-beam wall scan."""
    rows64, _, fr = moving64(seed=1)
    _, _, entry = tool_entry(tmp_path, monkeypatch, rows64, fr)
    rows40, _ = wall_scan(LEV40, step=0.5)
    rows40.tofile(str(tmp_path / 'lidar' / (STEM40 + '.bin')))
    infos = []
    for stem in (STEM64, STEM40):
        infos.append({'lidar_path': 'lidar/%s.bin' % stem, 'token': 'tok_' + stem, 'sweeps': [], 'ref_from_car': np.eye(4),
                      'gt_boxes': np.array([[20.0, 0.0, 0.0, 4.0, 2.0, 1.6, 0.3]], np.float32),
                      'gt_names': np.array(['car'])})
    ver = tmp_path / 'trainval'
    ver.mkdir()
    (ver / 'lidar').symlink_to(tmp_path / 'lidar')
    for split in ('train', 'val'):
        pickle.dump(infos, open(ver / ('lyft_infos_%s.pkl' % split), 'wb'))
    cache = tmp_path / 'rings64.pkl'
    pickle.dump({'meta': {'platform': '64'}, 'frames': {STEM64: entry}}, open(cache, 'wb'))
    lst = tmp_path / 'kept64.txt'
    lst.write_text(STEM64 + '\n')
    return dict(rows=rows64, entry=entry, cache=cache, lst=lst, infos=infos)


def _cfg(env, **over):
    cfg = EasyDict()
    cwd = Path.cwd()
    try:
        os.chdir(ROOT / 'tools')
        cfg_from_yaml_file(CFG_P, cfg)
    finally:
        os.chdir(cwd)
    dc = copy.deepcopy(cfg.DATA_CONFIGS.LYFT_40BEAM)
    dc.DATA_PATH = str(env['cache'].parent)
    dc.LIDAR_CONFIG = 64
    dc.KEEP_FRAMES = EasyDict(LIST=str(env['lst']), SHA256=RP.file_sha256(env['lst']))
    dc.RING_PATTERN = EasyDict(PLATFORM='64', RING_CACHE=str(env['cache']), SHA256=RP.file_sha256(env['cache']),
                               N_RINGS=64, SPACING_DEG=1.33, AZ_RES_DEG=0.332)
    for k, v in over.items():
        if isinstance(v, dict) and k in dc and not isinstance(v, EasyDict):
            dc[k].update(v)
        elif v is None:
            dc.pop(k, None)
        else:
            dc[k] = v
    return cfg, dc


def _dataset(cfg, dc, training=True):
    return LyftDataset(dataset_cfg=dc, class_names=cfg.CLASS_NAMES, training=training, root_path=None,
                       logger=mock.MagicMock(), model_ontology=cfg.get('ONTOLOGY'))


def test_platform_64_masks_the_raw_64beam_scan_before_the_shift_and_keeps_labels(tmp_path, monkeypatch):
    env = _root(tmp_path, monkeypatch)
    cfg, dc = _cfg(env)
    ds = _dataset(cfg, dc)
    assert [Path(i['lidar_path']).stem for i in ds.infos] == [STEM64]     # the 40-beam frame never enters
    with mock.patch.object(LyftDataset, 'prepare_data', side_effect=lambda data_dict: data_dict):
        np.random.seed(4)
        seen = ds[0]
        _, dc0 = _cfg(env, RING_PATTERN=None)
        np.random.seed(4)
        base = _dataset(cfg, dc0)[0]                                      # the same loader without the key
    np.random.seed(4)
    keep = RP.ring_pattern_keep(STEM64, env['rows'], env['entry'], dc.RING_PATTERN)
    assert 0 < keep.sum() < len(keep)
    shift = np.array(dc.SHIFT_COOR, np.float32)
    np.testing.assert_array_equal(seen['points'][:, :3], env['rows'][keep, :3] + shift)
    np.testing.assert_array_equal(base['points'][:, :3], env['rows'][:, :3] + shift)
    np.testing.assert_array_equal(seen['gt_boxes'], base['gt_boxes'])
    assert seen['gt_names'].tolist() == base['gt_names'].tolist() == ['car']


@pytest.mark.parametrize('over,msg', [
    ({'LIDAR_CONFIG': 40}, '64-beam'),
    ({'RING_PATTERN': {'N_RINGS': 40}}, 'N_RINGS 40 on the 64-beam'),
    ({'RING_PATTERN': {'PLATFORM': '32'}}, 'must be 40 or 64'),
    ({'MAX_SWEEPS': 2}, 'one stored scan'),
    ({'KEEP_FRAMES': None}, 'KEEP_FRAMES'),
])
def test_platform_64_refuses_a_wrong_platform_ring_count_or_use(over, msg, tmp_path, monkeypatch):
    env = _root(tmp_path, monkeypatch)
    cfg, dc = _cfg(env, **over)
    with pytest.raises(AssertionError, match=msg):
        _dataset(cfg, dc)


def test_absent_platform_is_the_40beam_key(tmp_path, monkeypatch):
    env = _root(tmp_path, monkeypatch)
    cfg, dc = _cfg(env)
    dc.RING_PATTERN.pop('PLATFORM')
    with pytest.raises(AssertionError, match='40-beam platform only'):
        _dataset(cfg, dc)                                                 # LIDAR_CONFIG 64 without PLATFORM '64'


def test_evaluation_mode_ignores_the_key(tmp_path, monkeypatch):
    env = _root(tmp_path, monkeypatch)
    cfg, dc = _cfg(env)
    ev = _dataset(cfg, dc, training=False)
    assert ev.ring_pattern_cfg is None and [Path(i['lidar_path']).stem for i in ev.infos] == [STEM64]


# ---------------------------------------------------------------- the target's field of view (TARGET_FOV_DEG, RING_FOV_CUT)
from pcdet.datasets.lyft import lyft_rings as lr  # noqa: E402
from pcdet.datasets.pandaset.pandaset_rings import EL as PANDAR64_EL, kept_channels  # noqa: E402

FOV = [-30.67, 10.67]


def test_fov_limited_lattice_keeps_exactly_the_rings_in_fov_over_all_phases():
    """On Pandar64's elevation table (Lyft-64 spans the same -25 .. +15 deg): with TARGET_FOV_DEG the kept rings over 400
    phases are exactly rings_in_fov (the 14.7 deg ring alone is dropped), as PandaSet's kept_channels; without it the
    top ring is kept at some phase."""
    rows, ring = wall_scan(PANDAR64_EL, step=2.0)
    xyz = rows[:, :3].astype(np.float64)
    seen_fov, seen_all = set(), set()
    for pv in np.linspace(0.0, 1.0, 400, endpoint=False):
        _, kr = lr.ring_pattern_mask(xyz, ring, PANDAR64_EL, 1.33, 0.332, pv, 0.5, FOV)
        seen_fov |= set(kr.tolist())
        assert set(kr.tolist()) == set(kept_channels(1.33, pv, FOV, PANDAR64_EL).tolist())   # PandaSet's rule, the same
        _, ka = lr.ring_pattern_mask(xyz, ring, PANDAR64_EL, 1.33, 0.332, pv, 0.5)
        seen_all |= set(ka.tolist())
    assert seen_fov == set(RP.rings_in_fov(PANDAR64_EL, FOV, 1.33).tolist()) == set(range(1, 64))
    assert 0 in seen_all


def test_fov_absent_leaves_the_mask_unchanged():
    rows, ring = wall_scan(PANDAR64_EL, step=2.0)
    xyz = rows[:, :3].astype(np.float64)
    for pv, ph in ((0.1, 0.2), (0.7, 0.9)):
        a = lr.ring_pattern_mask(xyz, ring, PANDAR64_EL, 1.33, 0.332, pv, ph)
        b = lr.ring_pattern_mask(xyz, ring, PANDAR64_EL, 1.33, 0.332, pv, ph, None)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    wide = lr.ring_pattern_mask(xyz, ring, PANDAR64_EL, 1.33, 0.332, 0.3, 0.4, [-90.0, 90.0])
    assert np.array_equal(wide[0], lr.ring_pattern_mask(xyz, ring, PANDAR64_EL, 1.33, 0.332, 0.3, 0.4)[0])


def _root_tall(tmp_path, monkeypatch):
    """_root with a 64-beam scan from +15 deg down (0.62 deg apart): its top six rings lie above HDL-32E's +10.67 + 0.665."""
    rows64, _, fr = moving64_tall()
    _, _, entry = tool_entry(tmp_path, monkeypatch, rows64, fr)
    ver = tmp_path / 'trainval'
    ver.mkdir()
    (ver / 'lidar').symlink_to(tmp_path / 'lidar')
    info = {'lidar_path': 'lidar/%s.bin' % STEM64, 'token': 'tok', 'sweeps': [], 'ref_from_car': np.eye(4),
            'gt_boxes': np.array([[20.0, 0.0, 0.0, 4.0, 2.0, 1.6, 0.3]], np.float32), 'gt_names': np.array(['car'])}
    for split in ('train', 'val'):
        pickle.dump([info], open(ver / ('lyft_infos_%s.pkl' % split), 'wb'))
    cache = tmp_path / 'rings64.pkl'
    pickle.dump({'meta': {'platform': '64'}, 'frames': {STEM64: entry}}, open(cache, 'wb'))
    lst = tmp_path / 'kept64.txt'
    lst.write_text(STEM64 + '\n')
    return dict(rows=rows64, entry=entry, cache=cache, lst=lst, infos=[info])


def moving64_tall():
    xyz, ring, fr, _ = scan(n_lasers=64, spacing=0.62, el_top=15.0, step=0.4, seed=3, junk=20,
                            offsets=np.linspace(-2.0, 2.0, 64), wiggle=(0.4, -0.3))
    rows = np.c_[xyz, np.full(len(xyz), 100.0), np.ones(len(xyz))].astype(np.float32)
    return rows, ring, fr


def test_ring_fov_cut_drops_exactly_the_rings_outside_the_fov_and_keeps_labels(tmp_path, monkeypatch):
    env = _root_tall(tmp_path, monkeypatch)
    lev = np.asarray(env['entry']['lev'])
    out = np.nonzero(lev > FOV[1] + 1.33 / 2)[0]
    assert out.tolist() == [0, 1, 2, 3, 4, 5]
    cut = EasyDict(PLATFORM='64', RING_CACHE=str(env['cache']), SHA256=RP.file_sha256(env['cache']), N_RINGS=64,
                   SPACING_DEG=1.33, TARGET_FOV_DEG=FOV)
    cfg, dc = _cfg(env, RING_PATTERN=None, RING_FOV_CUT=cut)
    ds = _dataset(cfg, dc)
    with mock.patch.object(LyftDataset, 'prepare_data', side_effect=lambda data_dict: data_dict):
        seen = ds[0]
        base = _dataset(cfg, _cfg(env, RING_PATTERN=None)[1])[0]
    keep = ~np.isin(RP.ring_ids(env['entry']['counts']), out)
    shift = np.array(dc.SHIFT_COOR, np.float32)
    np.testing.assert_array_equal(seen['points'][:, :3], env['rows'][keep, :3] + shift)
    np.testing.assert_array_equal(seen['gt_boxes'], base['gt_boxes'])


def test_ring_pattern_with_the_fov_in_the_loader(tmp_path, monkeypatch):
    env = _root_tall(tmp_path, monkeypatch)
    cfg, dc = _cfg(env, RING_PATTERN={'TARGET_FOV_DEG': FOV})
    ds = _dataset(cfg, dc)
    lev = np.asarray(env['entry']['lev'])
    with mock.patch.object(LyftDataset, 'prepare_data', side_effect=lambda data_dict: data_dict):
        for seed in range(6):
            np.random.seed(seed)
            seen = ds[0]
            np.random.seed(seed)
            keep = RP.ring_pattern_keep(STEM64, env['rows'], env['entry'], dc.RING_PATTERN)
            np.testing.assert_array_equal(seen['points'][:, :3], env['rows'][keep, :3] + np.float32(dc.SHIFT_COOR))
            kept = np.unique(RP.ring_ids(env['entry']['counts'])[keep])
            assert lev[kept].max() <= FOV[1] + 1.33 / 2


@pytest.mark.parametrize('over,msg', [
    ({'RING_FOV_CUT': EasyDict(PLATFORM='64', RING_CACHE='x', N_RINGS=64, SPACING_DEG=1.33, TARGET_FOV_DEG=FOV)},
     'RING_FOV_CUT is for a row without it'),
])
def test_both_keys_together_are_refused(over, msg, tmp_path, monkeypatch):
    env = _root(tmp_path, monkeypatch)
    cfg, dc = _cfg(env, **over)
    with pytest.raises(AssertionError, match=msg):
        _dataset(cfg, dc)


def test_ring_fov_cut_without_a_fov_is_refused(tmp_path, monkeypatch):
    env = _root(tmp_path, monkeypatch)
    cut = EasyDict(PLATFORM='64', RING_CACHE=str(env['cache']), N_RINGS=64, SPACING_DEG=1.33)
    cfg, dc = _cfg(env, RING_PATTERN=None, RING_FOV_CUT=cut)
    with pytest.raises(AssertionError, match='needs TARGET_FOV_DEG'):
        _dataset(cfg, dc)
