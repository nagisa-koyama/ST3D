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
        if isinstance(v, dict):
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
