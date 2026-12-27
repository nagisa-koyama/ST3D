"""The RING factor operator and the rows n1 / n1d: Pandar64 thinned to nuScenes' scan pattern, and its same-density
control (pcseg/factor_ops.py; experiments_md episodes/20261227_02; bug_prevention_checklist rules 1, 2, 4, 8, 9).

- RING refuses unknown modes and keys, the other sensor, a RENDER cloud and a label file of another cloud's length.
- A point labelled -1 (no channel) is dropped in both modes, never taken as the last channel.
- The kept points are those of detection's own functions on detection's own float64 ego coordinates, >= 40 real frames.
- Identity settings give today's samples over >= 40 real frames.
- Labels follow the points by the same index, IGNORE included; draws are frame-keyed and leave numpy's global RNG alone.
- The row configs differ from the no-intensity Pandar64 row only in FACTOR_SWAP, reach the training split only, and hold the
  values of detection's config; the rate file was measured on the clouds the configs declare.
- The smoke check's second implementation agrees with the operator and flags shifted labels and a wrong phase.
"""
import functools
import json
import os
import sys

import numpy as np
import pytest
import yaml

from pcseg import IGNORE
from pcseg import factor_ops as fo
from pcseg import pandaset_seg as ps_mod
from pcseg.class_map import build_class_map
from pcseg.pandaset_seg import PandasetSeg, has_semseg, load_poses, read_frame

ROOT = '/home/koyama/data/pandaset/dataset'
CACHE = '/home/koyama/data/pandaset_rings/v1'
RATES = '/home/koyama/data/pcseg/factor_stats/n1d_density_rate_pandar64_to_nuslat.json'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
SHIFT = [0.0, 0.0, 0.30]
SEQS = ['035', '041', '052', '105', '030', '113', '002', '084', '028', '119', '044', '005', '102', '034', '077', '064']
FOV = [-30.67, 10.67]
PATTERN = {'MODE': 'pattern', 'LABEL_CACHE': CACHE, 'SPACING_DEG': 1.33, 'AZ_RES_DEG': 0.332, 'TARGET_FOV_DEG': FOV}
CUT = {'MODE': 'fov_cut', 'LABEL_CACHE': CACHE, 'SPACING_DEG': 1.33, 'TARGET_FOV_DEG': FOV}
ROWS = {'spunet-p1-n1-nuslat-xyz': ['RING'], 'spunet-p1-n1d-nuslat-density-xyz': ['DENSITY', 'RING']}
needs_data = pytest.mark.skipif(not (os.path.isdir(ROOT) and os.path.isdir(CACHE)), reason='PandaSet or labels absent')


def _cloud(n=5000, seed=0):
    """Points on Pandar64's own lines, in load()'s shifted coordinates, with their channels."""
    rng = np.random.default_rng(seed)
    r = fo.rings_module()
    ch = rng.integers(0, 64, n)
    az, rad = rng.uniform(-np.pi, np.pi, n), rng.uniform(3, 60, n)
    ego = np.stack([rad * np.cos(az), rad * np.sin(az), rad * np.tan(np.radians(r.EL[ch]))], 1) + r.ORIGIN
    coord = np.stack([ego[:, 1], -ego[:, 0], ego[:, 2]], 1) + np.asarray(SHIFT)
    return coord.astype(np.float32), ch


def _label_cache(tmp_path, labels, key='001/07'):
    seq, frame = key.split('/')
    os.makedirs(tmp_path / seq, exist_ok=True)
    np.save(tmp_path / seq / (frame + '.npy'), np.asarray(labels, dtype=np.int8))
    return str(tmp_path)


@pytest.mark.parametrize('spec', [
    {**PATTERN, 'MODE': 'rows'}, {k: v for k, v in PATTERN.items() if k != 'AZ_RES_DEG'}, {**CUT, 'AZ_RES_DEG': 0.332},
    {**PATTERN, 'STRIDE': 2}, {k: v for k, v in CUT.items() if k != 'TARGET_FOV_DEG'}])
def test_unknown_modes_and_keys_raise(spec):
    with pytest.raises(ValueError):
        fo.FactorOps({'RING': spec}, 0, SHIFT)


def test_the_other_sensor_and_a_rendered_cloud_raise():
    for device in (1, 'nuscenes'):
        with pytest.raises(ValueError):
            fo.FactorOps({'RING': dict(PATTERN)}, device, SHIFT)
    cfg = {'ROOT': ROOT, 'SEQUENCES': [], 'LIDAR_DEVICE': 0, 'SHIFT_COOR': SHIFT, 'CLASS_MAP': 'pandaset_scalr17',
           'GRID_SIZE': 0.05, 'FACTOR_OPS': {'RENDER': {'CACHE': '/nowhere'}, 'RING': dict(PATTERN)}}
    with pytest.raises(ValueError, match='RECORDED'):
        PandasetSeg(cfg, training=True)


def test_labels_of_another_cloud_raise(tmp_path):
    coord, ch = _cloud()
    cache = _label_cache(tmp_path, ch[:-1])
    for spec in (PATTERN, CUT):
        with pytest.raises(AssertionError):
            fo.FactorOps({'RING': {**spec, 'LABEL_CACHE': cache}}, 0, SHIFT)(coord, np.zeros(len(coord)), '001/07')


def test_a_point_without_a_channel_is_dropped(tmp_path):
    coord, ch = _cloud()
    ch = ch.copy()
    ch[::7] = -1
    cache = _label_cache(tmp_path, ch)
    wide = {'TARGET_FOV_DEG': [-90.0, 90.0], 'LABEL_CACHE': cache}
    for spec in ({**CUT, **wide}, {**PATTERN, **wide, 'SPACING_DEG': 0.01, 'AZ_RES_DEG': None}):
        idx, _ = fo.FactorOps({'RING': spec}, 0, SHIFT)(coord, np.zeros(len(coord)), '001/07')
        assert np.array_equal(idx, np.flatnonzero(ch >= 0))


def test_pattern_keeps_one_point_per_line_and_azimuth_bin(tmp_path):
    coord, ch = _cloud(60000)
    cache = _label_cache(tmp_path, ch)
    idx, _ = fo.FactorOps({'RING': {**PATTERN, 'LABEL_CACHE': cache}}, 0, SHIFT)(coord, np.zeros(len(coord)), '001/07')
    lines, n = np.unique(ch[idx], return_counts=True)
    assert 14 <= len(lines) <= 24 and n.max() <= 1084 and 0 not in lines      # 0 = 14.7 deg, outside nuScenes' view
    cut, _ = fo.FactorOps({'RING': {**CUT, 'LABEL_CACHE': cache}}, 0, SHIFT)(coord, np.zeros(len(coord)), '001/07')
    assert np.array_equal(cut, np.flatnonzero(ch != 0)) and set(idx) <= set(cut)


# --- the row configs ----------------------------------------------------------------------------------------------------

def _load_cfg(name):
    sys.path.insert(0, TOOLS)
    import train_seg
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name)
    finally:
        os.chdir(cwd)


class _Recorder:
    def __init__(self, cfg, training, logger=None):
        self.cfg, self.sequences = cfg, list(cfg['SEQUENCES'])[:45 if training else 15]


@pytest.mark.parametrize('name', sorted(ROWS))
def test_rows_differ_from_the_no_intensity_row_only_in_the_training_block(monkeypatch, name):
    a, b = _load_cfg(name), _load_cfg('spunet-pandaset64-xyz')
    import train_seg
    monkeypatch.setattr(ps_mod, 'PandasetSeg', _Recorder)
    sets = train_seg.build_datasets(a)
    assert sorted(sets['train'].cfg['FACTOR_OPS']) == ROWS[name] and 'FACTOR_OPS' not in sets['val'].cfg
    assert 'EVAL_PERTURB' not in a.DATA and a.MODEL.IN_CHANNELS == 3 and list(a.MODEL.FEATURE_COLUMNS) == [0, 1, 2]
    a.DATA.pop('FACTOR_SWAP')
    for x in (a, b):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(b)


@pytest.mark.parametrize('name', sorted(ROWS))
def test_smokes_equal_their_rows_but_the_smoke_overrides(name):
    a, b, plain = _load_cfg(name + '-smoke'), _load_cfg(name), _load_cfg('spunet-pandaset64-xyz-smoke')
    assert dict(a.DATA.FACTOR_SWAP) == dict(b.DATA.FACTOR_SWAP)
    a.DATA.pop('FACTOR_SWAP')
    for x in (a, plain):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(plain)


def test_values_are_those_of_detections_rows():
    d = yaml.safe_load(open(os.path.join(TOOLS, 'cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml')))
    ring = d['DATA_CONFIG']['RING_PATTERN']
    n1, n1d = _load_cfg(sorted(ROWS)[0]).DATA.FACTOR_SWAP, _load_cfg(sorted(ROWS)[1]).DATA.FACTOR_SWAP
    assert {k: v for k, v in n1.RING.items() if k != 'MODE'} == ring and n1.RING.MODE == 'pattern'
    assert {k: v for k, v in n1d.RING.items() if k != 'MODE'} == {k: v for k, v in ring.items() if k != 'AZ_RES_DEG'}
    assert n1d.RING.MODE == 'fov_cut'


@pytest.mark.skipif(not os.path.isfile(RATES), reason='the rate file is not measured yet')
def test_rate_file_was_measured_on_the_declared_clouds():
    r = json.load(open(RATES))
    n1, n1d = _load_cfg(sorted(ROWS)[0]).DATA.FACTOR_SWAP, _load_cfg(sorted(ROWS)[1]).DATA.FACTOR_SWAP
    assert n1d.DENSITY.RATES == RATES
    assert r['apply_to_cloud'] == {'RING': dict(n1d.RING)} and r['reference_cloud'] == {'RING': dict(n1.RING)}
    p = r['provenance']
    assert p['split'] == 'train' and p['frames'] == 3600 and not p['quick_check'] and p['labels_read'].startswith('none')
    assert not p['uncommitted'], p['uncommitted']


# --- real frames --------------------------------------------------------------------------------------------------------

def _frames():
    out = [(s, f) for s in SEQS if has_semseg(ROOT, s) for f in (0, 27, 52, 79)]
    assert len(out) >= 40, 'only %d labelled frames' % len(out)
    return out


@functools.lru_cache(maxsize=None)
def _cached(seq, frame):
    return read_frame(ROOT, seq, frame, 0, load_poses(ROOT, seq)[frame])


@pytest.fixture
def cached_reader(monkeypatch):
    monkeypatch.setattr(ps_mod, 'read_frame', lambda root, seq, frame, device, pose: tuple(a.copy() for a in _cached(seq, frame)))


def _set(ops=None, training=True):
    c = {'ROOT': ROOT, 'SEQUENCES': sorted({s for s, _ in _frames()}), 'LIDAR_DEVICE': 0, 'SHIFT_COOR': SHIFT,
         'CLASS_MAP': 'pandaset_scalr17', 'GRID_SIZE': 0.05}
    if ops is not None:
        c['FACTOR_OPS'] = ops
    ds = PandasetSeg(c, training=training)
    return ds, [ds.frames.index(fr) for fr in _frames()]


@needs_data
def test_kept_points_are_detections(cached_reader):
    """Against RING_PATTERN / RING_FOV_CUT as PandasetDataset applies them: detection's functions on the float64 ego
    coordinates before the axis swap. The operator sees float32 shifted coordinates, so a point on the edge of an azimuth
    bin may go to its neighbour."""
    import pandas as pd
    import pandaset as ps
    rings = fo.rings_module()
    shift = np.asarray(SHIFT, np.float32)
    pat, cut = fo.FactorOps({'RING': dict(PATTERN)}, 0, SHIFT), fo.FactorOps({'RING': dict(CUT)}, 0, SHIFT)
    n_diff = n_kept = 0
    for seq, frame in _frames():
        key = '%s/%02d' % (seq, frame)
        lidar = pd.read_pickle(os.path.join(ROOT, seq, 'lidar', '%02d.pkl.gz' % frame))
        ego = ps.geometry.lidar_points_to_ego(lidar[lidar.d == 0].to_numpy()[:, :3], load_poses(ROOT, seq)[frame])
        labels = rings.load_cached_labels(CACHE, seq, frame, len(ego))
        coord = _cached(seq, frame)[0][:, :3] + shift
        assert np.abs(fo.pandaset_ego(coord, shift) - ego).max() < 1e-4
        rng = np.random.default_rng(ps_mod.key_seed(key, 'factor_ops/ring'))
        want = np.flatnonzero(rings.ring_pattern_points(ego, labels, PATTERN, rng))
        got = pat(coord, np.zeros(len(coord)), key)[0]
        n_diff += len(np.setxor1d(want, got))
        n_kept += len(want)
        assert np.array_equal(cut(coord, np.zeros(len(coord)), key)[0],
                              np.flatnonzero(np.isin(labels, rings.channels_in_fov(FOV, 1.33))))
    assert n_kept > 40 * 10000 and n_diff <= 1e-3 * n_kept, (n_diff, n_kept)


@needs_data
def test_identity_settings_give_todays_samples(cached_reader):
    wide = [-90.0, 90.0]
    base, idxs = _set()
    base_ev, _ = _set(training=False)
    for spec in ({**CUT, 'TARGET_FOV_DEG': wide}, {**PATTERN, 'TARGET_FOV_DEG': wide, 'SPACING_DEG': 0.01, 'AZ_RES_DEG': None}):
        ds, _ = _set({'RING': spec})
        ev, _ = _set({'RING': spec}, training=False)
        for i in idxs:
            for x, y in zip(base.load(i)[:3], ds.load(i)[:3]):
                assert x.dtype == y.dtype and np.array_equal(x, y), (spec['MODE'], base.frames[i])
        for k in ('grid_coord', 'feat', 'segment', 'inverse', 'origin_segment', 'origin_coord'):
            assert np.array_equal(base_ev[idxs[0]][k], ev[idxs[0]][k])


@needs_data
def test_labels_follow_the_index_and_draws_are_frame_keyed(cached_reader, tmp_path):
    rate = tmp_path / 'r.json'
    json.dump({'kind': 'pcseg_density_rate', 'apply_to_device': 0, 'max_dist': 300.0, 'num_bins': 200,
               'rate': [0.2] * 200}, open(rate, 'w'))
    cm, shift, n_ign, lines = build_class_map('pandaset_scalr17'), np.asarray(SHIFT, np.float32), 0, set()
    for ops in ({'RING': dict(PATTERN)}, {'RING': dict(CUT), 'DENSITY': {'RATES': str(rate)}}):
        ds, idxs = _set(ops)
        np.random.seed(1)
        state = np.random.get_state()[1].copy()
        for i in idxs[:16]:
            seq, frame = ds.frames[i]
            pts, raw, _ = _cached(seq, frame)
            coord, strength, seg, key = ds.load(i)
            idx, _ = fo.FactorOps(ops, 0, SHIFT)(pts[:, :3] + shift, pts[:, 3], key)
            assert np.array_equal(coord, pts[idx, :3] + shift) and np.array_equal(seg, cm(raw)[idx])
            assert np.array_equal(strength[:, 0], pts[idx, 3]) and 0.1 < len(idx) / len(pts) < 0.3
            assert np.array_equal(ds.load(i)[0], coord)
            n_ign += int((seg == IGNORE).sum())
            if 'DENSITY' not in ops:
                lines.add(tuple(np.unique(np.load(os.path.join(CACHE, seq, '%02d.npy' % frame))[idx])))
        assert np.array_equal(np.random.get_state()[1], state)
    assert n_ign > 0 and len(lines) > 8                            # the sentinel was met; the phase changes by frame


@needs_data
def test_smoke_check_agrees_and_flags_a_wrong_phase_and_shifted_labels(cached_reader):
    sys.path.insert(0, TOOLS)
    from analysis import pcseg_arm_smoke_check as ck
    ds, idxs = _set({'RING': dict(PATTERN)})
    seq, frame = ds.frames[idxs[2]]
    pts, raw, _ = _cached(seq, frame)
    seg, got = ds.class_map(raw), ds.load(idxs[2])
    args = (pts, seg, ds.shift, PATTERN, None)
    errs, diff = ck.check_ring(got, *args, got[3])
    assert not errs and diff <= 1e-3
    assert ck.check_ring((got[0], got[1], np.roll(got[2], 1), got[3]), *args, got[3])[0]
    assert ck.check_ring(got, pts, seg, ds.shift, {**PATTERN, 'SPACING_DEG': 1.4}, None, got[3])[0]
    assert ck.check_ring((got[0][::-1], got[1][::-1], got[2][::-1], got[3]), *args, got[3])[0]
