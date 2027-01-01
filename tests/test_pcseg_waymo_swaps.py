"""The N->W factor swaps on Waymo's TOP LiDAR (tools/cfgs/pcseg/spunet-swap-waymo-*.yaml, pcseg/factor_ops.py sensor 'waymo_top';
experiments_md episodes/20261231_05; bug_prevention_checklist rules 1, 2, 4, 5, 8).

- A row is the TOP-only oracle plus one block, detection's values in it, and only the training split gets the block.
- The pattern row's points are the points of detection's RING_PATTERN at the same phases, >= 40 real frames.
- The labels stay with their points, IGNORE and the no-label-zone points included, and numpy's global RNG is not used.
- Identity settings give the oracle's cloud on the same frames.
- The thinned clouds and the mapped intensities are those of a second implementation, with the files the rows name.
"""
import copy
import json
import os
import pickle

import numpy as np
import pytest

from test_pcseg_waymo import CLOUDS, LABELS, _Log, _dataset, _in_tools, _load, data
from pcseg import IGNORE, waymo_seg
from pcseg import factor_ops as fo
from pcseg.class_map import build_class_map
from pcseg.pandaset_seg import key_seed

CALIB = '/home/koyama/data/waymo_top_calib/top_calib.pkl'
ROWS = ('pattern', 'count', 'density', 'intensity')
DET = 'cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml'
C1 = '/home/koyama/data/item133/V/w_C1.json'
RING = {'MODE': 'pattern', 'TOP_CALIB': CALIB, 'SPACING_DEG': 1.33, 'AZ_RES_DEG': 0.332}


def _block(row):
    return json.loads(json.dumps(_load('spunet-swap-waymo-' + row).DATA.FACTOR_SWAP))


def _file(row):
    return {'count': lambda b: b['DENSITY']['RATES'], 'density': lambda b: b['DENSITY']['RATES'],
            'intensity': lambda b: b['INTENSITY']['TABLE']}[row](_block(row))


def _needs(row):
    if row != 'pattern' and not os.path.isfile(_file(row)):
        pytest.skip('%s not written yet (tools/analysis/pcseg_waymo_swap_tables.py)' % _file(row))


def _set(ops=None, split='train', **over):
    import train_seg
    d = train_seg._pair_data(_load('spunet-waymo-top').DATA)[1 if split == 'train' else 2]
    cfg = dict(d, **over)
    if ops is not None:
        cfg['FACTOR_OPS'] = ops
    return waymo_seg.WaymoSeg(cfg, False)


def _some(ds, n=42):
    return np.linspace(0, len(ds) - 1, n).round().astype(int).tolist()


def _rate_file(path, rate, max_dist=300.0, **over):
    json.dump({'kind': 'pcseg_density_rate', 'apply_to_sensor': 'waymo_top', 'max_dist': max_dist, 'num_bins': len(rate),
               'rate': list(rate), **over}, open(path, 'w'))
    return {'DENSITY': {'RATES': str(path)}}


def _table(path, sensor='waymo_top'):
    q = np.linspace(0, 1, 201)[None]
    np.savez(path, edges=np.array([0.0, 75.0]), from_q=q, to_q=q, from_step=0.0, from_sensor=sensor, to_sensor='nuscenes')
    return {'INTENSITY': {'TABLE': str(path)}}


# --- configs ------------------------------------------------------------------------------------------------------------

def test_the_reference_is_the_waymo_row_on_the_top_lidar():
    a, b = copy.deepcopy(_load('spunet-waymo-top')), copy.deepcopy(_load('spunet-waymo'))
    assert (a.DATA.pop('LIDARS'), b.DATA.pop('LIDARS')) == ('top', 'all')
    for x in (a, b):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(b)


def test_every_waymo_swap_config_is_checked_here():
    have = {f[len('spunet-swap-waymo-'):-len('.yaml')] for f in os.listdir(_in_tools(lambda: os.path.abspath('cfgs/pcseg')))
            if f.startswith('spunet-swap-waymo-')}
    assert have == set(ROWS) | {'convention'}                                     # that one: tests/test_pcseg_convention.py


@pytest.mark.parametrize('row', ROWS)
def test_a_row_is_the_reference_plus_one_block_on_the_training_split(monkeypatch, row):
    import train_seg

    class Recorder:
        def __init__(self, cfg, training, logger=None):
            self.cfg, self.sequences = cfg, range(798 if training else 202)
    monkeypatch.setattr(waymo_seg, 'WaymoSeg', Recorder)
    a, b = copy.deepcopy(_load('spunet-swap-waymo-' + row)), copy.deepcopy(_load('spunet-waymo-top'))
    ours, ref = train_seg.build_datasets(a), train_seg.build_datasets(b)
    assert ours['val'].cfg == ref['val'].cfg and 'FACTOR_OPS' not in ref['train'].cfg
    swap = ours['train'].cfg.pop('FACTOR_OPS')
    assert ours['train'].cfg == ref['train'].cfg and swap == dict(a.DATA.pop('FACTOR_SWAP')) and len(swap) == 1
    for x in (a, b):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(b)
    a.DATA.EVAL_PERTURB = swap                                                     # the reliance form: val only
    sets = train_seg.build_datasets(a)
    assert 'FACTOR_OPS' not in sets['train'].cfg and sets['val'].cfg['FACTOR_OPS'] == swap
    with pytest.raises(ValueError, match='without a factor block'):
        train_seg.build_stats_dataset(a)


def test_the_pattern_is_detections():
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    want = dict(_in_tools(lambda: cfg_from_yaml_file(DET, EasyDict())).DATA_CONFIG.RING_PATTERN)
    ring = _block('pattern')['RING']
    assert want.pop('TOP_ONLY', True) is True and want.pop('RECOUNT_GT_POINTS') is True and ring.pop('MODE') == 'pattern'
    want['TOP_CALIB'] = want['TOP_CALIB'].replace('/storage/', '/home/koyama/data/')
    assert ring == want == {k: v for k, v in RING.items() if k != 'MODE'}


def test_the_density_rates_are_those_of_detections_row():
    _needs('density')
    d, c1 = json.load(open(_file('density'))), json.load(open(C1))
    assert c1['cfg'].endswith('centerpoint-global-toponly-recount-waymo2nuscenes.yaml') and c1['lidar_indices'] == [0]
    assert np.array_equal(d['rate'], np.minimum(c1['rates']['rate'], 1.0)) and d['max_dist'] == c1['rates']['max_dist'] == 75.0


def test_the_intensity_table_maps_the_top_lidar_onto_detections_nuscenes_side():
    _needs('intensity')
    from pcdet.datasets.intensity_calibration import quantiles
    t, det = np.load(_file('intensity')), np.load('/home/koyama/data/intensity_tables/nuscenes2waymo_rings.npz')
    assert np.array_equal(t['edges'], det['edges']) and np.array_equal(t['hist_to'], det['hist_src']) and float(t['from_step']) == 0
    assert (str(t['from_sensor']), str(t['to_sensor'])) == ('waymo_top', 'nuscenes')
    for k in range(len(t['edges']) - 1):
        assert np.array_equal(t['to_q'][k], quantiles(det['hist_src'][k])) and np.array_equal(t['from_q'][k], quantiles(t['hist_from'][k]))


# --- what is refused ----------------------------------------------------------------------------------------------------

def test_what_waymo_takes(tmp_path):
    rate, table = _rate_file(tmp_path / 'r.json', [0.5]), _table(tmp_path / 't.npz')
    for spec, match in (({'CONE': {'FOV_DEG': 60}}, 'only'), ({'DETECTION': {'PITCH_DEG': 1, 'PIVOT': [0, 0, 0]}}, 'only'),
                        ({'RING': RING, **rate}, 'one operator'), ({}, 'empty block'),
                        ({'RING': dict(RING, MODE='fov_cut')}, 'MODE pattern'), ({'RING': dict(RING, TARGET_FOV_DEG=[-30, 10])}, 'keys'),
                        ({'REDRAW': True, **table}, 'REDRAW'), (_table(tmp_path / 'n.npz', 'nuscenes'), 'maps sensor'),
                        (_rate_file(tmp_path / 'p.json', [0.5], apply_to_sensor='nuscenes'), 'thins device')):
        with pytest.raises(ValueError, match=match):
            fo.FactorOps(spec, waymo_seg.SENSOR, [0, 0, 0])
    pandar = tmp_path / 'p64.json'                                                  # PandaSet's file names a device number
    json.dump({'kind': 'pcseg_density_rate', 'apply_to_device': 0, 'max_dist': 300.0, 'num_bins': 1, 'rate': [0.5]}, open(pandar, 'w'))
    for device in (waymo_seg.SENSOR, 1):
        with pytest.raises(ValueError, match='thins device 0'):
            fo.FactorOps({'DENSITY': {'RATES': str(pandar)}}, device, [0, 0, 0])
    fo.FactorOps({'DENSITY': {'RATES': str(pandar)}}, 0, [0, 0, 0])
    with pytest.raises(ValueError, match='thins device waymo_top'):
        fo.FactorOps(rate, 0, [0, 0, 0])
    for sensor in ('nuscenes', 'semantickitti'):                                   # the others keep INTENSITY alone
        with pytest.raises(ValueError, match='only'):
            fo.FactorOps(rate, sensor, [0, 0, 0])


def test_the_reader_refuses(tmp_path):
    rate = _rate_file(tmp_path / 'r.json', [0.5])
    for over in ({'LIDARS': 'all'}, {'LIDARS': 'top', 'FRONT_CONE': {'FOV_DEG': 60}}):
        with pytest.raises(ValueError, match='LIDARS top and no FRONT_CONE'):
            _dataset(tmp_path, FACTOR_OPS=rate, **over)
    with pytest.raises(ValueError, match='TRAINING set'):
        _dataset(tmp_path, LIDARS='top', FACTOR_OPS=dict(rate, REDRAW=True))
    plain, _ = _dataset(tmp_path, LIDARS='top')
    with pytest.raises(ValueError, match='a draw without'):
        plain.load(0, 3)
    ops = fo.FactorOps({'RING': RING}, waymo_seg.SENSOR, [0, 0, 0]) if os.path.isfile(CALIB) else None
    if ops is not None:
        xyz = np.ones((3, 3), np.float32)
        with pytest.raises(ValueError, match='stored block'):
            ops(xyz, xyz[:, 0], 'k')
        with pytest.raises(ValueError, match='rows for'):
            ops(xyz, xyz[:, 0], 'k', stored=(xyz, np.array([0, 1, -1]), 'x'))      # a negative row would wrap


def test_labels_stay_with_their_points_and_a_redraw_changes_the_draw(tmp_path):
    rate = _rate_file(tmp_path / 'r.json', [0.5])
    ds, truth = _dataset(tmp_path, LIDARS='top', FACTOR_OPS=rate)
    for i, k in enumerate(truth):
        sem, _, cloud = truth[k]
        rows = np.flatnonzero(cloud[:len(sem), 5] == -1)
        keep = np.random.default_rng(key_seed('waymo/1_2/%04d' % k, fo.SALTS['DENSITY'])).random(len(rows)) < 0.5
        coord, inten, label, _ = ds.load(i)
        assert 0 < keep.sum() < len(rows) and np.array_equal(label, sem[rows][keep] - 1)
        assert np.allclose(coord, cloud[rows][keep][:, :3] + [0, 0, 0.5]) and np.array_equal(inten[:, 0], np.tanh(cloud[rows][keep][:, 3]))
    drawn, _ = _dataset(tmp_path, training=True, LIDARS='top', FACTOR_OPS=dict(rate, REDRAW=True))
    a, b = drawn.load(0, 1)[0], drawn.load(0, 2)[0]
    assert np.array_equal(a, drawn.load(0, 1)[0]) and not (a.shape == b.shape and np.array_equal(a, b))
    with pytest.raises(ValueError, match='a draw per load'):
        drawn.load(0)


@data
def test_the_operators_are_handed_no_label(monkeypatch):
    """What the reader passes as `stored`: three columns of coordinates, the rows it kept, the segment."""
    ds, seen = _set({'RING': RING}), []
    real = ds.factor_ops

    class Spy:
        reads_stored = True

        def __call__(self, coord, intensity, key, draw=None, stored=None):
            seen.append(stored)
            return real(coord, intensity, key, draw, stored)
    ds.factor_ops = Spy()
    coord, _, _, _ = ds.load(0)
    (xyz, rows, segment), = seen
    assert xyz.shape[1] == 3 and segment == ds.frames[0][0] and len(coord) < len(rows) <= len(xyz)
    assert np.array_equal(xyz[rows], _set().load(0)[0])                             # shift 0: the points it kept, at their rows


# --- real data ----------------------------------------------------------------------------------------------------------

@data
def test_the_pattern_rows_points_are_detections_at_the_same_phases():
    from pcdet.datasets.waymo.waymo_rings import ring_pattern_points
    ds, calib = _set(_block('pattern')), pickle.load(open(CALIB, 'rb'))
    cfg = {'SPACING_DEG': 1.33, 'AZ_RES_DEG': 0.332, 'TOP_ONLY': True}
    names, share, ignored, checked = build_class_map('waymo_22'), [], 0, 0
    for i in _some(ds):
        seg, f = ds.frames[i]
        raw = np.load('%s/%s/%04d.npy' % (CLOUDS, seg, f))
        with np.load('%s/%s/%04d.npz' % (LABELS, seg, f)) as z:
            n_top, sem = int(z['n'][0]), z['sem'].astype(np.int64)
        coord, inten, label, key = ds.load(i)
        rng = np.random.default_rng(key_seed(key, fo.SALTS['RING']))
        want = ring_pattern_points(raw, [n_top, len(raw) - n_top], calib[seg], cfg, rng)
        assert np.array_equal(coord, want[:, :3]) and np.array_equal(inten[:, 0], want[:, 3])
        # The label of each kept point, found again through its coordinates in the stored cloud.
        first, last = {}, {}
        for j, p in enumerate(np.ascontiguousarray(raw[:n_top, :3])):
            last[p.tobytes()] = j
            first.setdefault(p.tobytes(), j)
        at = [p.tobytes() for p in np.ascontiguousarray(want[:, :3])]
        one = np.array([first[p] == last[p] for p in at])                          # points alone at their place
        rows = np.array([first[p] for p in at])[one]
        assert (raw[rows, 5] == -1).all() and np.array_equal(label[one], names(sem[rows]))
        ignored, checked = ignored + int((label[one] == IGNORE).sum()), checked + one.mean() / 42
        share.append(len(coord) / n_top)
    assert ignored > 0 and checked > 0.99 and 0.07 < np.mean(share) < 0.14, (ignored, checked, np.mean(share))


@data
@pytest.mark.parametrize('kind', ['ring', 'rate', 'table'])
def test_identity_settings_give_the_references_cloud(tmp_path, kind):
    ops = {'ring': {'RING': dict(RING, SPACING_DEG=0.005, AZ_RES_DEG=None)}, 'rate': _rate_file(tmp_path / 'r.json', [1.0] * 200),
           'table': _table(tmp_path / 't.npz')}[kind]
    a, b = _set(ops), _set()
    for i in _some(b):
        x, y = a.load(i), b.load(i)
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2]) and x[3] == y[3]
        assert np.array_equal(x[1], y[1]) if kind != 'table' else np.abs(x[1] - y[1]).max() < 1e-6


@data
@pytest.mark.parametrize('row', ROWS)
def test_a_rows_cloud_is_the_rule_of_its_file(row):
    """Against a second implementation; numpy's global RNG stays where it was."""
    _needs(row)
    a, b = _set(_block(row)), _set()
    np.random.seed(5)
    state = np.random.get_state()[1].copy()
    kept = []
    for i in _some(b):
        coord, inten, label, key = b.load(i)
        r = np.hypot(coord[:, 0], coord[:, 1])
        got = a.load(i)
        kept.append(len(got[0]) / len(coord))
        if row in ('count', 'density'):
            d = json.load(open(_file(row)))
            width = d['max_dist'] / d['num_bins']
            rate = np.array(d['rate'])[np.minimum((r / width).astype(int), d['num_bins'] - 1)]
            keep = np.random.default_rng(key_seed(key, fo.SALTS['DENSITY'])).random(len(coord)) < rate
            near = np.abs(r / width - np.round(r / width)) < 1e-4                    # float32 against float64 at a bin edge
            assert np.abs(len(got[0]) - keep.sum()) <= near.sum()
            if not near.any():
                assert np.array_equal(got[0], coord[keep]) and np.array_equal(got[2], label[keep]) and np.array_equal(got[1], inten[keep])
        elif row == 'intensity':
            assert np.array_equal(got[0], coord) and np.array_equal(got[2], label) and 0 <= got[1].min() <= got[1].max() <= 1
            t = np.load(_file(row))
            k = np.clip(np.searchsorted(t['edges'], r, side='right') - 1, 0, len(t['edges']) - 2)
            p = np.linspace(0, 1, t['from_q'].shape[1])
            for ring in np.unique(k):
                m = (k == ring) & (np.abs(r[:, None] - t['edges'][None]).min(axis=1) > 1e-3)
                want = np.interp(np.interp(inten[m, 0].astype(np.float64), np.maximum.accumulate(t['from_q'][ring]) + np.arange(len(p)) * 1e-12, p),
                                 p, t['to_q'][ring])
                assert np.abs(got[1][m, 0] - want).max(initial=0) < 1e-5
    assert np.array_equal(np.random.get_state()[1], state)
    lo, hi = {'pattern': (0.07, 0.16), 'count': (0.07, 0.16), 'density': (0.08, 0.35), 'intensity': (1, 1)}[row]
    assert lo <= np.mean(kept) <= hi, np.mean(kept)


@data
def test_the_training_script_routes_the_block(tmp_path):
    import train_seg
    c = copy.deepcopy(_load('spunet-swap-waymo-pattern'))
    index = {s: waymo_seg.load_index(c.DATA.INDEX, s) for s in ('train', 'val')}
    c.DATA.SEGMENTS = {'train': sorted(index['train'])[:2], 'val': sorted(index['val'])[:1]}
    c.DATA.EXPECT_SEQUENCES, c.DATA.FRAME_STEP = {'train': 2, 'val': 1}, {'train': 5, 'val': 10}
    sets = train_seg.build_datasets(c, _Log())
    assert sets['val'].factor_ops is None and sets['train'].factor_ops.device == 'waymo_top'
    ref = _set(split='val', SEGMENTS=c.DATA.SEGMENTS['val'], FRAME_STEP=10)
    assert all(np.array_equal(sets['val'].load(i)[0], ref.load(i)[0]) for i in range(len(ref)))
    from torch.utils.data import DataLoader                                        # the operators reach spawned workers
    from pcseg.pandaset_seg import collate
    batch = next(iter(DataLoader(sets['train'], batch_size=2, num_workers=1, collate_fn=collate, multiprocessing_context='spawn')))
    assert batch['feat'].shape[1] == 4 and len(batch['frame_key']) == 2 and set(batch['segment'].unique().tolist()) <= set(range(-1, 22))
