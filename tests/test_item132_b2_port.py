"""Item 132 B2: released DTS's W->N pieces ported to ST3D (experiments_md T05 §5 item 132 B2). CPU only.

  - TRAIN_BEAM_DOWNSAMPLE (WaymoDataset, training): every stored point labelled with its range-image row in its own lidar
    (TOP from the stored order, side lidars from elevation), one keep flag per row index per frame, as the release's
    `random_beam_downsample` with BEAM 200 (waymo_rings.side_rows / lidar_row_labels / beam_drop_keep / beam_drop_points);
  - DTS_VIEWS MODE upsample (NuScenesDataset target, training): the student view is the RBRS-up-sampled frame and the
    teacher view the original points (nuscenes_dataset.get_lidar_dts_upsample, dataset._split_for_dts).
Sentinels (bug-prevention rule 1): negative row labels and out-of-range rows raise instead of wrapping; negative class labels
and IGNORE_CLASS_LABEL pass the upsample split unchanged; identity settings (keep probability 1, up-sampling probability 0)
return the base cloud exactly.
"""
import textwrap
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

from pcdet.datasets.waymo import waymo_rings as wr


def _rot(yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    E = np.eye(4)
    E[:3, :3] = Rz @ Ry
    E[:3, 3] = [3.2, 1.0, 0.98]
    return E


def _side_lidar(n, rng, E, H=200):
    """Points of a synthetic side lidar: rows, sensor-frame rays at the row inclinations, in the vehicle frame (float32)."""
    inc_desc = ((0.5 + np.arange(H)) / H * (np.radians(30.0) - np.radians(-90.0)) + np.radians(-90.0))[::-1].copy()
    rows = rng.integers(0, H, n)
    az = rng.uniform(-np.pi, np.pi, n)
    r = rng.uniform(0.5, 20.0, n)
    i = inc_desc[rows]
    ps = np.stack([r * np.cos(i) * np.cos(az), r * np.cos(i) * np.sin(az), r * np.sin(i)], 1)
    pv = (ps @ E[:3, :3].T + E[:3, 3]).astype(np.float32)
    return pv, rows, inc_desc


def test_side_rows_recover_every_row_exactly():
    rng = np.random.default_rng(0)
    E = _rot(np.radians(90.0), np.radians(1.5))
    pv, rows, inc = _side_lidar(5000, rng, E)
    got, resid = wr.side_rows(pv, E, inc)
    assert np.array_equal(got, rows)
    assert np.degrees(resid.max()) < 1e-3
    assert wr.side_rows(np.zeros((0, 3), np.float32), E, inc)[0].shape == (0,)
    with pytest.raises(AssertionError):
        wr.side_rows(pv, E, inc[::-1])                      # an ascending table is a wrong table, not a flipped answer


def _calibs(rng):
    side = {}
    pts, rows = [], []
    for k in range(1, 5):
        E = _rot(np.radians(90.0 * k), np.radians(0.5 * k))
        pv, r, inc = _side_lidar(300, rng, E)
        side[k] = {'inc_desc': inc, 'extrinsic': E}
        pts.append(pv)
        rows.append(r)
    return side, pts, rows


def test_lidar_row_labels_label_each_block_with_its_own_rows(monkeypatch):
    rng = np.random.default_rng(1)
    side, side_pts, side_rows = _calibs(rng)
    n_top = 400
    top_rows = rng.integers(0, 64, n_top)
    monkeypatch.setattr(wr, 'top_beam_ids', lambda xyz, e, inc: (top_rows[:len(xyz)], None, None, None, {'rows': 64}))
    top = rng.normal(size=(n_top, 3)).astype(np.float32)
    xyz = np.concatenate([top] + side_pts)
    raw = np.concatenate([xyz, np.zeros((len(xyz), 2), np.float32), -np.ones((len(xyz), 1), np.float32)], 1)
    counts = [n_top] + [len(p) for p in side_pts]
    label, diag = wr.lidar_row_labels(raw, counts, {'extrinsic': None, 'inclinations': None}, side, return_diag=True)
    assert np.array_equal(label, np.concatenate([top_rows] + side_rows))
    assert max(diag['side_max_resid_deg']) < 1e-3 and diag['top'] == {'rows': 64}
    with pytest.raises(AssertionError):
        wr.lidar_row_labels(raw, counts[:-1] + [counts[-1] - 1], {}, side)     # counts that miss a point
    with pytest.raises(AssertionError):
        wr.lidar_row_labels(raw[:n_top], [n_top], {}, side)                    # not five blocks
    empty = np.zeros((0, 6), np.float32)
    assert wr.lidar_row_labels(empty, [0] * 5, {}, side).shape == (0,)


class _FixedRng:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def random(self, n):
        assert n == len(self.values)
        return self.values


def test_one_flag_drops_top_row_i_and_side_row_i_together():
    """The release draws ONE flag per index: TOP row 3 and side row 3 share it; side rows past 63 have their own."""
    probs = np.full(200, 0.5)
    draws = np.full(200, 0.1)                      # every flag up ...
    draws[3] = 0.9                                 # ... but index 3
    draws[150] = 0.9                               # ... and index 150
    label = np.array([3, 3, 4, 150, 151, 0])       # TOP row 3, a side row 3, TOP row 4, side rows 150 / 151, TOP row 0
    keep = wr.beam_drop_keep(label, probs, _FixedRng(draws))
    assert keep.tolist() == [False, False, True, False, True, True]


def test_keep_probability_one_keeps_everything_and_zero_nothing():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 200, 1000)
    assert wr.beam_drop_keep(label, np.ones(200), rng).all()
    assert not wr.beam_drop_keep(label, np.zeros(200), rng).any()


def test_row_label_sentinels_raise_instead_of_wrapping():
    rng = np.random.default_rng(0)
    with pytest.raises(AssertionError):
        wr.beam_drop_keep(np.array([0, -1]), np.ones(200), rng)        # numpy would read flags[-1]
    with pytest.raises(AssertionError):
        wr.beam_drop_keep(np.array([0, 200]), np.ones(200), rng)
    assert wr.beam_drop_keep(np.zeros(0, np.int64), np.ones(200), rng).shape == (0,)


def _waymo_stub(tmp_path, raw, counts, cfg):
    from pcdet.datasets.waymo import waymo_dataset as wd
    ds = wd.WaymoDataset.__new__(wd.WaymoDataset)
    ds.dataset_cfg = EasyDict(cfg)
    ds.data_path = tmp_path
    (tmp_path / 'seg').mkdir(exist_ok=True)
    np.save(tmp_path / 'seg' / '0000.npy', raw)
    ds.training = True
    ds.lit_cfg = ds.ring_pattern_cfg = ds.eval_top_thin_cfg = ds.train_top_thin_cfg = None
    ds.train_beam_downsample_cfg = ds.dataset_cfg.get('TRAIN_BEAM_DOWNSAMPLE', None)
    ds._side_calib = None
    ds._top_calib = None
    info = {'point_cloud': {'lidar_sequence': 'seg', 'sample_idx': 0}, 'num_points_of_each_lidar': counts}
    return ds, info


def test_identity_keep_probability_returns_get_lidars_cloud_exactly(tmp_path, monkeypatch):
    """Rule 8 on a synthetic frame: keep probability 1 everywhere = the base reader's cloud (NLZ filter, tanh)."""
    rng = np.random.default_rng(2)
    raw = rng.normal(size=(500, 6)).astype(np.float32)
    raw[:, 5] = np.where(rng.random(500) < 0.1, 1.0, -1.0)         # 10% in a no-label zone
    counts = [200, 100, 100, 50, 50]
    monkeypatch.setattr(wr, 'lidar_row_labels', lambda raw, n, t, s: rng.integers(0, 200, len(raw)))
    ds, info = _waymo_stub(tmp_path, raw, counts, {'MAX_SWEEPS': 1, 'TRAIN_BEAM_DOWNSAMPLE': {
        'BEAM_PROB': [1.0] * 200, 'TOP_CALIB': str(tmp_path / 't.pkl'), 'SIDE_CALIB': str(tmp_path / 's.pkl')}})
    import pickle
    pickle.dump({'seg': {}}, open(tmp_path / 't.pkl', 'wb'))
    pickle.dump({'seg': {}}, open(tmp_path / 's.pkl', 'wb'))
    got = ds.get_lidar_beam_downsample(info)
    base = ds.get_lidar('seg', 0, counts)
    assert got.dtype == base.dtype and np.array_equal(got, base)


def test_waymo_reader_routes_the_drop_in_training_only(tmp_path, monkeypatch):
    raw = np.zeros((5, 6), np.float32)
    raw[:, 5] = -1
    ds, info = _waymo_stub(tmp_path, raw, [5, 0, 0, 0, 0], {'MAX_SWEEPS': 1, 'TRAIN_BEAM_DOWNSAMPLE': {
        'BEAM_PROB': [0.5] * 200, 'TOP_CALIB': 'x', 'SIDE_CALIB': 'y'}})
    monkeypatch.setattr(ds, 'get_lidar_beam_downsample', lambda info: 'DROPPED')
    assert ds.get_lidar_with_sweeps(info) == 'DROPPED'
    ds.training = False
    assert not isinstance(ds.get_lidar_with_sweeps(info), str)


def _init_block(ds):
    """The TRAIN_BEAM_DOWNSAMPLE block of WaymoDataset.__init__, run on its own (the full __init__ reads the dataset)."""
    from pcdet.datasets.waymo import waymo_dataset as wd
    src = Path(wd.__file__).read_text()
    start = src.index("        self.train_beam_downsample_cfg = self.dataset_cfg.get('TRAIN_BEAM_DOWNSAMPLE', None)\n")
    end = src.index("        self._side_calib = None\n")
    exec(compile(textwrap.dedent(src[start:end]), wd.__file__, 'exec'), {'np': np}, {'self': ds})


@pytest.mark.parametrize('extra, ok', [
    ({}, True),
    ({'TRAIN_TOP_THIN': {'MODE': 'rows'}}, False),
    ({'LIDAR_INDICES': [0]}, False),
    ({'MAX_SWEEPS': 5}, False),
    ({'DTS_VIEWS': {'NUM_BEAMS': 64}}, False),
])
def test_init_refuses_a_second_reader_of_the_stored_cloud(extra, ok):
    from pcdet.datasets.waymo import waymo_dataset as wd
    cfg = {'MAX_SWEEPS': 1, 'TRAIN_BEAM_DOWNSAMPLE': {'BEAM_PROB': [0.5] * 200, 'TOP_CALIB': 'x', 'SIDE_CALIB': 'y'}}
    cfg.update(extra)
    ds = wd.WaymoDataset.__new__(wd.WaymoDataset)
    ds.dataset_cfg = EasyDict(cfg)
    ds.ring_pattern_cfg = None
    ds.train_top_thin_cfg = ds.dataset_cfg.get('TRAIN_TOP_THIN', None)
    if ok:
        _init_block(ds)
        assert ds.train_beam_downsample_cfg is ds.dataset_cfg.TRAIN_BEAM_DOWNSAMPLE
    else:
        with pytest.raises(AssertionError):
            _init_block(ds)


@pytest.mark.parametrize('bd', [
    {'BEAM_PROB': [0.5] * 64, 'TOP_CALIB': 'x', 'SIDE_CALIB': 'y'},       # side lidars have 200 rows
    {'BEAM_PROB': [0.5] * 200, 'TOP_CALIB': 'x'},                         # no side calibration
    {'BEAM_PROB': [1.5] + [0.5] * 199, 'TOP_CALIB': 'x', 'SIDE_CALIB': 'y'},
])
def test_init_refuses_an_incomplete_drop(bd):
    from pcdet.datasets.waymo import waymo_dataset as wd
    ds = wd.WaymoDataset.__new__(wd.WaymoDataset)
    ds.dataset_cfg = EasyDict({'MAX_SWEEPS': 1, 'TRAIN_BEAM_DOWNSAMPLE': bd})
    ds.ring_pattern_cfg = ds.train_top_thin_cfg = None
    with pytest.raises(AssertionError):
        _init_block(ds)


# ---- nuScenes target: DTS_VIEWS MODE upsample ----------------------------------------------------------------------
def _nus_stub(tmp_path, cfg, n=3000, seed=0):
    from pcdet.datasets.nuscenes import nuscenes_dataset as nd
    rng = np.random.default_rng(seed)
    rings = rng.integers(0, 32, n)
    el = np.radians(-30.0 + rings * (40.0 / 31))
    az = rng.uniform(-np.pi, np.pi, n)
    r = rng.uniform(1.0, 50.0, n)
    pts = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el),
                    rng.uniform(0, 255, n), rings], 1).astype(np.float32)
    pts[:20, :2] = 0.3                                     # a few ego returns
    pts.tofile(tmp_path / 'f.bin')
    ds = nd.NuScenesDataset.__new__(nd.NuScenesDataset)
    ds.dataset_cfg = EasyDict(cfg)
    ds.root_path = tmp_path
    ds.infos = [{'lidar_path': 'f.bin', 'sweeps': [], 'token': 't'}]
    ds.training = True
    ds._sweep_compensator = None
    return ds


def test_upsample_probability_zero_is_get_lidar_with_sweeps_exactly(tmp_path):
    cfg = {'MAX_SWEEPS': 1, 'DTS_VIEWS': {'MODE': 'upsample', 'BEAM_PROB': 0.0, 'PHI_THRESHOLD': 0.03}}
    ds = _nus_stub(tmp_path, cfg)
    got, flag = ds.get_lidar_dts_upsample(0, ds._dts_upsample_cfg())
    base = ds.get_lidar_with_sweeps(0, max_sweeps=1)
    assert got.dtype == base.dtype and np.array_equal(got, base) and not flag.any()


def test_upsample_flags_exactly_the_added_points_and_keeps_the_originals(tmp_path):
    cfg = {'MAX_SWEEPS': 1, 'DTS_VIEWS': {'MODE': 'upsample', 'BEAM_PROB': 1.0, 'PHI_THRESHOLD': 0.03}}
    ds = _nus_stub(tmp_path, cfg)
    np.random.seed(0)
    got, flag = ds.get_lidar_dts_upsample(0, ds._dts_upsample_cfg())
    ds.dataset_cfg.DTS_VIEWS.BEAM_PROB = 0.0
    base = ds.get_lidar_with_sweeps(0, max_sweeps=1)
    assert set(np.unique(flag).tolist()) == {0.0, 1.0}
    assert np.array_equal(got[flag == 0], base)                        # originals first, unchanged, in order
    assert flag.sum() > 100 and np.all(np.abs(got[flag == 1, 0]) + np.abs(got[flag == 1, 1]) > 0)


@pytest.mark.parametrize('cfg', [
    {'MAX_SWEEPS': 1, 'DTS_VIEWS': {'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03}},                       # no MODE
    {'MAX_SWEEPS': 10, 'DTS_VIEWS': {'MODE': 'upsample', 'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03}},
    {'MAX_SWEEPS': 1, 'TRAIN_BEAM_UPSAMPLE': {'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03},
     'DTS_VIEWS': {'MODE': 'upsample', 'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03}},
    {'MAX_SWEEPS': 1, 'TRACK_AGG': {'X': 1}, 'DTS_VIEWS': {'MODE': 'upsample', 'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03}},
])
def test_upsample_refuses_a_key_that_would_misalign_the_flag(tmp_path, cfg):
    ds = _nus_stub(tmp_path, cfg)
    with pytest.raises(AssertionError):
        ds._dts_upsample_cfg()


def test_upsample_is_training_only(tmp_path):
    ds = _nus_stub(tmp_path, {'MAX_SWEEPS': 1, 'DTS_VIEWS': {'MODE': 'upsample', 'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03}})
    ds.training = False                     # the pseudo-label pass and evaluation read the original frame
    assert ds._dts_upsample_cfg() is None


def test_attach_appends_the_flag_and_refuses_a_misaligned_one(tmp_path):
    ds = _nus_stub(tmp_path, {'MAX_SWEEPS': 1, 'DTS_VIEWS': {'MODE': 'upsample', 'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03}})
    pts = np.zeros((4, 5), np.float32)
    flag = np.array([0, 0, 1, 1], np.float32)
    out = ds._attach_ring_labels({'points': pts, 'nuscenes_dts_flag': flag}, ds.dataset_cfg.DTS_VIEWS)
    assert out['points'].shape == (4, 6) and np.array_equal(out['points'][:, -1], flag)
    assert 'nuscenes_dts_flag' not in out
    with pytest.raises(AssertionError):
        ds._attach_ring_labels({'points': pts, 'nuscenes_dts_flag': flag[:3]}, ds.dataset_cfg.DTS_VIEWS)
    with pytest.raises(AssertionError):
        ds._attach_ring_labels({'points': pts}, ds.dataset_cfg.DTS_VIEWS)


def test_the_flag_survives_world_flip_rotation_and_scaling():
    from pcdet.datasets.augmentor import augmentor_utils as au
    rng = np.random.default_rng(3)
    pts = np.concatenate([rng.normal(size=(200, 5)), (rng.random((200, 1)) < 0.3)], 1).astype(np.float32)
    boxes = np.zeros((1, 7), np.float32)
    flag = pts[:, -1].copy()
    np.random.seed(1)
    for _ in range(5):
        boxes, pts = au.random_flip_along_x(boxes, pts)[:2]
        boxes, pts = au.random_flip_along_y(boxes, pts)[:2]
        boxes, pts = au.global_rotation(boxes, pts, rot_range=[-0.3925, 0.3925])[:2]
        boxes, pts = au.global_scaling(boxes, pts, [0.95, 1.05])[:2]
    assert np.array_equal(pts[:, -1], flag)


def test_upsample_split_gives_the_teacher_the_original_points_and_both_views_the_same_labels():
    from pcdet.datasets.dataset import DatasetTemplate
    from pcdet.utils import common_utils

    class _Identity:
        def forward(self, data_dict=None, **kw):
            return data_dict if data_dict is not None else kw

    ds = DatasetTemplate.__new__(DatasetTemplate)
    ds.dts_views_cfg = EasyDict({'MODE': 'upsample', 'BEAM_PROB': 0.5, 'PHI_THRESHOLD': 0.03})
    ds.point_feature_encoder = _Identity()
    ds.data_processor = _Identity()
    rng = np.random.RandomState(0)
    flag = (rng.rand(1000) < 0.3).astype(np.float32)
    pts = np.concatenate([rng.rand(1000, 5).astype(np.float32), flag[:, None]], 1)
    labels = np.array([1, -1, common_utils.IGNORE_CLASS_LABEL], dtype=np.int32)
    boxes = np.concatenate([rng.rand(3, 7).astype(np.float32), labels.reshape(-1, 1).astype(np.float32)], 1)
    dd = {'points': pts, 'gt_boxes': boxes.copy(), 'gt_classes': labels.copy(), 'gt_scores': np.array([0.9, 0.3, 0.5]),
          'gt_names': np.array(['Car', 'Car', 'Misc'])}
    s, t = ds._split_for_dts(dd)
    assert np.array_equal(s['points'], pts[:, :5]) and np.array_equal(t['points'], pts[flag == 0, :5])
    for view in (s, t):
        assert np.array_equal(view['gt_boxes'], boxes) and np.array_equal(view['gt_classes'], labels)
    bad = dict(dd, points=np.concatenate([pts[:, :5], np.full((1000, 1), 2.0, np.float32)], 1))
    with pytest.raises(AssertionError):
        ds._split_for_dts(bad)                    # a ring column where a 0 / 1 flag belongs
