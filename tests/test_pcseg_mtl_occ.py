"""The shape-only occupancy task (experiments_md 20261211_03): the teacher, its way through the augmentation, the head
and the config. No GPU needed but for the last tests."""
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
import train_mtl  # noqa: E402
from test_pcseg_mtl_data import DATA, _cfg, _dataset, _draw  # noqa: E402
from pcseg.multitask import dataset as D, occ_shape as S  # noqa: E402
from pcseg.multitask.occ_head import OccHead, occ_loss  # noqa: E402

TEACHER = '/home/koyama/data/pcseg/occ_shape_p64/v1'
needs_data = pytest.mark.skipif(not os.path.isdir(DATA), reason='PandaSet absent')
needs_teacher = pytest.mark.skipif(not os.path.exists(TEACHER + '/manifest.json'), reason='teacher not built')
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='spconv and CenterHead need a GPU')
PANDASET = DATA + '/dataset'


# --- teacher ----------------------------------------------------------------------------------------------------------

def test_near_is_the_26_neighbourhood():
    from scipy.ndimage import binary_dilation
    occ = np.random.default_rng(0).random((20, 17, 9)) < 0.01
    occ[0, 0, 0] = occ[-1, -1, -1] = True                                           # no wrap around the borders
    assert np.array_equal(S.near(occ), binary_dilation(occ, np.ones((3, 3, 3))))


def test_grid_is_the_networks_volume():
    r = _cfg('det-xyz').DATA_CONFIG
    lo = S.GRID.lo + np.array(r.SHIFT_COOR)
    assert np.allclose(lo, r.POINT_CLOUD_RANGE[:3]) and np.allclose(S.GRID.hi + r.SHIFT_COOR, r.POINT_CLOUD_RANGE[3:])


def _toy(points, dims=(4.0, 2.0, 1.5)):
    """One mover whose box is centred on the origin at height dims[2] / 2, over the given points."""
    n = len(points)
    cub = SimpleNamespace(stationary=np.array([False]), uid=np.array([0]), uuid_names=['a'], sensor=np.array([0]),
                          frame=np.array([0]), centre=np.array([[0, 0, dims[2] / 2]]), yaw=np.zeros(1),
                          dims=np.array([dims]), time=np.zeros(1), in_track=np.ones(1, dtype=bool),
                          row_at={(0, 0): 0}, devices=lambda r: (0,))
    raw = np.full(n, 13)

    class Scans(SimpleNamespace):
        def __len__(self):
            return n
    return cub, Scans(xyz=np.asarray(points, float), t=np.zeros(n), dev=np.zeros(n, int), frame=np.zeros(n, int), raw=raw)


def test_shell_takes_the_side_and_leaves_the_road():
    pts = [[0, 0, 0.75],          # inside
           [0, 0, 0.05],          # inside the annotated box, low: the box decides
           [2.1, 0, 0.9],         # 0.1 m before the front, high: the mover's
           [2.1, 0, 0.1],         # the same place on the road
           [0, 1.1, 0.29], [0, 1.1, 0.31],
           [0, 0, -0.1],          # under the box
           [0, 0, 1.6],           # above the roof
           [2.3, 0, 0.9]]         # outside the shell
    cub, sc = _toy(pts)
    m, box, st = S.movers_of(cub, sc, np.ones(len(pts), bool))
    assert (m >= 0).tolist() == [True, True, True, False, False, True, False, True, False]
    assert np.isnan(box[m < 0]).all() and np.isfinite(box[m >= 0]).all()
    assert st['shell_points'] == 3 and st['shell_points_left_to_the_ground'] == 3 and st['mover_points'] == 5


@needs_data
def test_teacher_reads_no_point_label_and_nothing_of_the_other_sensor(monkeypatch):
    """Frames 30-33 of a train sequence. The label files may not be opened; scrambling PandarGT's points and its own
    cuboids leaves the teacher bit for bit; every in-range point of the current scan lies in an occupied voxel unless
    it left its voxel with its mover."""
    import pandas as pd
    from pcocc.scans import sensor_origins, stale_frames
    read = pd.read_pickle

    def guard(path, *a, **k):
        assert 'semseg' not in str(path), path
        return read(path, *a, **k)

    def scrambled(path, *a, **k):
        d = guard(path, *a, **k).copy()
        if '/lidar/' in str(path):
            m = d['d'].to_numpy() == 1
            d.loc[m, ['x', 'y', 'z']] = 0.0
        elif '/cuboids/' in str(path):
            m = d['cuboids.sensor_id'].to_numpy() == 1
            assert m.any()
            d.loc[m, ['position.x', 'position.y', 'yaw']] += 5.0
        return d
    frames, out = range(30, 34), []
    seq = '015'
    for f in (guard, scrambled):
        monkeypatch.setattr(pd, 'read_pickle', f)
        sh = S.SequenceShape(PANDASET, seq, 0, sensor_origins()[0], stale_frames(), frames=frames)
        out.append(sh.frame(31))
    assert np.array_equal(*out)
    state = out[0]
    assert set(np.unique(state)) == {0, 1, 2, 3}
    assert not (S.near(state == S.OCCUPIED) & (state == S.FREE)).any()
    s, g = sh.scans, sh.grid
    m = sh.base & (s.frame == 31) & (sh.mover < 0)
    ijk, ins = g.index(sh.poses.ego_from_world_static(s.xyz[m], 31))
    assert ins.mean() > 0.9 and (state[tuple(ijk[ins].T)] == S.OCCUPIED).all()


# --- the way through the augmentation -------------------------------------------------------------------------------

def _manifest(**k):
    import pcseg_occ_shape_build as B
    return json.loads(json.dumps(dict(B.manifest(), **k)))


def _fake_teacher(tmp_path, monkeypatch, cfg, draw=None, **man):
    """A teacher directory holding a manifest only; `draw` replaces the reading of the voxels."""
    sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
    (tmp_path / 'manifest.json').write_text(json.dumps(_manifest(**man)))
    for s in os.listdir(PANDASET):
        (tmp_path / s).mkdir(exist_ok=True)
        (tmp_path / s / 'stats.json').write_text('{}')
    cfg.DATA_CONFIG.OCC = dict(cfg.DATA_CONFIG.OCC, ROOT=str(tmp_path))
    if draw is not None:
        monkeypatch.setattr(D.ShapeTeacher, 'draw', draw)


@needs_data
def test_detection_side_is_bit_for_bit_and_the_random_state_too(tmp_path, monkeypatch):
    """bug_prevention_checklist rule 8: 42 augmented frames with and without the teacher."""
    rnd = lambda self, seq, frame, rng: np.concatenate(  # noqa: E731
        [rng.uniform([-75, -75, -2], [75, 75, 4], (5000, 3)), rng.integers(1, 4, (5000, 1))], 1).astype(np.float32)
    cfg = _cfg('occ-xyz')
    _fake_teacher(tmp_path, monkeypatch, cfg, rnd)
    ours, ref = _dataset(cfg), _dataset(_cfg('det-xyz'))
    n = 0
    for i in np.linspace(0, len(ref) - 1, num=42).round().astype(int).tolist():
        a = _draw(ours, i)
        sa = np.random.get_state()
        b = _draw(ref, i)
        sb = np.random.get_state()
        assert np.array_equal(sa[1], sb[1]) and sa[2] == sb[2]
        for k in ('points', 'voxels', 'voxel_coords', 'voxel_num_points', 'gt_boxes'):
            assert np.array_equal(a[k], b[k]), '%s frame %d' % (k, i)
        assert set(a) - set(b) == {'occ_queries'}
        taught = ours.pandaset_infos[i]['sequence'] in ours.teacher.sequences
        assert (len(a['occ_queries']) > 0) == taught
        n += taught
    assert 20 < n < 42 and len(ours.teacher.sequences) == 45


@needs_data
def test_a_query_moves_as_the_lidar_point_at_its_place(tmp_path, monkeypatch):
    """Queries placed ON LiDAR points, boxes' points among them, end on those points after resizing, flip, turn and
    scale. Float32 on both sides, so to 0.1 mm."""
    from scipy.spatial import cKDTree
    cfg = _cfg('occ-xyz')
    cfg.DATA_CONFIG.OCC.ONLY_LABELLED = False
    here = {}
    _fake_teacher(tmp_path, monkeypatch, cfg, lambda self, seq, frame, rng: here['q'])
    ds = _dataset(cfg)
    moved = 0
    for i in np.linspace(0, len(ds) - 1, num=10).round().astype(int).tolist():
        info = ds.pandaset_infos[i]
        p = ds._get_lidar_points(info, ds._get_pose(info))[:, :3] + ds.shift
        here['q'] = np.concatenate([p, np.full((len(p), 1), 3)], 1).astype(np.float32)
        s = _draw(ds, i)
        q = s['occ_queries'][:, :3]
        assert len(q) > 0.8 * len(p)
        d, _ = cKDTree(s['points'][:, :3]).query(q)
        assert d.max() < 1e-4
        moved += np.abs(q[:100] - p[:100]).max() > 0.1
        assert ((q >= ds.point_cloud_range[:3]) & (q < ds.point_cloud_range[3:])).all()
    assert moved >= 9


@needs_data
def test_refuses_another_sensors_teacher_and_another_grid(tmp_path, monkeypatch):
    for man, msg in (({'device': 1}, 'device'), ({'grid': dict(S.GRID.to_dict(), lo=[0, 0, 0])}, 'starts at'),
                     ({'codes': {'occupied': 1}}, 'codes')):
        cfg = _cfg('occ-xyz')
        _fake_teacher(tmp_path, monkeypatch, cfg, **man)
        with pytest.raises(ValueError, match=msg):
            _dataset(cfg)


@needs_data
def test_evaluation_reads_no_teacher():
    cfg = _cfg('occ-xyz')                                                        # its ROOT need not exist here
    for key in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        ds = _dataset(cfg, key=key, training=False)
        assert ds.teacher is None and 'occ_queries' not in ds[0]


@needs_data
def test_collate_numbers_the_frames(tmp_path, monkeypatch):
    n = {}
    _fake = lambda self, seq, frame, rng: np.tile(np.float32([[1, 2, 0, 3]]), (n.setdefault(seq, 5 + len(n)), 1))  # noqa: E731
    cfg = _cfg('occ-xyz')
    _fake_teacher(tmp_path, monkeypatch, cfg, _fake)
    ds = _dataset(cfg)
    taught = [k for k, i in enumerate(ds.pandaset_infos) if i['sequence'] in ds.teacher.sequences]
    bare = next(k for k, i in enumerate(ds.pandaset_infos) if i['sequence'] not in ds.teacher.sequences)
    out = ds.collate_batch([ds[taught[0]], ds[bare], ds[taught[-1]]])
    q = out['occ_queries']
    assert q.shape == (11, 5) and q.dtype == torch.float32 and q[:, 0].tolist() == [0] * 5 + [2] * 6
    assert len(ds.collate_batch([ds[bare], ds[bare]])['occ_queries']) == 0


@needs_data
@needs_teacher
def test_the_built_teacher_agrees_with_its_augmented_cloud():
    """The target dump on real teacher frames: no free centre on a LiDAR point, occupied ones inside the boxes."""
    from pcseg.multitask.engine import target_dump
    cfg = _cfg('occ-xyz')
    cfg.DATA_CONFIG.OCC.ROOT = TEACHER
    rows = [r for r in target_dump(_dataset(cfg), n_frames=12) if r['occ']['occupied']]
    assert len(rows) >= 6
    for r in rows:
        o = r['occ']
        assert o['free'] + o['free_near'] > 12000 and o['occupied'] > 12000, r
        assert o['free_near_touching_a_point'] < 0.01 and o['occupied_seen_by_this_scan'] > 0.05, r
    assert sum(r['occ']['occupied_inside_boxes'].get('Car', 0) for r in rows) > 500


# --- head and loss --------------------------------------------------------------------------------------------------

def _head():
    r = np.array([-75.2, -75.2, -2, 75.2, 75.2, 4], dtype=np.float32)
    return OccHead(128 * 5, 8, r, [0.1, 0.1, 0.15], channels=(8, 8, 8), blocks=1)


def test_volume_is_read_in_the_teachers_order():
    """A volume holding each cell's own x (then y, z) centre returns the query's coordinate: axes, origin, cell size."""
    h = _head()
    ax = [torch.arange(n) * 0.2 + 0.1 + float(lo) for n, lo in zip((752, 752, 30), h.lo)]
    q = torch.rand(400, 3) * (h.hi - h.lo - 0.4) + h.lo + 0.2
    q = torch.cat([torch.randint(0, 2, (400, 1)).float(), q, torch.full((400, 1), 3.0)], 1)
    vol = torch.stack(torch.meshgrid(ax[2], ax[1], ax[0], indexing='ij'))                   # (z, y, x) values
    for k, dim in ((1, 2), (2, 1), (3, 0)):
        v = torch.stack([vol[dim], vol[dim] + 1000])
        assert torch.allclose(h.read(v, q), q[:, k] + 1000 * q[:, 0], atol=2e-2)
    ijk = torch.randint(0, 30, (50, 3))                                                     # a centre reads its own cell
    c = torch.cat([torch.zeros(50, 1), h.lo + (ijk + 0.5) * 0.2, torch.zeros(50, 1)], 1)
    v = torch.rand(1, 30, 752, 752)
    assert torch.allclose(h.read(v, c), v[0, ijk[:, 2], ijk[:, 1], ijk[:, 0]], atol=2e-3)


def test_head_shapes_and_gradient_reach_conv4():
    h = _head()
    feat = torch.randn(2, 128, 5, 188, 188, requires_grad=True)
    x = SimpleNamespace(dense=lambda: feat)
    q = torch.tensor([[0, 0.1, 0.1, 0.1, 3], [1, 20, -30, 1, 1.0]])
    bd = {'multi_scale_3d_features': {'x_conv4': x}, 'occ_queries': q}
    assert h.volume(x).shape == (2, 30, 752, 752)
    occ_loss(h(bd), q[:, 4]).backward()
    assert feat.grad[0].abs().sum() > 0 and feat.grad[1].abs().sum() > 0
    assert all(p.grad is not None for p in h.parameters())


def test_a_batch_without_queries_gives_zero_with_a_graph():
    h = _head()
    feat = torch.randn(1, 128, 5, 188, 188, requires_grad=True)
    bd = {'multi_scale_3d_features': {'x_conv4': SimpleNamespace(dense=lambda: feat)}, 'occ_queries': torch.zeros(0, 5)}
    loss = occ_loss(h(bd), torch.zeros(0))
    loss.backward()
    assert float(loss) == 0 and all(p.grad is not None and float(p.grad.abs().sum()) == 0 for p in h.parameters())


def test_loss_counts_both_free_states_as_free():
    z = torch.tensor([-9.0, -9.0, 9.0])
    assert float(occ_loss(z, torch.tensor([1.0, 2.0, 3.0]))) < 1e-3
    assert float(occ_loss(-z, torch.tensor([1.0, 2.0, 3.0]))) > 8
    a = torch.randn(7)
    t = torch.tensor([1., 2, 3, 3, 1, 3, 2])
    want = torch.nn.functional.binary_cross_entropy_with_logits(a, (t == 3).float())
    assert torch.allclose(occ_loss(a, t), want)


# --- config ---------------------------------------------------------------------------------------------------------

def test_config_differs_from_detection_only_by_the_task():
    a, b = _cfg('occ-xyz'), _cfg('det-xyz')
    assert a.DATA_CONFIG.pop('OCC').ONLY_LABELLED is True and a.MODEL.pop('OCC_HEAD') and a.MTL.pop('OCC_WEIGHT') == 1.0
    for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR', 'MODEL', 'OPTIMIZATION', 'MTL', 'CLASS_NAMES'):
        assert a[k] == b[k], k


@pytest.mark.parametrize('edit, msg', [
    (lambda c: c.DATA_CONFIG.pop('OCC'), 'go together'), (lambda c: c.MODEL.pop('OCC_HEAD'), 'go together'),
    (lambda c: c.DATA_CONFIG_TAR.update(OCC={'ROOT': 'x'}), 'belongs to the source'),
    (lambda c: [c.MODEL.update(SEG_HEAD={}), c.DATA_CONFIG.update(SEG={}), c.DATA_CONFIG_TAR.update(SEG={})],
     'one auxiliary')])
def test_check_cfg_refuses(edit, msg):
    c = copy.deepcopy(_cfg('occ-xyz'))
    edit(c)
    with pytest.raises(ValueError, match=msg):
        train_mtl.check_cfg(c, 'x')


# --- on a GPU (the smoke job runs these) ----------------------------------------------------------------------------

def _gpu_batch(m, cfg, taught=True):
    from test_pcseg_mtl_model import _batch
    b = _batch(m, cfg)
    b.pop('seg_voxel_label')
    rng = np.random.default_rng(1)
    n = 3000 if taught else 0
    b['occ_queries'] = torch.from_numpy(np.concatenate([
        rng.integers(0, 2, (n, 1)), rng.uniform([-20, -20, -2], [20, 20, 4], (n, 3)), rng.integers(1, 4, (n, 1))],
        1).astype(np.float32))
    return b


@gpu
def test_gpu_same_detector_split_and_gradients():
    from test_pcseg_mtl_model import _build
    cfg, m = _build('occ-xyz')
    state = torch.get_rng_state()
    _, d = _build('det-xyz')
    assert torch.equal(torch.get_rng_state(), state)
    a, b = m.state_dict(), d.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in b) and all(k.startswith('occ_head.') for k in set(a) - set(b))
    shared, det, occ = m.parameter_split()
    ids = [id(p) for p in shared + det + occ]
    assert len(ids) == len(set(ids)) == len(list(m.parameters())) and m.aux_task == 'occ' and d.aux_task is None
    print('parameters: trunk %d, detection %d, occupancy %d' % tuple(sum(p.numel() for p in g) for g in (shared, det, occ)))
    m.cuda().train()
    for task, own, other in (('det', det, occ), ('occ', occ, det)):
        losses, _, _ = m(_gpu_batch(m, cfg))
        assert all(x is not None for x in torch.autograd.grad(losses[task], shared + own, allow_unused=True)), task
        losses, _, _ = m(_gpu_batch(m, cfg))
        assert all(x is None for x in torch.autograd.grad(losses[task], other, allow_unused=True)), task
    assert m.occ_counts[:, 1].sum() == 3000


@gpu
def test_gpu_untaught_batch_and_evaluation():
    from test_pcseg_mtl_model import _build
    cfg, m = _build('occ-xyz')
    m.cuda().train()
    losses, _, _ = m(_gpu_batch(m, cfg, taught=False))
    assert float(losses['occ']) == 0
    (losses['det'].mean() + losses['occ']).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    m.occ_head.forward = None                                                    # evaluation must not run the head
    with torch.no_grad():
        m(_gpu_batch(m, cfg, taught=False))
