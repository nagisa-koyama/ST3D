"""REDRAW, the thinning drawn anew at every load (pcseg/factor_ops.py, pandaset_seg.py; experiments_md episodes/20261227_02 §10;
bug_prevention_checklist rules 1, 4, 8).

- REDRAW takes True only, stands beside RING pattern / DENSITY only, and is refused for an evaluation set, a rendered cloud, another
  sensor and a set with boxes. A draw number goes with it and only with it.
- Without the key, a training sample is what the loader gave before the key existed, >= 40 real frames, with and without a block.
- At the identity setting the redrawn sample equals the plain one, augmentation and voxel draw included, >= 40 real frames.
- A redrawn load is the documented rule at its draw (second implementation), labels included, IGNORE met; it changes from draw to draw and
  from epoch to epoch, in DataLoader workers too, and takes one number from numpy's global RNG, as the fixed row does.
- target_dump reads points and voxels of one draw, and keeps it.
- The row configs are the fixed rows' plus the key, and only the training split gets the block.
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

import test_pcseg_ring_ops as ro
from test_pcseg_ring_ops import cached_reader, needs_data  # noqa: F401
from pcseg import IGNORE
from pcseg import engine
from pcseg import factor_ops as fo
from pcseg import pandaset_seg as ps_mod
from pcseg.grid_sample import grid_sample
from pcseg.pandaset_seg import PandasetSeg

AUG = {'ROTATE_Z_PROB': 0.5, 'SCALE': [0.9, 1.1], 'FLIP_PROB': 0.5, 'JITTER': [0.005, 0.02]}
ROWS = {'spunet-p1-n1r-nuslat-redraw-xyz': 'spunet-p1-n1-nuslat-xyz',
        'spunet-p1-n1dr-nuslat-density-redraw-xyz': 'spunet-p1-n1d-nuslat-density-xyz'}
IDENTITY = {**ro.PATTERN, 'TARGET_FOV_DEG': [-90.0, 90.0], 'SPACING_DEG': 0.01, 'AZ_RES_DEG': None}


@pytest.fixture
def rate(tmp_path):
    p = tmp_path / 'r.json'
    json.dump({'kind': 'pcseg_density_rate', 'apply_to_device': 0, 'max_dist': 300.0, 'num_bins': 200, 'rate': [0.2] * 200}, open(p, 'w'))
    return {'RATES': str(p)}


def _set(ops=None):
    ds, idxs = ro._set(ops)
    ds.aug = AUG
    return ds, idxs


def _equal(a, b):
    return all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in ('grid_coord', 'feat', 'segment'))


@pytest.mark.parametrize('value', [False, None, 1, 'True'])
def test_the_key_takes_true_only(value):
    with pytest.raises(ValueError, match='REDRAW'):
        fo.FactorOps({'RING': dict(ro.PATTERN), 'REDRAW': value}, 0, ro.SHIFT)


def test_what_may_not_stand_beside_it(rate):
    for spec in ({}, {'RING': dict(ro.CUT)}, {'CONE': {'FOV_DEG': 60}}, {'RING': dict(ro.PATTERN), 'CONE': {'FOV_DEG': 60}},
                 {'DENSITY': rate, 'CONE': {'FOV_DEG': 60}}):
        with pytest.raises(ValueError):
            fo.FactorOps({**spec, 'REDRAW': True}, 0, ro.SHIFT)
    for spec in ({'RING': dict(ro.PATTERN)}, {'DENSITY': rate}, {'RING': dict(ro.CUT), 'DENSITY': rate}):
        ops = fo.FactorOps({**spec, 'REDRAW': True}, 0, ro.SHIFT)
        assert ops.redraw and 'REDRAW' in ops.describe()
        assert not fo.FactorOps(spec, 0, ro.SHIFT).redraw
    with pytest.raises(ValueError):
        fo.FactorOps({'INTENSITY': {'TABLE': '/nowhere'}, 'REDRAW': True}, 'nuscenes', ro.SHIFT)


def test_an_evaluation_set_a_rendered_cloud_and_boxes_are_refused(monkeypatch):
    cfg = {'ROOT': ro.ROOT, 'SEQUENCES': [], 'LIDAR_DEVICE': 0, 'SHIFT_COOR': ro.SHIFT, 'CLASS_MAP': 'pandaset_scalr17', 'GRID_SIZE': 0.05,
           'FACTOR_OPS': {'RING': dict(ro.PATTERN), 'REDRAW': True}}
    assert PandasetSeg(cfg, training=True).redraw
    with pytest.raises(ValueError, match='TRAINING'):
        PandasetSeg(cfg, training=False)
    from pcseg import render_cache
    monkeypatch.setattr(render_cache, 'RenderCache', lambda *a: object())
    r = json.load(open(ro.RATES)) if os.path.isfile(ro.RATES) else None
    if r is not None:
        with pytest.raises(ValueError, match='TRAINING'):
            PandasetSeg({**cfg, 'FACTOR_OPS': {'RENDER': {'CACHE': 'x'}, 'DENSITY': {'RATES': ro.RATES}, 'REDRAW': True}}, training=True)
    from pcseg.multitask import seg_boxes
    monkeypatch.setattr(seg_boxes._Boxes, '_take', lambda self, boxes, training: None)
    with pytest.raises(ValueError, match='boxes'):
        seg_boxes.PandasetSegBoxes(cfg, True, None)


def test_a_draw_goes_with_the_key_and_only_with_it(tmp_path):
    coord, ch = ro._cloud()
    spec = {'RING': {**ro.PATTERN, 'LABEL_CACHE': ro._label_cache(tmp_path, ch)}}
    z = np.zeros(len(coord))
    with pytest.raises(ValueError, match='draw'):
        fo.FactorOps({**spec, 'REDRAW': True}, 0, ro.SHIFT)(coord, z, '001/07')
    with pytest.raises(ValueError, match='draw'):
        fo.FactorOps(spec, 0, ro.SHIFT)(coord, z, '001/07', 3)
    a, b, c = [fo.FactorOps({**spec, 'REDRAW': True}, 0, ro.SHIFT)(coord, z, '001/07', d)[0] for d in (3, 3, 4)]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@needs_data
def test_without_the_key_samples_are_those_of_before(cached_reader, rate):  # noqa: F811
    """The loader as it stood at 0b01e49: load(), then the seed from the global RNG, the augmentation, the voxel draw."""
    for ops in (None, {'RING': dict(ro.PATTERN)}, {'RING': dict(ro.CUT), 'DENSITY': rate}):
        ds, idxs = _set(ops)
        for i in idxs:
            np.random.seed(i)
            coord, strength, segment, _ = ds.load(i)
            rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
            coord = ps_mod.augment(coord, rng, AUG)
            idx, grid, _ = grid_sample(coord, 0.05, rng)
            want = {'grid_coord': grid, 'feat': np.concatenate([coord[idx], strength[idx]], axis=1).astype(np.float32), 'segment': segment[idx]}
            after = np.random.get_state()[1].copy()
            np.random.seed(i)
            assert _equal(ds[i], want) and np.array_equal(np.random.get_state()[1], after)
        with pytest.raises(ValueError, match='draw'):
            ds.load(idxs[0], 5)


@needs_data
def test_the_identity_setting_gives_the_plain_sample(cached_reader):  # noqa: F811
    base, idxs = _set()
    ds, _ = _set({'RING': dict(IDENTITY), 'REDRAW': True})
    for i in idxs:
        np.random.seed(i)
        want = base[i]
        np.random.seed(i)
        assert _equal(ds[i], want), base.frames[i]


@needs_data
def test_a_redrawn_load_is_the_documented_rule_at_its_draw(cached_reader, rate):  # noqa: F811
    sys.path.insert(0, ro.TOOLS)
    from analysis import pcseg_arm_smoke_check as ck
    n_ign, rates = 0, json.load(open(rate['RATES']))
    for ops, r in (({'RING': dict(ro.PATTERN)}, None), ({'RING': dict(ro.CUT), 'DENSITY': rate}, rates)):
        ds, idxs = _set({**ops, 'REDRAW': True})
        for i in idxs[:12]:
            pts, raw, _ = ro._cached(*ds.frames[i])
            got = ds.load(i, 1000 + i)
            args = (pts, ds.class_map(raw), ds.shift, ops['RING'], r, got[3])
            assert not ck.check_ring(got, *args, tag='/draw%d' % (1000 + i))[0]
            n_ign += int((got[2] == IGNORE).sum())
        assert ck.check_ring(got, *args, tag='')[0] and ck.check_ring(got, *args, tag='/draw7')[0]          # another draw is flagged
    assert n_ign > 0


class _Sub(torch.utils.data.Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        return self.ds[self.idxs[k]]


@needs_data
def test_epochs_differ_in_workers_and_a_seed_repeats_them(cached_reader):  # noqa: F811
    ds, idxs = _set({'RING': dict(ro.PATTERN), 'REDRAW': True})
    ds.aug = None                                                                    # what differs is the thinning alone
    [ro._cached(*ds.frames[i]) for i in idxs[:8]]

    def epochs():
        torch.manual_seed(3)
        dl = torch.utils.data.DataLoader(_Sub(ds, idxs[:8]), batch_size=1, num_workers=2, collate_fn=lambda b: b[0])
        return [{s['frame_key']: s for s in dl} for _ in range(2)]
    a, b = epochs()
    assert len(a) == 8 and all(set(map(tuple, a[k]['grid_coord'])) != set(map(tuple, b[k]['grid_coord'])) for k in a)
    c, d = epochs()
    assert all(_equal(a[k], c[k]) and _equal(b[k], d[k]) for k in a)


def test_target_dump_reads_points_and_voxels_of_one_draw():
    class Fake:
        redraw = True

        def __len__(self):
            return 6

        def load(self, i, draw):
            return None, None, np.array([draw % 5, IGNORE]), 'f%d' % i

        def sample(self, i, draw):
            return {'segment': np.array([draw % 5])}

        def __getitem__(self, i):
            raise AssertionError('a sample of another draw')
    rows = engine.target_dump({'train': Fake()}, ['c%d' % k for k in range(5)], n_frames=6)['train']
    assert len(rows) == 6 and all(list(r['voxel_counts']) == ['c%d' % (r['draw'] % 5)] for r in rows) and len({r['draw'] for r in rows}) == 6


@pytest.mark.parametrize('name', sorted(ROWS))
def test_rows_are_the_fixed_rows_plus_the_key(monkeypatch, name):
    a, b = ro._load_cfg(name), ro._load_cfg(ROWS[name])
    import train_seg
    monkeypatch.setattr(ps_mod, 'PandasetSeg', ro._Recorder)
    sets = train_seg.build_datasets(a)
    assert sets['train'].cfg['FACTOR_OPS']['REDRAW'] is True and 'FACTOR_OPS' not in sets['val'].cfg
    assert a.DATA.FACTOR_SWAP.pop('REDRAW') is True
    for x in (a, b):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(b)


def test_a_dataset_that_borrows_getitem_needs_no_more_than_before():
    """NuScenesSeg and SemanticKittiSeg borrow PandasetSeg.__getitem__ and are no subclasses: it once read self.redraw and
    self.sample, which they do not have, and their first sample raised."""
    from pcseg.nuscenes_seg import NuScenesSeg
    from pcseg.semantickitti_seg import SemanticKittiSeg
    assert NuScenesSeg.__getitem__ is SemanticKittiSeg.__getitem__ is PandasetSeg.__getitem__

    class Borrower:
        aug, grid_size = None, 0.05
        __getitem__ = PandasetSeg.__getitem__

        def __init__(self, training):
            self.training = training

        def load(self, index):
            xyz = np.random.default_rng(index).uniform(-5, 5, (200, 3)).astype(np.float32)
            return xyz, np.zeros((200, 1), np.float32), np.zeros(200, np.int64), 'f%d' % index
    for training in (True, False):
        assert len(Borrower(training)[3]['segment']) > 0
