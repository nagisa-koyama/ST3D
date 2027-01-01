"""pcseg/gblobs.py (experiments_md episodes/20270101_09 §5)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pcseg.gblobs import WIDTH, blobs  # noqa: E402
from pcseg.grid_sample import grid_sample  # noqa: E402

GRID = 0.05


def cloud(n=4000, seed=0):
    return (np.random.default_rng(seed).random((n, 3)) * [1.5, 1.5, 0.4] + [20, -7, -2]).astype(np.float32)


def test_by_hand():
    c = np.array([[0.01, 0.02, 0.03], [0.03, 0.02, 0.01], [0.07, 0.01, 0.01]])
    b = blobs(c, np.array([0, 0, 1]), 2, GRID)
    assert b.shape == (2, WIDTH) and b.dtype == np.float32
    assert b[0, :3] == pytest.approx([-0.005, -0.005, -0.005]) and b[1, :3] == pytest.approx([-0.005, -0.015, -0.015])
    assert b[0, 3:].reshape(3, 3) == pytest.approx(np.cov(c[:2].T), abs=1e-9) and not b[1, 3:].any()


def test_the_values_are_those_of_detections_port():
    from easydict import EasyDict
    try:
        from pcdet.models.backbones_3d.vfe.gblobs_vfe import GBlobsVFE
    except ImportError as e:
        pytest.skip('pcdet: %s' % e)
    c = cloud()
    idx, grid, inv = grid_sample(c, GRID, np.random.default_rng(0))
    low = np.floor(c / GRID).min(0) * GRID
    order, count = np.argsort(inv, kind='stable'), np.bincount(inv)
    padded = np.zeros((len(idx), count.max(), 3), np.float64)
    at = np.cumsum(np.concatenate([[0], count[:-1]]))
    for v in range(len(idx)):
        padded[v, :count[v]] = c[order[at[v]:at[v] + count[v]]].astype(np.float64) - low
    vfe = GBlobsVFE(EasyDict(RELATIVE_DISTANCE=True), 3, [GRID] * 3, np.zeros(6))
    zyx = torch.as_tensor(np.concatenate([np.zeros((len(grid), 1)), grid[:, ::-1]], 1).copy())
    want = vfe({'voxels': torch.as_tensor(padded), 'voxel_num_points': torch.as_tensor(count), 'voxel_coords': zyx})['voxel_features'].numpy()
    got = blobs(c, inv, len(idx), GRID)
    assert count.max() > 3 and np.abs(got[:, :3] - want[:, :3]).max() < 2e-6 and np.abs(got[:, 3:] - want[:, 3:]).max() < 1e-7


def test_nothing_absolute_is_left():
    """The same cloud a whole number of voxels away gives the same numbers, and every number is small."""
    c = cloud().astype(np.float64)
    far = c + np.array([400, -200, 40]) * GRID
    a = blobs(c, grid_sample(c, GRID, np.random.default_rng(0))[2], len(grid_sample(c, GRID, np.random.default_rng(0))[0]), GRID)
    _, _, inv = grid_sample(far, GRID, np.random.default_rng(0))
    b = blobs(far, inv, inv.max() + 1, GRID)
    key = lambda x: x[np.lexsort(np.round(x[:, :3], 5).T)]                                   # noqa: E731  (the voxels' order may differ)
    assert a.shape == b.shape and np.abs(key(a) - key(b)).max() < 1e-5
    assert np.abs(a[:, :3]).max() <= GRID / 2 + 1e-6 and a[:, 3:].max() < GRID ** 2


def test_a_wrong_voxel_number_is_refused():
    with pytest.raises(ValueError):
        blobs(np.zeros((3, 3)), np.array([0, 2, 2]), 3, GRID)      # voxel 1 has no point
    with pytest.raises(ValueError):
        blobs(np.zeros((3, 3)), np.array([0, 1]), 2, GRID)


# --- in the readers ---

class Reader:
    grid_size, training, aug = GRID, False, None

    def load(self, i):
        c = cloud(3000, i)
        return c, np.random.default_rng(i).random((3000, 1), dtype=np.float32), np.arange(3000) % 16, 'frame%d' % i


def test_absent_the_sample_is_what_it_was_and_present_only_the_coordinates_change():
    from pcseg.pandaset_seg import sample_of, set_features
    old = sample_of(Reader(), 3)
    none, new = sample_of(set_features(Reader(), None), 3), sample_of(set_features(Reader(), 'gblobs'), 3)
    assert set(old) == set(none) == set(new) and all(np.array_equal(old[k], none[k]) for k in old)
    assert all(np.array_equal(old[k], new[k]) for k in old if k != 'feat')
    assert old['feat'].shape[1] == 4 and new['feat'].shape[1] == WIDTH + 1 and new['feat'].dtype == np.float32
    assert np.array_equal(old['feat'][:, 3], new['feat'][:, 12]) and np.abs(new['feat'][:, :3]).max() <= GRID / 2 + 1e-6
    with pytest.raises(ValueError):
        set_features(Reader(), 'blobs')


def test_the_augmented_cloud_is_the_one_described():
    """The blobs are taken after the augmentation, in the voxels the network gets."""
    from pcseg.pandaset_seg import sample_of, set_features
    r = set_features(Reader(), 'gblobs')
    r.training, r.aug = True, {'ROTATE_Z_PROB': 1.0, 'SCALE': [0.9, 1.1], 'FLIP_PROB': 0.5, 'JITTER': [0.005, 0.02]}
    plain = Reader()
    plain.training, plain.aug = True, r.aug
    np.random.seed(5)
    a = sample_of(plain, 0)
    np.random.seed(5)
    b = sample_of(r, 0)
    assert np.array_equal(a['grid_coord'], b['grid_coord'])
    centre = (np.floor(a['feat'][:, :3].astype(np.float64) / GRID) + 0.5) * GRID
    alone = ~b['feat'][:, 3:12].any(1)                             # one point in the voxel: its own offset
    assert alone.sum() > 100 and np.abs((a['feat'][:, :3] - centre)[alone] - b['feat'][alone, :3]).max() < 1e-5


TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'tools'))


@pytest.fixture
def train_seg():
    if TOOLS not in sys.path:
        sys.path.insert(0, TOOLS)
    import _init_path  # noqa: F401
    import train_seg as t
    cwd = os.getcwd()
    os.chdir(TOOLS)
    yield t
    os.chdir(cwd)


def test_the_row_differs_from_its_base_in_the_input_alone(train_seg):
    base, row = (train_seg.load_cfg('cfgs/pcseg/%s.yaml' % n) for n in ('spunet-nuscenes', 'spunet-nuscenes-gblobs'))
    assert row.DATA.pop('FEATURES') == 'gblobs' and row.MODEL.IN_CHANNELS == 13
    row.MODEL.IN_CHANNELS = base.MODEL.IN_CHANNELS
    assert all(row[k] == base[k] for k in ('DATA', 'MODEL', 'OPTIMIZATION'))


def test_the_network_and_the_readers_take_the_key(train_seg):
    cfg = train_seg.load_cfg('cfgs/pcseg/spunet-nuscenes-gblobs.yaml')
    m = train_seg.build_model(cfg, 16)
    assert m.conv_input[0].weight.shape[-1] == 13 or 13 in m.conv_input[0].weight.shape
    with pytest.raises(NotImplementedError):
        train_seg.build_stats_dataset(cfg)
    cfg.MODEL.IN_CHANNELS = 4
    with pytest.raises(ValueError):
        train_seg.build_model(cfg, 16)
    cfg = train_seg.load_cfg('cfgs/pcseg/spunet-nuscenes-gblobs.yaml')
    if not os.path.isdir(cfg.DATA.ROOT):
        pytest.skip('nuScenes absent')
    sets = train_seg.build_datasets(cfg)
    s = sets['val'][0]
    assert s['feat'].shape[1] == 13 and np.abs(s['feat'][:, :3]).max() <= GRID / 2 + 1e-6 and sets['train'].features == 'gblobs'
