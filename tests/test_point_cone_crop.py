"""POINT_CONE_CROP (experiments_md 20261003_05 §5 item 79): the point cone test equals the evaluation's box cone test,
the loader hook crops only when the key is set, the helper refuses other datasets, and adabn_eval guards the flag.
Run from the repo root in the container."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402  (the checkout's pcdet)
from pcdet.datasets.dataset import DatasetTemplate  # noqa: E402
from pcdet.datasets.pandaset import pandaset_dataset as pd_mod  # noqa: E402
from pcdet.utils import adabn_utils  # noqa: E402


def _points(rng, n=20000):
    xy = rng.uniform(-80, 80, (n, 2))
    return np.concatenate([xy, rng.uniform(-2, 4, (n, 1)), rng.rand(n, 1)], 1).astype(np.float32)


@pytest.mark.parametrize('fov,heading', [(60.0, 0.0), (90.0, 45.0), (120.0, -30.0), (30.0, 200.0)])
def test_point_test_equals_the_box_cone_test(fov, heading):
    p = _points(np.random.RandomState(0))
    boxes = np.concatenate([p[:, :3], np.ones((len(p), 3)), np.zeros((len(p), 1))], 1).astype(np.float64)
    want = DatasetTemplate.extract_fov_gt(boxes, fov, heading)
    got = pd_mod.cone_point_mask(p, fov, heading)
    assert got.dtype == bool and (got == want).all()
    assert 0 < got.sum() < len(p)


def test_identity_and_empty():
    p = _points(np.random.RandomState(1), 100)
    assert pd_mod.cone_point_mask(p, 360.0).all()
    assert pd_mod.cone_point_mask(np.zeros((0, 4), np.float32), 60.0).shape == (0,)


class _Stub(pd_mod.PandasetDataset):
    """The real __getitem__ over stubbed I/O: no PandaSet on disk is needed."""
    def __init__(self, cfg, pts):
        self.dataset_cfg, self.training, self._pts = cfg, False, pts
        self.pandaset_infos = [dict(sequence='001', frame_idx=0)]

    def _get_pose(self, info):
        return dict(position=dict(x=0, y=0, z=0), heading=dict(w=1, x=0, y=0, z=0))

    def _get_points_with_sweeps(self, info, pose):
        return self._pts.copy()

    def _get_annotations(self, info, pose):
        return np.zeros((0, 7), np.float32), np.zeros(0, '<U10'), 0.0

    def prepare_data(self, data_dict):
        return data_dict


def _stub_cfg(**kw):
    return EasyDict(dict(SHIFT_COOR=[0.0, 0.0, 0.3], **kw))


def test_loader_hook(monkeypatch):
    monkeypatch.setattr(pd_mod, 'pose_dict_to_numpy', lambda pose: np.zeros(7))
    p = _points(np.random.RandomState(2), 5000)
    shifted = p.copy(); shifted[:, :3] += np.array([0.0, 0.0, 0.3], np.float32)
    base = _Stub(_stub_cfg(), p)[0]['points']
    assert np.array_equal(base, shifted)                                   # key absent: unchanged
    ident = _Stub(_stub_cfg(POINT_CONE_CROP=dict(DEGREE=360.0)), p)[0]['points']
    assert np.array_equal(ident, base)                                     # identity setting
    crop = _Stub(_stub_cfg(POINT_CONE_CROP=dict(DEGREE=60.0, HEADING=0.0)), p)[0]['points']
    assert np.array_equal(crop, base[pd_mod.cone_point_mask(base, 60.0, 0.0)])
    assert len(crop) < len(base)


def test_helper_copies_and_refuses_other_datasets():
    blk = EasyDict(DATASET='PandasetDataset', LIDAR_DEVICE=0)
    out = adabn_utils.with_point_cone_crop(blk, 60, 0)
    assert out.POINT_CONE_CROP == dict(DEGREE=60.0, HEADING=0.0) and 'POINT_CONE_CROP' not in blk
    with pytest.raises(ValueError):
        adabn_utils.with_point_cone_crop(EasyDict(DATASET='KittiDataset'), 60, 0)


def test_stats_loader_gives_the_dataset_a_logger(monkeypatch):
    """Job 37781 died in DatasetTemplate.__init__ (logger.info on None) when the crop check built the statistics loader
    without a logger; train_split_stats_loader now supplies one."""
    import pcdet.datasets as dsets
    seen = {}

    class Rec:
        def __init__(self, dataset_cfg, class_names, root_path, training, logger, model_ontology):
            seen['logger'] = logger
            logger.info('constructed')                    # what DatasetTemplate.__init__ does

        def __len__(self):
            return 10

        def __getitem__(self, i):
            return i

        def collate_batch(self, b):
            return b

    monkeypatch.setitem(dsets.__all__, 'RecDataset', Rec)
    blk = EasyDict(DATASET='RecDataset', DATA_SPLIT={'train': 'train', 'test': 'val'})
    dl = adabn_utils.train_split_stats_loader(blk, ['Car'], None, 4, 1, 0)
    assert seen['logger'] is not None and len(dl.dataset) == 4


# '--stats source' was refused here until item 144 (2026-12-21), which crops the SOURCE train clouds to the target cone on
# purpose (tests/test_item144_cone_stats.py); 'source_all' (several blocks) stays refused.
@pytest.mark.parametrize('extra', [['--stats', 'none'], ['--stats', 'source_all'],
                                   ['--stats', 'target', '--layers', 'x'], ['--stats', 'source', '--layers', 'x']])
def test_adabn_eval_guards_the_flag(extra):
    cmd = [sys.executable, 'analysis/adabn_eval.py', '--cfg_file',
           'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', '--ckpt', '/nonexistent.pth',
           '--stats_point_crop', 'cone'] + extra
    r = subprocess.run(cmd, cwd=TOOLS, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and '--stats_point_crop needs' in (r.stderr + r.stdout)
