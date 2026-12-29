"""The pseudo-label pass reads the target with the target's own input features (experiments_md T05 §5 item 132).

From a024ec7 (2025-05-03) to 2026-12-16 `save_pseudo_label_epoch` forced the target dataset's encoder to x, y, z
before the pass and never undid it (the "restore" re-bound the same mutated object). An x, y, z, intensity target then
fed 3-column points to a voxel generator sized for 4 and died at spconv's assert (item 132 smoke 40246). These tests
fail on that code:
1. at `iter()` - when the pass's workers fork the dataset - the encoder still has the configured x, y, z, intensity,
   and encodes a KITTI-like 4-column cloud to 4 columns, the count the data processor's voxel generator is sized for;
2. after the pass the encoder is unchanged, so the training loader that forks next reads the same features;
3. an x, y, z target is untouched (the case the old override left unchanged).
The pass is stopped at `iter()` by the stub loader, so no model or GPU is needed.
"""
import os
import sys

import numpy as np
import pytest
from easydict import EasyDict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import _init_path  # noqa: E402,F401
from pcdet.datasets.processor.point_feature_encoder import PointFeatureEncoder  # noqa: E402
from pcdet.utils import self_training_utils as stu  # noqa: E402


class _Stop(Exception):
    pass


class _Loader:
    """A loader over a Subset-like wrapper; iter() records what a forking worker would see, then stops the pass."""

    def __init__(self, encoder):
        self.dataset = EasyDict(dataset=EasyDict(point_feature_encoder=encoder))
        self.seen = None

    def __iter__(self):
        enc = self.dataset.dataset.point_feature_encoder
        cloud = np.random.default_rng(0).random((50, 4)).astype(np.float32)
        out = enc.forward({'points': cloud.copy()})['points']
        self.seen = (list(enc.used_feature_list), enc.num_point_features, out.shape[1])
        raise _Stop

    def __len__(self):
        return 1


def _encoder(used, src):
    return PointFeatureEncoder(EasyDict(encoding_type='absolute_coordinates_encoding', used_feature_list=list(used),
                                        src_feature_list=list(src)))


def _run(loader):
    with pytest.raises(_Stop):
        stu.save_pseudo_label_epoch(None, loader, rank=1, leave_pbar=False, ps_label_dir='/nonexistent', cur_epoch=0)


def test_xyzi_target_keeps_its_four_features_during_and_after_the_pass():
    enc = _encoder(['x', 'y', 'z', 'intensity'], ['x', 'y', 'z', 'intensity'])
    loader = _Loader(enc)
    _run(loader)
    assert loader.seen == (['x', 'y', 'z', 'intensity'], 4, 4)
    assert list(enc.used_feature_list) == ['x', 'y', 'z', 'intensity']
    assert list(enc.point_encoding_config.used_feature_list) == ['x', 'y', 'z', 'intensity']
    assert loader.dataset.dataset.point_feature_encoder is enc


def test_xyz_target_is_unchanged():
    enc = _encoder(['x', 'y', 'z'], ['x', 'y', 'z', 'intensity'])
    loader = _Loader(enc)
    _run(loader)
    assert loader.seen == (['x', 'y', 'z'], 3, 3)
    assert list(enc.point_encoding_config.used_feature_list) == ['x', 'y', 'z']
