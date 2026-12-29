"""drop_empty_audit.pre_empty_counts (experiments_md 20261003_05 §5 item 151): positives only, the no-point count, and the
centre-in-grid subset."""
import importlib.util
import os

import numpy as np

_p = os.path.join(os.path.dirname(__file__), '..', 'tools', 'analysis', 'drop_empty_audit.py')
_spec = importlib.util.spec_from_file_location('_drop_empty_audit', _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _in_box(pts, b):
    lo, hi = b[:, None, :3] - b[:, None, 3:6] / 2, b[:, None, :3] + b[:, None, 3:6] / 2
    return ((pts[None] >= lo) & (pts[None] <= hi)).all(-1).sum(1)


def test_counts_positives_without_points_and_those_in_the_grid():
    pcr = [-10, -10, -2, 10, 10, 4]
    pts = np.array([[0, 0, 0], [5, 5, 0]], dtype=np.float32)
    boxes = np.array([[0, 0, 0, 1, 1, 1, 0, 1],      # Car, 1 point
                      [3, 0, 0, 1, 1, 1, 0, 1],      # Car, no point, centre in grid
                      [11, 0, 0, 4, 1, 1, 0, 1],     # Car, no point, centre outside the grid
                      [5, 5, 0, 1, 1, 1, 0, 2],      # Pedestrian, 1 point
                      [-3, 0, 0, 1, 1, 1, 0, -1],    # ignore band: not counted
                      [-4, 0, 0, 1, 1, 1, 0, -99]], dtype=np.float32)
    c = mod.pre_empty_counts(pts, boxes, pcr, 3, _in_box)
    assert c[:, 0].tolist() == [3, 2, 1]
    assert c[:, 1].tolist() == [1, 0, 0]
    assert c[:, 2].tolist() == [0, 0, 0]


def test_no_boxes():
    assert mod.pre_empty_counts(np.zeros((0, 3)), np.zeros((0, 8)), [0, 0, 0, 1, 1, 1], 3, _in_box).sum() == 0


def test_reads_every_platform_of_data_configs():
    from easydict import EasyDict
    one = EasyDict({'DATA_CONFIG': {'DATASET': 'A'}})
    two = EasyDict({'DATA_CONFIGS': {'LYFT_40BEAM': {'DATASET': 'L'}, 'LYFT_64BEAM': {'DATASET': 'L'}}})
    assert [k for k, _ in mod.data_configs(one)] == ['DATA_CONFIG']
    assert [k for k, _ in mod.data_configs(two)] == ['LYFT_40BEAM', 'LYFT_64BEAM']
