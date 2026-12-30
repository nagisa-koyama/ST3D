"""Item 178 (experiments_md T05 item 178): larger early-stage voxels with the later stages unchanged."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: E402,F401
from pcdet.config import cfg_from_yaml_file  # noqa: E402

SIZES = {'v': ([0.1, 0.1, 0.6], 40, [[1, 2, 2], [1, 2, 2], [2, 2, 2]], 4),
         'h': ([0.4, 0.4, 0.15], 160, [[2, 1, 1], [2, 1, 1], [2, 2, 2]], 1),
         'vh': ([0.4, 0.4, 0.6], 160, [[1, 1, 1], [1, 1, 1], [2, 2, 2]], 1)}
ARMS = {'ringpattern-waymo2nuscenes': 'centerpoint-ringpattern-waymo2nuscenes',
        'latcount-waymo2nuscenes': 'centerpoint-global-toponly-recount-latcount-waymo2nuscenes',
        'sourceonly-waymo2nuscenes': 'centerpoint-sourceonly-waymo',
        'sourceonly-waymo2waymo': 'centerpoint-sourceonly-waymo2waymo'}


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    return [plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def load(rel):
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        c = EasyDict()
        cfg_from_yaml_file(f'cfgs/da-ieee-access/{rel}.yaml', c)
    finally:
        os.chdir(cwd)
    return plain(c)


@pytest.mark.parametrize('v', SIZES)
@pytest.mark.parametrize('arm', ARMS)
def test_only_the_voxel_and_its_strides_differ(v, arm):
    size, points, strides, head = SIZES[v]
    a, b = load(f'item178/centerpoint-vox{v}-{arm}'), load(ARMS[arm])
    assert a['MODEL']['BACKBONE_3D'].pop('STAGE_STRIDES') == strides
    ta, tb = (c['MODEL']['DENSE_HEAD']['TARGET_ASSIGNER_CONFIG'] for c in (a, b))
    assert (ta['FEATURE_MAP_STRIDE'], tb['FEATURE_MAP_STRIDE']) == (head, 4)
    ta['FEATURE_MAP_STRIDE'] = 4
    for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        va, vb = a[k]['DATA_PROCESSOR'][-1], b[k]['DATA_PROCESSOR'][-1]
        assert (va['VOXEL_SIZE'], va['MAX_POINTS_PER_VOXEL']) == (size, points)
        assert (vb['VOXEL_SIZE'], vb['MAX_POINTS_PER_VOXEL']) == ([0.1, 0.1, 0.15], 10)
        va['VOXEL_SIZE'], va['MAX_POINTS_PER_VOXEL'] = vb['VOXEL_SIZE'], vb['MAX_POINTS_PER_VOXEL']
    assert a == b


def backbone(size, strides=None):
    from pcdet.models.backbones_3d.spconv_backbone import VoxelResBackBone8x
    cfg = EasyDict({'NAME': 'VoxelResBackBone8x'})
    if strides is not None:
        cfg.STAGE_STRIDES = strides
    grid = np.round(np.array([150.4, 150.4, 6.0]) / np.array(size)).astype(np.int64)
    return VoxelResBackBone8x(cfg, 3, grid)


def stages(net):
    shape, out = [int(x) for x in net.sparse_shape], []
    for block in (net.conv2, net.conv3, net.conv4, net.conv_out):
        c = block[0] if block is net.conv_out else block[0][0]
        shape = [(n + 2 * p - k) // s + 1 for n, p, k, s in zip(shape, c.padding, c.kernel_size, c.stride)]
        out.append(tuple(shape))
    return out


def test_absent_key_is_the_standard_backbone():
    net = backbone([0.1, 0.1, 0.15])
    assert [tuple(b[0][0].stride) for b in (net.conv2, net.conv3, net.conv4)] == [(2, 2, 2)] * 3
    assert stages(net) == [(21, 752, 752), (11, 376, 376), (5, 188, 188), (2, 188, 188)] and net.bev_stride == 8


@pytest.mark.parametrize('v', SIZES)
def test_the_later_stages_and_the_parameters_stay(v):
    size, _, strides, head = SIZES[v]
    base, new = backbone([0.1, 0.1, 0.15]), backbone(size, strides)
    assert stages(new)[1:] == stages(base)[1:]
    assert {k: t.shape for k, t in base.state_dict().items()} == {k: t.shape for k, t in new.state_dict().items()}
    assert new.bev_stride == 2 * head     # the 2D backbone upsamples by 2 before the head
    assert round(size[0] * head, 6) == 0.4


def test_the_source_only_row_trains_as_its_reference():
    a, b = load('centerpoint-sourceonly-waymo'), load('centerpoint-sourceonly-waymo2waymo')     # 31624 trained with the second
    for k in ('DATA_CONFIG', 'MODEL', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY'):
        assert a[k] == b[k], k
