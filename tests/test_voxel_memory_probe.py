"""voxel_memory_probe.py (experiments_md T05 §5 item 138 (g)): the probe must change exactly the depth and the training
voxel cap of the block it measures, on the real method configs, and nothing else. CPU only.
"""
import copy
import os
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import voxel_memory_probe as vmp  # noqa: E402

NUSC = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2waymo.yaml'      # teacher 29354 / 38469
PANDA = 'cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep.yaml'  # P_s->P_f 29327 / 29602


def load(rel):
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(rel, EasyDict())
    finally:
        os.chdir(cwd)


def voxel_step(block):
    return [p for p in block.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels']


@pytest.mark.parametrize('rel,block,trained,cap', [
    (NUSC, 'NUSCENES_N008', 22, 150000), (NUSC, 'NUSCENES_N015', 17, 150000), (PANDA, 'DATA_CONFIG', 4, 250000)])
def test_depth_and_cap_only(rel, block, trained, cap):
    cfg = load(rel)
    before = copy.deepcopy(cfg)
    b = vmp.select_block(cfg, block)
    old_sweeps, old_cap = vmp.set_depth_and_lift_cap(b, 45)
    assert (old_sweeps, old_cap['train']) == (trained, cap)
    assert b.MAX_SWEEPS == 45
    assert voxel_step(b)[0].MAX_NUMBER_OF_VOXELS['train'] == vmp.LIFTED
    # everything else in the config is untouched
    b2 = vmp.select_block(before, block)
    b2.MAX_SWEEPS = 45
    voxel_step(b2)[0].MAX_NUMBER_OF_VOXELS = dict(voxel_step(b)[0].MAX_NUMBER_OF_VOXELS)
    assert cfg == before


def test_other_block_untouched():
    cfg = load(NUSC)
    other = copy.deepcopy(cfg.DATA_CONFIGS.NUSCENES_N015)
    vmp.set_depth_and_lift_cap(vmp.select_block(cfg, 'NUSCENES_N008'), 60)
    assert cfg.DATA_CONFIGS.NUSCENES_N015 == other


def test_missing_block_refused():
    with pytest.raises(SystemExit):
        vmp.select_block(load(PANDA), 'NUSCENES_N008')


def test_voxels_per_sample_counts_empty_samples():
    import numpy as np
    coords = np.array([[0, 1, 1, 1], [0, 2, 2, 2], [2, 0, 0, 0]])
    assert vmp.voxels_per_sample({'voxel_coords': coords}, 3) == [2, 0, 1]


def test_probe_driver_binds_root_st3d_for_pandaset():
    """41340: PandaSet's infos hold absolute /root/ST3D/... paths; without the bind every PandaSet depth failed."""
    for drv in (TOOLS / 'scripts').glob('_voxel_probe_*.sh'):
        text = drv.read_text()
        if 'pandaset' in text.lower():
            assert '--bind /home/koyama/code/ST3D:/root/ST3D' in text, drv.name
