"""Items 166 / 167 (experiments_md T05 §5): the scoring configs of IA-SSD's method rows on nuScenes and of Table 5's nuScenes-trained
detectors on Waymo val.

- item 167's scoring config holds the detectors' own network (source mean_size included) and Waymo val as CenterPoint's N->W rows are
  scored (rule G), at item 97's Waymo budget. Nothing of the KITTI target is left in it.
- The detectors' training reads no target: source-only, accumulation and control share one network and differ from it in source data.
- item 166's four configs hold one nuScenes evaluation block, and within each pair one network.
"""
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402

A, PC = 'cfgs/da-ieee-access-analysis/', 'cfgs/da-ieee-access-pointrcnn/'
TWIN = A + 'item167/iassd-pb-evalonly-n2w.yaml'
A1, R = PC + 'iassd-sourceonly-recount-pb-nuscenes2kitti', PC + 'iassd-accum-procdepth-recount-pb-nuscenes2kitti'
EQ = A + 'item165/iassd-item165-eq-nuscenes2kitti'


def load(rel):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return plain(cfg_from_yaml_file(rel, EasyDict()))
    finally:
        os.chdir(cwd)


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    return [plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def test_waymo_twin_holds_the_detectors_network():
    t = load(TWIN)
    for c in (A1, R, EQ):
        d = load(c + '.yaml')
        assert t['MODEL'] == d['MODEL'] and t['CLASS_NAMES'] == d['CLASS_NAMES'] and t['ONTOLOGY'] == d['ONTOLOGY'], c
    assert t['DATA_CONFIG'] == load(A1 + '.yaml')['DATA_CONFIG']


def test_waymo_twin_scores_as_table_4():
    t, c, w = load(TWIN), load('cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml'), load(A + 'item97/iassd-pb-evalonly-on-waymo.yaml')
    a, b = t['DATA_CONFIG_TAR'], c['DATA_CONFIG_TAR']
    assert a.pop('DATA_PROCESSOR') == w['DATA_CONFIG_TAR']['DATA_PROCESSOR']
    b.pop('DATA_PROCESSOR'); b.pop('USE_PSEUDO_LABEL')
    assert a == b and a['SHIFT_COOR'] == [0.0, 0.0, -0.044] and a['DATASET'] == 'WaymoDataset' and a['SAMPLED_INTERVAL']['test'] == 5
    assert 'kitti_infos' not in str(t)


def test_kitti_scoring_block_is_the_three_rows_own():
    k = load(A1 + '-fovtar.yaml')
    for c in (R, EQ):
        d = load(c + '-fovtar.yaml')
        assert d['DATA_CONFIG_TAR'] == k['DATA_CONFIG_TAR'] and d['MODEL'] == k['MODEL'], c


def test_item166_pairs_share_network_and_evaluation_block():
    W = [load(A + f) for f in ('item156/iassd-ringpattern-pb20480-waymo2nuscenes.yaml', 'item112/iassd-latcount-pb-waymo2nuscenes.yaml')]
    P = [load(A + f) for f in ('item156/iassd-ringpattern-pb24576-pandaset2nuscenes.yaml', 'item112/iassd-latcount-pb-pandaset2nuscenes.yaml')]
    for a, b in (W, P):
        assert a['MODEL'] == b['MODEL']
    tar = W[0]['DATA_CONFIG_TAR']
    assert all(c['DATA_CONFIG_TAR'] == tar for c in W + P)
    assert tar['DATASET'] == 'NuScenesDataset' and tar['MAX_SWEEPS'] == 1
    assert [p['NAME'] for p in tar['DATA_PROCESSOR']] == ['mask_points_and_boxes_outside_range', 'sample_points', 'shuffle_points']
