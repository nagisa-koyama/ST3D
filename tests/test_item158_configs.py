"""Item 158 (experiments_md T05 §5 item 158; referee B's R8): N->K detectors trained WITHOUT object scaling.

Each new config must be its reference row's config (S0: 25743 / 31818's centerpoint-sourceonly-nuscenes.yaml; A0: 29354 /
38469's centerpoint-accum-procdepth-nuscenes2waymo.yaml) with ONE change: random_object_scaling in the DISABLE_AUG_LIST of
every source block. The entry stays listed (the augmentor skips it), the augmentor's queue loses exactly that step, and the
KITTI scoring configs the references were scored with must load the new checkpoints (same MODEL and CLASS_NAMES).
"""
import copy
import os
import sys
from pathlib import Path

from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402

A158 = 'cfgs/da-ieee-access-analysis/item158/'
DA = 'cfgs/da-ieee-access/'
# new config -> (reference training config, source blocks, KITTI scoring config of the references)
ROWS = {
    'centerpoint-item158-s0-sourceonly-noscale-nuscenes': (
        'centerpoint-sourceonly-nuscenes', ('DATA_CONFIG',), 'centerpoint-sourceonly-nuscenes2kitti'),
    'centerpoint-item158-a0-accum-procdepth-noscale-nuscenes2waymo': (
        'centerpoint-accum-procdepth-nuscenes2waymo', ('DATA_CONFIGS.NUSCENES_N008', 'DATA_CONFIGS.NUSCENES_N015'),
        'centerpoint-accum-procdepth-nuscenes2kitti'),
}
REF_DISABLE = ['normalize_object_size', 'random_object_rotation']
NEW_DISABLE = REF_DISABLE + ['random_object_scaling']


def load(rel):
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        cfg = EasyDict()
        cfg_from_yaml_file(rel, cfg)
    finally:
        os.chdir(cwd)
    return cfg


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def block(d, path):
    for k in path.split('.'):
        d = d[k]
    return d


def strip_pointers(d):
    if isinstance(d, dict):
        return {k: strip_pointers(v) for k, v in d.items() if k != '_BASE_CONFIG_'}
    return d


def test_only_the_disable_list_differs_from_the_reference():
    for new, (ref, blocks, _) in ROWS.items():
        a, b = plain(load(A158 + new + '.yaml')), plain(load(DA + ref + '.yaml'))
        assert a['_BASE_CONFIG_'] == DA + ref + '.yaml', new
        a, b = strip_pointers(a), strip_pointers(b)       # bookkeeping only; no runtime code reads them
        b2 = copy.deepcopy(b)
        for path in blocks:
            assert block(b2, path)['DATA_AUGMENTOR']['DISABLE_AUG_LIST'] == REF_DISABLE, (new, path)
            block(b2, path)['DATA_AUGMENTOR']['DISABLE_AUG_LIST'] = NEW_DISABLE
        assert a == b2, new
        assert a != b, new


def test_scaling_stays_listed_but_disabled_in_every_source_block():
    for new, (_, blocks, _) in ROWS.items():
        cfg = load(A158 + new + '.yaml')
        for path in blocks:
            aug = block(cfg, path).DATA_AUGMENTOR
            names = [c.NAME for c in aug.AUG_CONFIG_LIST]
            assert 'random_object_scaling' in names and 'random_object_scaling' in aug.DISABLE_AUG_LIST, (new, path)
            assert 'gt_sampling' not in names, (new, path)


def test_augmentor_queue_loses_exactly_object_scaling():
    from pcdet.datasets.augmentor.data_augmentor import DataAugmentor
    for new, (ref, blocks, _) in ROWS.items():
        a, b = load(A158 + new + '.yaml'), load(DA + ref + '.yaml')
        for path in blocks:
            qa = [f.func.__name__ for f in DataAugmentor(None, block(a, path).DATA_AUGMENTOR, a.CLASS_NAMES).data_augmentor_queue]
            qb = [f.func.__name__ for f in DataAugmentor(None, block(b, path).DATA_AUGMENTOR, b.CLASS_NAMES).data_augmentor_queue]
            assert 'random_object_scaling' in qb and 'random_object_scaling' not in qa, (new, path)
            assert qa == [n for n in qb if n != 'random_object_scaling'], (new, path)
            assert qa == ['random_world_flip', 'random_world_rotation', 'random_world_scaling'], (new, path, qa)


def test_reference_scoring_configs_load_the_new_checkpoints():
    for new, (ref, _, score) in ROWS.items():
        a, s, r = load(A158 + new + '.yaml'), load(DA + score + '.yaml'), load(DA + ref + '.yaml')
        for key in ('MODEL', 'CLASS_NAMES', 'ONTOLOGY'):
            assert plain(a[key]) == plain(s[key]) == plain(r[key]), (new, key)
        assert s.DATA_CONFIG_TAR.DATASET == 'KittiDataset', new


def test_rule8_frame_stats_separates_world_from_object_scaling():
    import numpy as np
    sys.path.insert(0, str(TOOLS / 'analysis'))
    import item158_aug_identity as I
    box = np.array([[1., 2., 0., 4., 2., 1.5, 0.], [5., -1., 0., 0.8, 0.6, 1.7, 1.]], dtype=np.float32)
    world = box.copy(); world[:, :6] *= 1.03                       # one factor for the frame (world scaling)
    s = I.frame_stats(box, world)
    assert s['boxes'] == 2 and s['spread'] < 1e-5 and s['moved'] > 1e-3
    obj = world.copy(); obj[0, 3:6] *= 1.1                         # one box scaled again (object scaling)
    assert I.frame_stats(box, obj)['spread'] > 1e-3
    assert I.frame_stats(box[:0], box[:0]) == {'boxes': 0}
