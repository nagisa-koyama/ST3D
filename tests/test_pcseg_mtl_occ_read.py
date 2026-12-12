"""The declared reading of O_x against D_x and J_x (experiments_md 20261211_03 §5, §8)."""
import json
import os
import sys

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_mtl_occ_read as O  # noqa: E402

ARMS = ('target', 'source', 'target_adabn', 'target_adabn_cone')


@pytest.mark.parametrize('g_o,g_j,word', [
    (3, 3, 'shape alone'), (2, 0.01, 'shape alone'), (5, 6.9, 'shape alone'),
    (2, 0, 'more than the point labels'), (4, 1, 'more than the point labels'), (2.5, -3, 'more than the point labels'),
    (0, 2, 'classes add'), (2, 4, 'classes add'), (-3, 5, 'classes add'),
    (0, 0, 'neither'), (1.9, -1.9, 'neither'), (-1.9, 1.9, 'neither'),
    (-2, 0, 'occupancy costs'), (-3, -3, 'occupancy costs'), (-2, 1, 'occupancy costs'),
    (1, 2.5, 'unclear'), (0, -3, 'unclear'), (-1, -2, 'unclear')])
def test_occ_reading(g_o, g_j, word):
    assert word in O.occ_reading(g_o, g_j)


def _bev(plus):
    base = {'target': 30., 'source': 50., 'target_adabn': 25., 'target_adabn_cone': 40.}
    return {r: {a: {c: v + p for c in O.CLASSES} for a, v in base.items()} for r, p in plus.items()}


def test_readings_take_the_gains_against_d_x():
    bev = _bev({'det_xyz': 0., 'joint_xyz': 0., 'occ_xyz': 0.})
    bev['joint_xyz']['target']['Pedestrian'] += 2.8
    bev['occ_xyz']['target']['Pedestrian'] += 3.0
    bev['occ_xyz']['source']['Car'] -= 2.5
    r = O.readings(bev, 0.1, 0.106)
    assert r['Pedestrian']['g_O']['target'] == pytest.approx(3.0) and r['Pedestrian']['g_J']['target'] == pytest.approx(2.8)
    assert 'shape alone' in r['Pedestrian']['reading'] and 'larger on the target' in r['Pedestrian']['sides']
    assert 'gone after AdaBN' in r['Pedestrian']['after_adabn']
    assert r['Car']['reading'] == 'neither' and r['Car']['sensor_gap'] == {'det': 20., 'occ': 17.5}
    assert r['adabn_effect']['Car']['target_adabn_cone']['word'] == 'helps'
    assert r['adabn_effect']['Car']['target_adabn']['word'] == 'costs'


def test_a_weak_pull_qualifies_neither_only():
    bev = _bev({'det_xyz': 0., 'joint_xyz': 0., 'occ_xyz': 0.})
    bev['occ_xyz']['target']['Car'] -= 3
    r = O.readings(bev, 0.05, 0.106)                         # below half of segmentation's ratio
    assert r['pull']['below_half'] and 'not tested at the pull' in r['Pedestrian']['reading']
    assert r['Car']['reading'] == 'occupancy costs'
    assert not O.readings(bev, 0.054, 0.106)['pull']['below_half']


def test_pull_is_the_ratio_of_the_late_norms():
    assert O.pull({'grad/norm_det': 0.664, 'grad/norm_seg': 0.0702}, 'seg') == pytest.approx(0.1057, abs=1e-4)


def _put(path, arm, **kw):
    info = dict({'arm': arm, 'cfg': O.CFG, 'ckpt': '/storage/wandb/run-x/files/ckpt/checkpoint_epoch_115.pth', 'epoch': 115,
                 'subset': False, 'device': 0 if arm == 'source' else 1,
                 'adabn': {'cone': arm.endswith('cone')} if 'adabn' in arm else None}, **kw)
    (path / arm).mkdir(exist_ok=True)
    (path / arm / 'arm.json').write_text(json.dumps(info))


def test_check_folder_refuses_another_row_epoch_or_run(tmp_path):
    src = '/home/koyama/data/wandb/run-x/files'
    for arm in ARMS:
        _put(tmp_path, arm)
    O.check_folder(str(tmp_path), src)
    with pytest.raises(RuntimeError):
        O.check_folder(str(tmp_path), '/home/koyama/data/wandb/run-y/files')
    for kw in ({'cfg': 'p64-gt-joint-xyz'}, {'epoch': 110}, {'subset': True},
               {'ckpt': '/storage/wandb/run-x/files/ckpt/checkpoint_epoch_114.pth', 'epoch': 115}):
        _put(tmp_path, 'target_adabn', **kw)
        with pytest.raises(RuntimeError):
            O.check_folder(str(tmp_path), src)
        _put(tmp_path, 'target_adabn')


def test_check_base_needs_the_four_rows_read():
    ap = {a: {c: [10., 5.] for c in O.CLASSES} for a in ARMS}
    base = {'rows': {'det_xyz': {'ap': ap}, 'joint_xyz': {'ap': ap}},
            'procedure': {'det_xyz': {c: 0.01 for c in O.CLASSES}}, 'readings': {}}
    assert O.check_base(base)['joint_xyz']['target']['Car'] == 10.
    with pytest.raises(RuntimeError):
        O.check_base(dict(base, procedure={'det_xyz': {'Car': 0.2}}))
    with pytest.raises(RuntimeError):
        O.check_base({k: v for k, v in base.items() if k != 'readings'})
