"""CPU tests of tools/analysis/fig_example_scan_pattern_dump.py: the named configs hold the swap their role says, and the
helpers count and compare clouds as the README states."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import fig_example_scan_pattern_dump as m  # noqa: E402

ARMS = {('kitti', 'scanpattern'): 'RING_THIN', ('kitti', 'random'): 'RANGE_KEEP',
        ('pandargt', 'scanpattern'): 'LATTICE_THIN', ('pandargt', 'random'): 'LATTICE_COUNT'}


def _block(path):
    from pcdet.datasets.point_calibration import source_data_config
    old = os.getcwd()
    os.chdir(TOOLS)
    try:
        return source_data_config(m.fx.load_cfg(path))
    finally:
        os.chdir(old)


@pytest.mark.parametrize('sensor,role', [(s, r) for s in m.RUNS if s != 'nuscenes' for r in m.runs_of(s)])
def test_config_holds_the_swap_of_its_role(sensor, role):
    blk = _block(m.runs_of(sensor)[role][0])
    swap = blk.get('TRAIN_FACTOR_SWAP', None)
    assert (list(swap) if swap else []) == ([ARMS[sensor, role]] if (sensor, role) in ARMS else [])
    ringed = sensor.startswith('lyft') or sensor in ('waymo', 'pandar64')
    assert (blk.get('RING_PATTERN', None) is not None) == (ringed and role == 'scanpattern')
    assert blk.get('HIST_DIST_REFERENCE_CFG', None) == (m.runs_of(sensor)['scanpattern'][0] if ringed and role == 'random'
                                                        else None)
    assert bool(blk.get('FOV_POINTS_ONLY', False)) == (sensor == 'kitti')


def test_every_run_is_named_once_and_seeds_pair_across_roles():
    jobs = [j for s in m.RUNS for _, js, _ in m.runs_of(s).values() for j, _, _ in js]
    assert len(jobs) == len(set(jobs))
    for s in [s for s in m.RUNS if s != 'nuscenes']:         # nuScenes: the target view only
        r = m.runs_of(s)
        assert [x[1] for x in r['scanpattern'][1]] == [x[1] for x in r['random'][1]]


def test_same_cloud_ignores_order_and_refuses_a_moved_or_missing_point():
    a = np.random.default_rng(0).uniform(-50, 50, (500, 3))
    b = a[::-1].copy()
    assert m.same_cloud(a, b)
    assert not m.same_cloud(a, b[1:])
    b[3] += 0.1
    assert not m.same_cloud(a, b)


def test_in_grid_counts_all_three_axes():
    p = np.array([[0, 0, 0], [80, 0, 0], [0, 0, 5], [0, -80, 0]], np.float32)
    assert m.in_grid(p, [-75.2, -75.2, -2, 75.2, 75.2, 4]) == 1


def test_points_in_box_follows_the_heading():
    p = np.array([[10, 0, 0], [10, 1.9, 0], [11.9, 0, 0], [10, 0, 0.9]], np.float32)
    assert m.points_in_box(p, [10, 0, 0, 4, 2, 1.5, 0.0]) == 2             # the +-0.75 m height drops the last one
    assert m.points_in_box(p, [10, 0, 0, 4, 2, 1.5, np.pi / 2]) == 2       # turned: the other of the two end points
    assert m.points_in_box(p[1:2], [10, 0, 0, 4, 2, 1.5, np.pi / 2]) == 1


def test_near_cars_reads_class_range_from_the_sensor_and_length():
    b = [[12, 0, 0, 4.5, 2, 1.5, 0], [10, 0, 0, 9, 2.5, 3, 0], [9.5, 0, 0, 4.5, 2, 1.5, 0], [30, 0, 0, 4.5, 2, 1.5, 0],
         [11, 0, 0, 0.8, 0.8, 1.7, 0]]
    names = ['Vehicle', 'Vehicle', 'Vehicle', 'Vehicle', 'Pedestrian']
    assert m.near_cars(b, names, {'Vehicle'}, (0.0, 0.0), 9, 13) == [2, 0]
    assert m.near_cars(b, names, {'Vehicle'}, (1.43, 0.0), 9, 13) == [0]
    assert m.near_cars([], [], {'Vehicle'}, (0.0, 0.0), 9, 13) == []


def test_pick_near_skips_a_sparse_car_and_reports_the_picked_one():
    box = np.array([[10.0, 0, 0, 4, 2, 1.5, 0]])
    full = np.tile([[10.0, 0, 0]], (m.NEAR_MIN_POINTS, 1))
    i, car = m.pick_near('lyft64near', 101, lambda n: (box, ['car'], (0.0, 0.0)), lambda n: full[: 10 if n < 50 else None],
                         {'car'})
    assert i == 50 and car['points_recorded'] == m.NEAR_MIN_POINTS and car['range_m'] == 10.0
    with pytest.raises(AssertionError, match='no waymonear'):
        m.pick_near('waymonear', 101, lambda n: (box, ['car'], (0.0, 0.0)), lambda n: full[:10], {'car'})


def test_is_subset():
    a = np.random.default_rng(1).uniform(-50, 50, (300, 3)).astype(np.float32)
    assert m.is_subset(a[::3], a) and not m.is_subset(a, a[::3])


def test_merge_keeps_earlier_files_and_roles_and_replaces_same_names():
    old = dict(files=[dict(file='a.npz', n=1), dict(file='b.npz', n=1)], counts=dict(kitti=dict(random=1)), checks=dict(x=1),
               commit='old')
    new = dict(files=[dict(file='b.npz', n=2)], counts=dict(kitti=dict(random_full=2)), checks=dict(y=2), commit='new')
    out = m.merge(old, new)
    assert [(f['file'], f['n']) for f in out['files']] == [('a.npz', 1), ('b.npz', 2)]
    assert out['counts'] == dict(kitti=dict(random=1, random_full=2))
    assert out['checks'] == dict(x=1, y=2) and out['commit'] == 'new'
    assert old['counts'] == dict(kitti=dict(random=1))


@pytest.mark.parametrize('role', ['scanpattern', 'random'])
def test_kitti_swap_draw_does_not_depend_on_the_crop(role):
    """The full files rest on this: the swap acts on the raw scan with a draw seeded by the frame alone."""
    from pcdet.datasets.kitti import kitti_factor_swap as k
    swap = _block(m.runs_of('kitti')[role][0]).TRAIN_FACTOR_SWAP
    az = np.tile(np.linspace(0, 2 * np.pi, 400, endpoint=False), 64)
    el = np.radians(np.repeat(np.linspace(2, -24, 64), 400))
    p = np.stack([20 * np.cos(az), 20 * np.sin(az), 20 * np.tan(el), np.zeros(len(az))], 1).astype(np.float32)
    np.random.seed(1)
    a = k.apply_points(p, swap, '000513')
    np.random.seed(2)
    assert np.array_equal(a, k.apply_points(p, swap, '000513')) and 0 < len(a) < len(p)


@pytest.mark.parametrize('picked,words', [({}, 'same frames'), ({'waymonear': dict(range_m=11.4)}, 'extra frames with a car')])
def test_readme_says_which_frames_it_holds(tmp_path, picked, words):
    s = 'waymonear' if picked else 'kitti'
    f = dict(file='%s_random.npz' % s, dataset='d', what='w', points=1, points_in_grid=1, gt_boxes=0, role='random', config='c')
    man = dict(commit='abc', seed=666, status={s: 'ok'}, files=[f], counts={s: dict(random=dict(lines=None))}, checks={},
               calibration={}, picked=picked, frames={s: 'x'}, previews={})
    m.write_readme(tmp_path, man)
    assert words in (tmp_path / 'README.md').read_text().split('## Status')[0]
