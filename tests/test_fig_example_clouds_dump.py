"""CPU tests for the helpers of tools/analysis/fig_example_clouds_dump.py (bug-prevention checklist: a new tool's
non-trivial helpers are tested before it runs on real data)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_P = Path(__file__).resolve().parents[1] / 'tools' / 'analysis' / 'fig_example_clouds_dump.py'
_spec = importlib.util.spec_from_file_location('fig_example_clouds_dump', _P)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_match_values_returns_the_reference_value_of_each_query_point():
    rng = np.random.default_rng(0)
    ref = rng.uniform(-80, 80, size=(1000, 3)).astype(np.float32)
    vals = np.arange(1000)
    idx = rng.permutation(1000)[:300]
    assert np.array_equal(m.match_values(ref, vals, ref[idx]), vals[idx])


def test_match_values_raises_on_a_point_outside_the_reference():
    ref = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)
    with pytest.raises(ValueError, match='1 of 2'):
        m.match_values(ref, np.array([7, 8]), np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.01]], np.float32))


def test_match_values_takes_the_smallest_value_of_coincident_points():
    ref = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], np.float32)
    assert list(m.match_values(ref, np.array([5, -1, 3]), ref[[0, 2]])) == [-1, 3]


def test_match_values_handles_negative_coordinates_and_rejects_out_of_range_ones():
    ref = np.array([[-300.0, -0.0005, -2.0], [0.0, 0.0, 0.0]], np.float32)
    assert list(m.match_values(ref, np.array([1, 2]), ref)) == [1, 2]
    with pytest.raises(ValueError, match='cannot be keyed'):
        m.point_keys(np.array([[600.0, 0.0, 0.0]]))


def test_first_frame_with_cars_applies_range_count_and_class_in_stride():
    def frame(rs, names, pts):
        b = np.zeros((len(rs), 7))
        b[:, 0] = rs
        return b, np.array(names), np.array(pts)
    good = frame([12, 15, 20, 25, 30, 39], ['car'] * 6, [50] * 6)
    near = frame([5, 15, 20, 25, 30, 39], ['car'] * 6, [50] * 6)          # one car under 10 m
    few = frame([12, 15, 20, 25, 30, 39], ['car'] * 6, [50] * 5 + [3])     # one car under min_pts
    ped = frame([12, 15, 20, 25, 30, 39], ['car'] * 5 + ['pedestrian'], [50] * 6)
    empty = (np.zeros((0, 7)), np.array([]), np.array([]))
    frames = [near, few, ped, empty, good, good]
    B, N, P = zip(*frames)
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=1) == 4
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=2) == 4
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=3) is None
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=1, min_cars=5) == 0
    assert m.first_frame_with_cars(B[:4], N[:4], P[:4], {'car'}, stride=1) is None


def test_first_frame_with_cars_skips_the_point_test_without_counts():
    b = np.zeros((6, 7))
    b[:, 0] = [12, 15, 20, 25, 30, 39]
    assert m.first_frame_with_cars([b], [np.array(['car'] * 6)], None, {'car'}, stride=1) == 0


def test_cars_at_range_reads_only_the_first_len_boxes_names_and_the_cone():
    # KITTI: names and point counts carry DontCare entries after the boxes
    b = np.zeros((4, 7))
    b[:, 0] = [20.0, 20.0, 0.0, -20.0]
    b[:, 1] = [0.0, 20.0, 20.0, 0.0]          # bearings 0, 45, 90, 180 deg; ranges 20, 28.3, 20, 20
    names = np.array(['Car'] * 4 + ['DontCare', 'DontCare'])
    npts = np.array([50, 50, 50, 5, -1, -1])
    assert m.cars_at_range(b, names, {'Car'}) == 4
    assert m.cars_at_range(b, names, {'Car'}, npts=npts) == 3
    assert m.cars_at_range(b, names, {'Car'}, cone_half_deg=30.0) == 1
    assert m.cars_at_range(b, names, {'Car'}, cone_half_deg=45.0) == 2
    assert m.cars_at_range(np.zeros((0, 7)), np.array([]), {'Car'}) == 0


def test_sensor_angles_are_taken_about_the_origin_not_the_loader_frame_zero():
    origin = np.array([0.0, 0.0, 1.75])         # e.g. nuScenes' SHIFT_COOR: the sensor sits 1.75 m above loader z = 0
    pts = np.array([[10.0, 0.0, 1.75], [0.0, 10.0, 1.75 + 10.0], [-10.0, 0.0, 1.75 - 10.0 * np.tan(np.radians(30))]])
    az, el = m.sensor_angles_deg(pts, origin)
    assert np.allclose(az, [0.0, 90.0, 180.0])
    assert np.allclose(el, [0.0, 45.0, -30.0])
    _, el0 = m.sensor_angles_deg(pts, np.zeros(3))
    assert not np.isclose(el0[0], 0.0)          # about the shifted zero the level point would read 10 deg up


def test_rank_lines_by_elevation_orders_by_median_elevation_and_keeps_missing_lines():
    line = np.array([7, 7, 3, 3, 9, -1, 9])
    el = np.array([5.0, 5.2, -10.0, -9.0, 0.0, 30.0, 0.5])
    assert list(m.rank_lines_by_elevation(line, el)) == [2, 2, 0, 0, 1, -1, 1]
    assert list(m.rank_lines_by_elevation(np.array([-1, -1]), np.zeros(2))) == [-1, -1]


def test_box_corners_bev_rotates_counter_clockwise_about_the_centre():
    box = np.array([[10.0, 5.0, 0.0, 4.0, 2.0, 1.5, np.pi / 2, 1.0]])
    c = m.box_corners_bev(box)[0]
    # a 4 x 2 box turned 90 deg: 2 m along x, 4 m along y
    assert np.allclose(sorted(set(np.round(c[:, 0], 6))), [9.0, 11.0])
    assert np.allclose(sorted(set(np.round(c[:, 1], 6))), [3.0, 7.0])
    assert np.allclose(c[0], [10.0 - 1.0, 5.0 + 2.0])   # the local (+dx/2, +dy/2) corner maps to (-1, +2)
    assert m.box_corners_bev(np.zeros((0, 8))).shape == (0, 4, 2)


def test_pandaset_origin_goes_to_the_normative_axes():
    # PandaSet ego: x right, y forward. The Pandar64 origin (0, 0.5, 1.86) is 0.5 m forward: normative (0.5, 0, 1.86)
    assert np.allclose(m.pandaset_to_normative([0.0, 0.5, 1.86]), [0.5, 0.0, 1.86])
    assert np.allclose(m.pandaset_to_normative([1.0, 0.0, 0.0]), [0.0, -1.0, 0.0])   # right = -y (y points left)


def test_config_diff_ignores_base_config_and_counts_missing_keys():
    a = dict(_BASE_CONFIG_='x', A=1, B=dict(c=2), RING_PATTERN=dict(s=1.33))
    b = dict(_BASE_CONFIG_='y', A=1, B=dict(c=2))
    assert m.config_diff(a, b) == ['RING_PATTERN']
    assert m.config_diff(dict(A=1), dict(A=2)) == ['A']


def _npz(path, pts, **extra):
    base = dict(points=pts.astype(np.float32), gt_boxes=np.array([[15.0, 0.0, 0.5, 4.0, 2.0, 1.5, 0.3, 1.0]], np.float32),
                gt_names=np.array(['Car']), class_names=np.array(['Car', 'Pedestrian', 'Cyclist']),
                frame_id=np.asarray('f0'), origin=np.array([0.0, 0.0, 1.8], np.float32))
    base.update(extra)
    np.savez_compressed(path, **base)


def test_previews_render_depth_and_bev_panels_and_skip_what_is_missing(tmp_path):
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-40, 40, (2000, 2)), rng.uniform(-1, 2, 2000)]
    _npz(tmp_path / 'a.npz', pts, line=rng.integers(-1, 32, 2000).astype(np.int16))
    _npz(tmp_path / 'b.npz', pts[:500])                                            # no line index: drawn grey
    _npz(tmp_path / 'c.npz', pts, time_lag=np.r_[np.zeros(1000), np.full(1000, 0.4)].astype(np.float32))
    _npz(tmp_path / 'n.npz', pts, origin=np.array([np.nan] * 3, np.float32))       # unknown origin
    png = m.render_depth(tmp_path, tmp_path / 'd.png', 't', [('a', 'A'), ('b', 'B'), ('n', 'N'), ('missing', 'M')])
    assert png is not None and (tmp_path / 'd.png').stat().st_size > 10000
    png = m.render_bev(tmp_path, tmp_path / 'e.png', 't', [('b', 'B'), ('c', 'C'), ('n', 'N')])
    assert png is not None and (tmp_path / 'e.png').stat().st_size > 10000
    assert m.render_depth(tmp_path, tmp_path / 'x.png', 't', [('missing', 'M'), ('n', 'N')]) is None
    assert not (tmp_path / 'x.png').exists()


def test_line_colours_are_one_ramp_light_to_dark_and_grey_without_a_line():
    c = m.line_colours(np.array([0, 31, -1]))
    assert c[0, :3].sum() > c[1, :3].sum()                   # line 0 (lowest) is lighter than the top line
    assert np.allclose(c[2, :3], [0x66 / 255.0] * 3)


# --- 2026-12-06 (evening): padded sweeps and the display frame ---------------------------------------------------------

def _info(token, sweeps, cars=True):
    b = np.array([[15.0 + 3 * k, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0] for k in range(6)]) if cars else np.zeros((0, 7))
    return dict(token=token, lidar_path='samples/%s.bin' % token, sweeps=sweeps, gt_boxes=b,
                gt_names=np.array(['car'] * len(b)), num_lidar_pts=np.full(len(b), 50))


def test_nus_pick_does_not_count_a_padded_copy_as_a_real_sweep():
    """The infos pad a keyframe near its scene start with copies of its last real sweep, and the copies carry a
    transform. The pre-fix pick tested only the transform, so it took entry 0 (one real sweep) as having two."""
    eye = np.eye(4)
    one = dict(lidar_path='sweeps/a.bin', transform_matrix=eye)
    infos = [_info('t0', [one, dict(one)])] + [_info('x%d' % k, [], cars=False) for k in range(1, 50)]
    infos.append(_info('t50', [dict(lidar_path='sweeps/b.bin', transform_matrix=eye),
                               dict(lidar_path='sweeps/c.bin', transform_matrix=eye)]))

    class DS:
        dataset_cfg = dict(VEHICLE='n008')
    ds = DS()
    ds.infos = infos
    ctx = {}
    assert m.nus_pick(ctx, ds, need_sweeps=2) == 50
    assert ctx['nus_token'] == 't50' and 'and 2 real sweeps behind it' in ctx['nus_rule']


def test_distinct_sweep_count_drops_untransformed_anchor_and_repeated_files():
    eye = np.eye(4)
    sw = [dict(lidar_path='samples/k.bin', transform_matrix=None),       # scene start: the anchor itself, no transform
          dict(lidar_path='samples/k.bin', transform_matrix=eye),        # the anchor's file
          dict(lidar_path='sweeps/a.bin', transform_matrix=eye),
          dict(lidar_path='sweeps/a.bin', transform_matrix=eye),         # a padded copy
          dict(lidar_path='sweeps/b.bin', transform_matrix=eye)]
    assert m.distinct_sweep_count(sw, 'samples/k.bin') == 2
    assert m.distinct_sweep_count([], 'samples/k.bin') == 0


def test_display_frame_puts_each_datasets_forward_on_plus_x():
    """nuScenes' loader frame has forward +y, Lyft's -x; the previews turn both so forward is +x (left +y)."""
    pts = np.array([[0.0, 10.0, 1.0], [-10.0, 0.0, 1.0]], np.float32)
    box = np.array([[0.0, 10.0, 0.5, 4.0, 2.0, 1.5, np.pi / 2, 1.0]], np.float32)
    z = dict(points=pts, origin=np.array([0.0, 0.0, 1.75], np.float32), gt_boxes=box)
    n = m.to_display_frame(z, 'W2N_nuscenes_reference')
    assert np.allclose(n['points'], [[10.0, 0.0, 1.0], [0.0, 10.0, 1.0]], atol=1e-5)
    assert np.allclose(n['gt_boxes'][0, :2], [10.0, 0.0], atol=1e-5) and abs(n['gt_boxes'][0, 6]) < 1e-6
    assert np.allclose(n['gt_boxes'][0, 7], 1.0) and np.allclose(z['points'], pts)   # class kept, input not changed
    ly = m.to_display_frame(z, 'L2N_lyft40_lattice')
    assert np.allclose(ly['points'], [[0.0, -10.0, 1.0], [10.0, 0.0, 1.0]], atol=1e-5)
    assert m.to_display_frame(z, 'N2W_waymo_reference') is z and m.forward_yaw_deg('Ps2N_pandar64_full') == 0.0
    nan = dict(z, origin=np.array([np.nan] * 3, np.float32))
    assert np.isnan(m.to_display_frame(nan, 'N2W_nuscenes_accum_a4')['origin']).all()


def test_a4_sweep_summary_counts_distinct_sweeps_and_reads_the_travel_direction():
    """fig_example_clouds_dump_a4.sweep_summary: the oldest sweep 5 m behind along -y means forward is +y (nuScenes)."""
    spec = importlib.util.spec_from_file_location('fig_example_clouds_dump_a4', _P.parent / 'fig_example_clouds_dump_a4.py')
    a4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a4)

    def tm(y):
        t = np.eye(4)
        t[1, 3] = y
        return t
    sw = [dict(lidar_path='sweeps/%d.bin' % k, transform_matrix=tm(-0.25 * (k + 1))) for k in range(20)]
    sw += [dict(sw[-1])] * 5                                  # padded copies of the last real sweep
    s = a4.sweep_summary(dict(sweeps=sw, lidar_path='samples/k.bin'), 21)
    assert (s['stored'], s['distinct_in_first_14'], s['distinct_in_first_n'], s['distinct_in_all']) == (25, 14, 20, 20)
    assert s['travel_direction_xy'] == [0.0, 1.0] and s['oldest_origin_distance_m'] == 5.0
    still = a4.sweep_summary(dict(sweeps=[dict(lidar_path='s.bin', transform_matrix=tm(-0.2))], lidar_path='k'), 21)
    assert still['travel_direction_xy'] is None


def test_a4_work_dir_cleanup_leaves_nfs_placeholders_and_npz_loads_closed(tmp_path):
    """Job 38502 died removing its work dir: an npz still open on NFS had become a .nfs* file (EBUSY on unlink)."""
    spec = importlib.util.spec_from_file_location('fig_example_clouds_dump_a4', _P.parent / 'fig_example_clouds_dump_a4.py')
    a4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a4)
    w = tmp_path / 'w'
    w.mkdir()
    np.savez(w / 'x.npz', points=np.zeros((3, 3), np.float32))
    d = a4.load_npz(w / 'x.npz')
    assert isinstance(d, dict) and d['points'].shape == (3, 3)
    (w / '.nfs000123').write_bytes(b'')
    assert a4.clear_work_dir(w) == ['.nfs000123'] and w.exists() and not (w / 'x.npz').exists()
    (w / '.nfs000123').unlink()
    (w / 'y.npz').write_bytes(b'')
    assert a4.clear_work_dir(w) == [] and not w.exists()
