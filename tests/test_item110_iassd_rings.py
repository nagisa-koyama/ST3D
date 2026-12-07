"""Item 110's band view, gate and reading words (experiments_md 20261003_05 §5 item 110). CPU only, no data files.

The band tests fail on the bugs that would move a box between bands: a band taken as (lo, hi] instead of [lo, hi), the range
taken in 3D instead of x-y, an origin offset (SHIFT_COOR or Waymo's TOP position) added to the boxes, or a Lyft box array
other than the one the dataset's own kitti conversion uses.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item110_iassd_rings as m  # noqa: E402


def lyft_gt(xyz, names):
    boxes = np.array([[x, y, z, 4.5, 1.9, 1.7, 0.0] for x, y, z in xyz], dtype=np.float64).reshape(-1, 7)
    return {'gt_boxes': boxes, 'gt_names': np.array(names), 'lidar_path': 'lidar/host-a011_lidar1_000.bin', 'token': 't'}


def lyft_det(xyz, scores):
    boxes = np.array([[x, y, z, 4.5, 1.9, 1.7, 0.0] for x, y, z in xyz], dtype=np.float64).reshape(-1, 7)
    return {'name': np.array(['Car'] * len(xyz)), 'score': np.array(scores, dtype=np.float64), 'boxes_lidar': boxes,
            'pred_labels': np.ones(len(xyz), dtype=np.int64), 'frame_id': 'host-a011_lidar1_000'}


def names_in_band(xyz, lo, hi):
    import item50_waymo_rings as m50
    det, gt, dxy, gxy = m.lyft_view([lyft_det([], [])], [lyft_gt(xyz, ['car'] * len(xyz))])
    _, g = m50.ring_filter(det[0], gt[0], dxy[0], gxy[0], lo, hi)
    return list(g['name'])


def test_bands_are_the_earlier_items_bands():
    import item38_kitti_rings as m38
    import item50_waymo_rings as m50
    assert m.BANDS['kitti'] == m38.RINGS
    assert m.BANDS['waymo'] == m50.RINGS == m.BANDS['lyft40']
    for bands in m.BANDS.values():
        assert bands[0][0] == 0.0 and all(a[1] == b[0] for a, b in zip(bands, bands[1:]))
    assert m.NEAR == (0, 1, 2) and m.FAR == (3, 4)


def test_a_box_on_a_band_edge_goes_to_the_upper_band():
    xyz = [(10.0, 0.0, 0.0), (9.999, 0.0, 0.0)]
    assert names_in_band(xyz, 0.0, 10.0) == ['Van', 'Car']
    assert names_in_band(xyz, 10.0, 20.0) == ['Car', 'Van']


def test_range_is_xy_not_3d_and_a_z_shift_moves_nothing():
    # 9.9 m in x-y, 10.34 m in 3D: x-y range puts it below 10 m; SHIFT_COOR is z-only on all three targets.
    for z in (3.0, 3.0 + 1.87):
        assert names_in_band([(9.9, 0.0, z)], 0.0, 10.0) == ['Car']
    assert names_in_band([(6.0, 8.0, 0.0)], 10.0, 20.0) == ['Car']   # hypot = 10.0 exactly


def test_no_origin_offset_is_added():
    # Waymo's TOP lidar is 1.43 m ahead of the vehicle-frame origin; items 50 / 75b / 101 measure from the frame origin.
    import item50_waymo_rings as m50
    gt = {'name': np.array(['Vehicle']), 'gt_boxes_lidar': np.array([[10.5, 0.0, 1.0, 4.5, 1.9, 1.7, 0.0]]),
          'difficulty': np.zeros(1), 'num_points_in_gt': np.ones(1)}
    det = {'name': np.array(['Car']), 'score': np.array([0.9]), 'boxes_lidar': np.array([[10.5, 0.0, 1.0, 4.5, 1.9, 1.7, 0.0]]),
           'frame_id': 'f'}
    d, g, dxy, gxy = m50.kitti_view([det], [gt])
    assert np.allclose(gxy[0], [[10.5, 0.0]]) and np.allclose(dxy[0], [[10.5, 0.0]])
    _, gb = m50.ring_filter(d[0], g[0], dxy[0], gxy[0], 10.0, 20.0)
    assert list(gb['name']) == ['Car']
    d2, g2, dxy2, gxy2 = m.lyft_view([lyft_det([(10.5, 0.0, 0.0)], [0.9])], [lyft_gt([(10.5, 0.0, 0.0)], ['car'])])
    assert np.allclose(gxy2[0], [[10.5, 0.0]]) and np.allclose(dxy2[0], [[10.5, 0.0]])


def test_lyft_view_is_the_datasets_own_conversion():
    assert m.LYFT_MAP == m.lyft_map_in_dataset_source()
    gt = lyft_gt([(5, 0, 0), (0, 15, 0), (25, 0, 0), (0, 35, 0)], ['car', 'pedestrian', 'truck', 'bus'])
    det, g, dxy, gxy = m.lyft_view([lyft_det([(5, 0.1, 0)], [0.8])], [gt])
    assert list(g[0]['name'][:3]) == ['Car', 'Pedestrian', 'Truck'] and g[0]['name'][3].startswith('Person_sit')  # in place, as the dataset's
    assert np.allclose(gxy[0], gt['gt_boxes'][:, :2]) and np.allclose(dxy[0], [[5, 0.1]])
    assert g[0]['bbox'].shape == (4, 4) and np.all(g[0]['bbox'][:, 3] == 50)   # the "all objects" regime
    assert m.lyft_frame_id(gt) == 'host-a011_lidar1_000' == det[0]['frame_id']
    assert list(gt['gt_names']) == ['car', 'pedestrian', 'truck', 'bus']        # inputs untouched


def test_box_key_follows_the_conversions_order():
    assert m.box_key({'gt_boxes': 1, 'gt_boxes_lidar': 2}) == 'gt_boxes_lidar'
    assert m.box_key({'gt_boxes': 1, 'boxes_lidar': 2}) == 'boxes_lidar'
    assert m.box_key({'gt_boxes': 1}) == 'gt_boxes'
    with pytest.raises(KeyError):
        m.box_key({})


def test_end_to_end_band_ap_with_the_official_evaluator():
    # 40 frames, each with cars at 5 m (found), 10.0 m (found) and 15 m (missed). [lo, hi): 0-10 holds 40 GT, all found
    # -> 97.5 (the evaluator's R40 threshold walk keeps 40 of 41 points with 40 true positives); 10-20 holds 80, half found
    # -> 50. A (lo, hi] bug gives 80 GT all found and 40 GT none found; a 3D range or an origin offset moves the 10.0-m car.
    import item50_waymo_rings as m50
    import kitti_eval_cpu
    official = kitti_eval_cpu.load_official_eval()
    n = 40
    gt = [lyft_gt([(5, 0, 0), (0, 10.0, 0), (15, 3, 0)], ['car', 'car', 'car']) for _ in range(n)]
    det = [lyft_det([(5, 0, 0), (0, 10.0, 0)], [0.9 - 0.01 * k, 0.5 - 0.01 * k]) for k in range(n)]
    d, g, dxy, gxy = m.lyft_view(det, gt)
    aps = []
    for lo, hi in [(0.0, 10.0), (10.0, 20.0)]:
        dts, gts = zip(*[m50.ring_filter(a, b, x, y, lo, hi) for a, b, x, y in zip(d, g, dxy, gxy)])
        n_gt = int(sum(official.clean_data(b, a, 0, 1)[0] for b, a in zip(gts, dts)))
        _, ap = official.get_official_eval_result(list(gts), list(dts), ['Car'])
        aps.append((n_gt, round(float(ap['Car_bev/moderate_R40']), 1)))
    assert aps == [(40, 97.5), (80, 50.0)]


LOG = """wandb: Run data is saved locally in /x/run-20261207_000000-aaaaaaaa
Car AP_R40@0.70, 0.70, 0.70:
bbox AP:1.0000, 2.0000, 3.0000
bev  AP:11.0000, 12.0000, 13.0000
3d   AP:21.0000, 22.0000, 23.0000
[2026-12-07  eval_utils.py 195  INFO]  Result is save to /storage/wandb/run-x/files/eval/eval_with_train/epoch_15/val
Car AP_R40@0.70, 0.70, 0.70:
bbox AP:1.0000, 2.0000, 3.0000
bev  AP:31.0000, 32.0000, 33.0000
3d   AP:41.0000, 42.0000, 43.0000
[2026-12-07  eval_utils.py 195  INFO]  Result is save to /storage/wandb/run-x/files/eval/eval_with_train/epoch_152/val
[2026-12-07  test.py 302  INFO]  eval_tag         i98_K_O_x4_s666_1_r2
Car AP_R40@0.70, 0.70, 0.70:
bbox AP:1.0000, 2.0000, 3.0000
bev  AP:51.0000, 52.0000, 53.0000
3d   AP:61.0000, 62.0000, 63.0000
[2026-12-07  eval_utils.py 195  INFO]  Result is save to /home/out/epoch_152/val/i98_K_O_x4_s666_1_r2
[2026-12-07  eval_utils.py 195  INFO]  Result is save to /home/out/epoch_152/val/dup_r2
[2026-12-07  eval_utils.py 195  INFO]  Result is save to /home/out/other/dup_r2
""".split('\n')


def test_each_save_line_takes_its_own_block_and_the_moderate_column():
    res, bev, d3 = m.find_scoring(LOG, '/eval_with_train/epoch_152/val')
    assert res == '/home/koyama/data/wandb/run-x/files/eval/eval_with_train/epoch_152/val' and (bev, d3) == (32.0, 42.0)
    res, bev, d3 = m.find_scoring(LOG, '/eval_with_train/epoch_15/val')        # epoch 15 is not epoch 152
    assert (bev, d3) == (12.0, 22.0)
    res, bev, d3 = m.find_scoring(LOG, '/i98_K_O_x4_s666_1_r2')
    assert res == '/home/out/epoch_152/val/i98_K_O_x4_s666_1_r2' and (bev, d3) == (52.0, 62.0)
    with pytest.raises(LookupError):
        m.find_scoring(LOG, '/dup_r2')                                          # two matches
    with pytest.raises(LookupError):
        m.find_scoring(LOG, '/epoch_7/val')                                     # none


def test_gate():
    assert m.gate_row([(64.49, 64.4877), (64.42, 64.4109)]) == 'pass'
    assert m.gate_row([(80.3301, 80.3301)]) == 'pass'
    assert m.gate_row([(80.36, 80.33)]) == 'fail'                               # one scoring: 0.02 only
    assert m.gate_row([(79.52, 79.467), (79.64, 79.6982)]) == 'pass (fallback)' # misses 0.02, inside the span
    assert m.gate_row([(79.80, 79.467), (79.80, 79.6982)]) == 'fail'            # mean 79.80 > 79.7482
    assert m.gate_row([(79.30, 79.467), (79.99, 79.6982)]) == 'fail'            # mean inside, but a scoring is 0.29 off


def words(L, P):
    s, r = m.term(L, P)
    return m.classify(s, r), m.h1_verdict(s, r)


def test_words_and_h1_verdict():
    assert words([90, 85, 70, 50, 30], [89, 84, 69, 42, 24]) == ('far', 'supports H1')
    assert words([90, 85, 70, 50, 30], [89, 84, 67.0, 42, 24]) == ('whole range', 'against H1 (from 10 m on, as SA layer 1\'s 0.2-m scale would give)')
    assert words([90, 85, 70, 50, 30], [89, 84, 67.01, 42, 24]) == ('far', 'supports H1')   # 2.99 < 3 at 20-30 m
    assert words([90, 85, 70, 50, 30], [85, 84, 69, 42, 24])[1] == 'against H1'             # 0-10 m holds it
    assert words([90, 85, 70, 50, 30], [89, 84, 69, 49, 29]) == ('none', 'no far term')
    assert words([90, 85, 70, 50, 30], [80, 75, 60, 49.5, 29.5]) == ('near', 'against H1')
    assert words([90, 85, 70, 50, 30], [80, 75, 60, 40, 20]) == ('whole range', 'against H1')
    assert words([90, 85, 70, 50, 30], [93, 84, 69, 42, 24]) == ('far', 'supports H1')    # a negative near band is not a cost


def test_rows_table():
    ia = [r for r in m.ROWS if r[1] == 'iassd']
    cp = [r for r in m.ROWS if r[1] == 'centerpoint']
    assert len(ia) == 24 and len(cp) == 12
    jobs = {(t, row): j for t, d, row, j, *_ in ia}
    assert jobs == {('waymo', 'O'): 38380, ('waymo', 'P'): 38482, ('waymo', 'L'): 38486, ('waymo', 'C1'): 38483,
                    ('kitti', 'O'): 38484, ('kitti', 'P'): 38538, ('kitti', 'L'): 38541, ('kitti', 'C1'): 38544,
                    ('lyft40', 'O'): 38489, ('lyft40', 'P'): 38545, ('lyft40', 'L'): 38546, ('lyft40', 'C1'): 38547}
    cj = {(t, row): j for t, d, row, j, *_ in cp}
    assert cj == {('waymo', 'O'): 31624, ('waymo', 'P'): 27807, ('waymo', 'L'): 31823, ('waymo', 'C1'): 27850,
                  ('kitti', 'O'): 26843, ('kitti', 'P'): 32283, ('kitti', 'L'): 32289, ('kitti', 'C1'): 31414,
                  ('lyft40', 'O'): 31978, ('lyft40', 'P'): 30312, ('lyft40', 'L'): 32273, ('lyft40', 'C1'): 30313}
    for key in {(t, d, row) for t, d, row, *_ in m.ROWS}:
        n = sum(1 for t, d, row, *_ in m.ROWS if (t, d, row) == key)
        assert n == len(m.RECORDED[key]) == (2 if key[1] == 'iassd' else 1)
    assert not any('i109' in r[6] for r in m.ROWS)        # item 109's scorings are never read here
