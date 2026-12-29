"""Item 175's selections (experiments_md 20261003_05 §5 item 175). CPU only, no data files."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import _init_path  # noqa: F401,E402
import item175_car_selection as m  # noqa: E402


def anno(boxes, names, scores=None, heights=50.0):
    n = len(boxes)
    a = dict(name=np.array(names), bbox=np.tile([0.0, 0.0, 50.0, heights], (n, 1)), occluded=np.zeros(n), truncated=np.zeros(n),
             alpha=np.full(n, -10.0), location=np.stack([-boxes[:, 1], -boxes[:, 2] + boxes[:, 5] / 2, boxes[:, 0]], 1),
             dimensions=boxes[:, [3, 5, 4]], rotation_y=-boxes[:, 6] - np.pi / 2)
    if scores is not None:
        a['score'] = np.array(scores, float)
    return a


def test_count_points_rotated_box():
    box = np.array([[10.0, 5.0, 0.0, 4.0, 2.0, 1.5, np.pi / 2]])          # long side along y
    xyz = np.array([[10.0, 6.9, 0.0], [11.9, 5.0, 0.0], [10.9, 5.0, 0.7], [10.0, 5.0, 0.8]])
    assert m.count_points(xyz, box).tolist() == [2]
    assert m.count_points(np.zeros((0, 3)), box).tolist() == [0] and len(m.count_points(xyz, box[:0])) == 0


def test_a_detection_inherits_the_value_of_the_car_it_overlaps():
    iou = np.array([[0.6, 0.0], [0.4, 0.1], [0.0, 0.0]])
    assert m.inherit([3, 3, 3], [100, 7], iou).tolist() == [100, 3, 3]
    assert m.inherit([3], [], np.zeros((1, 0))).tolist() == [3]


def test_restrict_ignores_gt_drops_detections_and_leaves_dontcare():
    gt = dict(name=np.array(['Car', 'Car', 'Van', 'DontCare']), bbox=np.zeros((4, 4)))
    dt = dict(name=np.array(['Car', 'Car']), score=np.array([0.9, 0.2]), frame_id='x')
    g, d = m.restrict(gt, dt, [True, False, True], [False, True])
    assert list(g['name']) == ['Car', 'Van', 'Van', 'DontCare'] and list(d['score']) == [0.2]
    assert list(gt['name'])[1] == 'Car' and len(dt['name']) == 2, 'the inputs stay as they were'


def test_all_selection_counts_what_moderate_ignores_and_view25_uses_the_image_rule():
    import kitti_eval_cpu
    off = kitti_eval_cpu.load_official_eval()
    b = np.array([[10.0, 0, 0, 4, 2, 1.6, 0], [20.0, 0, 0, 4, 2, 1.6, 0], [60.0, 0, 0, 4, 2, 1.6, 0], [0.0, 20, 0, 4, 2, 1.6, 0]])
    g = anno(b, ['Car'] * 4); g['occluded'] = np.array([0, 3, 0, 0.0]); g['bbox'][2, 3] = 19.0
    d = anno(b, ['Car'] * 4, [0.9] * 4)
    v = (g, d, b, b, np.array([500, 5, 0, 20]), np.array([500, 5, 0, 20]), np.eye(4))
    n = lambda name: off.clean_data(*m.selection('kitti', name, v), 0, 1)[0]  # noqa: E731
    assert n('metric') == 2 and n('all') == 4
    assert n('view25') == 2, 'the car at 60 m is 19 px high and the one at the side is out of view'
    assert abs(m.image_height(b)[2] - 721.5377 * 1.6 / 60) < 1e-6
    assert n('p4') == 1 and n('p1') == 0, 'bins hold the metric\'s cars only: the occluded one stays ignored'
    assert n('r1') == 1 and n('r2') == 1 and n('r4') == 0


def test_bins_partition_the_metric_cars():
    pts = np.array([0, 1, 9, 10, 49, 50, 199, 200, 999, 1000])
    k = [np.sum((pts >= lo) & (pts < hi)) for lo, hi in zip(m.P_EDGES[:-1], m.P_EDGES[1:])]
    assert k == [1, 2, 2, 2, 2, 1] and sum(k) == len(pts)


def test_parse_reads_the_moderate_column():
    t = 'Car AP_R40@0.70, 0.70, 0.70:\nbbox AP:1, 2, 3\nbev  AP:4.5, 5.5, 6\n3d   AP:7, 8, 9\nCar AP_R40@0.70, 0.50, 0.50:\nbbox AP:1, 2, 3\nbev  AP:14, 15, 16\n3d   AP:17, 18, 19\n'
    assert m.parse(t) == {'bev07': 5.5, '3d07': 8.0, 'bev05': 15.0, '3d05': 18.0}


def test_edit_boxes_matches_a_box_converted_from_scratch():
    """The incremental edit in the camera frame equals the conversion of the edited LiDAR box; an untouched part stays."""
    db = np.array([[10.0, 3.0, -0.8, 4.8, 2.1, 1.8, 0.1], [30.0, -5.0, -0.9, 4.6, 2.0, 1.7, 3.0], [50.0, 0, 0, 4, 2, 1.5, 0]])
    gb = np.array([[10.2, 3.1, -0.9, 4.0, 1.7, 1.5, 0.12], [30.1, -5.1, -1.0, 4.1, 1.6, 1.5, 0.05]])
    iou = np.array([[0.7, 0.0], [0.0, 0.6], [0.0, 0.0]])
    d = anno(db, ['Car'] * 3, [0.9, 0.8, 0.7])
    for how, cols in (('gtsize', [3, 4, 5]), ('gtcentre', [0, 1, 2]), ('gtyaw', [6])):
        want = db.copy(); want[np.ix_([0, 1], cols)] = gb[:, cols]
        if how == 'gtyaw':
            want[1, 6] = 0.05 + np.pi                       # the detection faced the other way
        got, ref = m.edit_boxes(d, db, gb, iou, how), anno(want, ['Car'] * 3, [0.9, 0.8, 0.7])
        for k in ('location', 'dimensions', 'rotation_y'):
            assert np.allclose(got[k], ref[k]), (how, k)
    r = [1.1, 1.2, 1.05]
    want = db.copy(); want[:, 3:6] /= r
    got, ref = m.edit_boxes(d, db, gb, iou, 'scaled', r), anno(want, ['Car'] * 3, [0.9, 0.8, 0.7])
    assert all(np.allclose(got[k], ref[k]) for k in ('location', 'dimensions', 'rotation_y'))
    assert np.allclose(d['dimensions'], db[:, [3, 5, 4]]), 'the input stays as it was'


def test_registry_rows_find_the_save_line_of_their_own_value():
    import item175_kitti_all as k
    block = lambda b: ['Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:1, 2, 3', 'bev  AP:9, %.4f, 8' % b, '3d   AP:1, 2, 3']  # noqa: E731
    log = block(70.1) + ['Result is save to /storage/wandb/run-a/epoch_19/val'] + block(71.5) + ['x', 'Result is save to /storage/wandb/run-a/epoch_20/val']
    assert k.match(log, 71.5) == ['/home/koyama/data/wandb/run-a/epoch_20/val'] and k.match(log, 60.0) == []
    assert sorted(['/a/epoch_152/val', '/a/epoch_9/val', '/a/epoch_151/val'], key=k.last_epoch)[-1] == '/a/epoch_152/val'


def test_fine_parts_leave_the_ap_unchanged():
    import kitti_eval_cpu
    off = kitti_eval_cpu.load_official_eval()
    rng = np.random.RandomState(0)

    def anno(loc, det):
        n = len(loc)
        a = dict(name=np.array(['Car'] * n), truncated=np.zeros(n), occluded=np.zeros(n, int), alpha=np.zeros(n), bbox=np.tile([0., 0., 50., 50.], (n, 1)),
                 dimensions=np.tile([4.5, 1.6, 1.9], (n, 1)), location=loc, rotation_y=np.zeros(n))
        return dict(a, score=rng.rand(n)) if det else a
    gts, dts = [], []
    for _ in range(205):
        loc = np.c_[np.arange(6) * 8.0, np.zeros(6), rng.rand(6) * 40]
        gts.append(anno(loc, False))
        dts.append(anno(np.r_[loc + rng.normal(0, 0.25, loc.shape), loc[:2] + 4], True))
    before, _ = off.get_official_eval_result(gts, dts, ['Car'])
    m.fine_parts(off, len(gts))
    assert off.eval_class.__defaults__[-1] == 102
    after, _ = off.get_official_eval_result(gts, dts, ['Car'])
    assert before == after and 5 < m.parse(after)['bev07'] < 95
