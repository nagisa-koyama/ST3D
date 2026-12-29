"""Item 176's corrections, matching and readings (experiments_md 20261003_05 §5 item 176). CPU only, no data files."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'tools' / 'analysis')); sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
import item175_car_selection as m175  # noqa: E402
import item176_pl_errors as m  # noqa: E402
from test_item175_car_selection import anno  # noqa: E402

GB = np.array([[10.0, 0, 0, 4.0, 2.0, 1.5, 0.0], [30.0, 5, 0, 4.0, 2.0, 1.5, 0.0], [50.0, -5, 0, 4.0, 2.0, 1.5, 0.0], [20.0, 15, 0, 4.0, 2.0, 1.5, 0.0]])
# 0 fits car 0; 1 is 1.5 m off car 1 along its length and too long; 2 is far from every car; car 2 has no box; car 3 is a Van
DB = np.array([[10.0, 0, 0, 4.0, 2.0, 1.5, 0.0], [31.5, 5, 0.2, 5.0, 2.2, 1.7, np.pi], [70.0, 20, 0, 4.0, 2.0, 1.5, 0.0], [20.0, 15, 0, 4.0, 2.0, 1.5, 0.0]])


def frame():
    import kitti_eval_cpu
    off = kitti_eval_cpu.load_official_eval()
    g, d = anno(GB, ['Car', 'Car', 'Car', 'Van']), anno(DB, ['Car'] * 4, [0.9, 0.8, 0.7, 0.6])
    iou = m.car_iou(m175.bev_iou(DB, GB), g['name'], d['name'])
    return off, (g, d, GB, DB, np.array([100, 5, 1, 9]), np.array([100, 5, 0, 9]), iou)


def pair_iou(d, k, gb):
    """BEV IoU of detection k (camera format) with a LiDAR box."""
    b = np.array([[d['location'][k][2], -d['location'][k][0], 0, d['dimensions'][k][0], d['dimensions'][k][2], 1.5, -d['rotation_y'][k] - np.pi / 2]])
    return m175.bev_iou(b, gb[None])[0, 0]


def test_car_iou_keeps_cars_and_ignored_vans_of_car_detections_only():
    x = m.car_iou(np.full((2, 3), 0.5), ['Car', 'Truck', 'Van', 'DontCare'], ['Car', 'Pedestrian'])
    assert x.tolist() == [[0.5, 0, 0.5], [0, 0, 0]]
    assert m.car_iou(np.zeros((0, 3)), ['Car'] * 3, []).shape == (0, 3)


def test_each_correction_changes_its_own_part_and_leaves_the_input():
    _, v = frame()
    before = {k: np.copy(x) for k, x in v[1].items()}
    g, d = m.fix('box', v)
    assert pair_iou(d, 1, GB[1]) > 0.999 and pair_iou(d, 0, GB[0]) > 0.999
    assert np.allclose(d['location'][2], v[1]['location'][2]), 'a detection away from every car keeps its box'
    assert abs(np.cos(d['rotation_y'][1] - v[1]['rotation_y'][1]) - 1) < 1e-9, 'the direction along the axis stays'
    _, s = m.fix('size', v)
    assert np.allclose(s['dimensions'][1], [4.0, 1.5, 2.0]) and abs(s['location'][1][2] - 31.5) < 1e-9
    _, c = m.fix('centre', v)
    assert np.allclose(c['dimensions'][1], [5.0, 1.7, 2.2]) and abs(c['location'][1][2] - 30.0) < 1e-9
    assert all(np.array_equal(before[k], v[1][k]) for k in before)


def test_fp_drops_boxes_away_from_every_car_and_keeps_those_on_an_ignored_car():
    _, v = frame()
    g, d = m.fix('fp', v)
    assert d['score'].tolist() == [0.9, 0.8, 0.6] and list(g['name']) == ['Car', 'Car', 'Car', 'Van']


def test_miss_ignores_only_cars_without_any_box():
    _, v = frame()
    g, d = m.fix('miss', v)
    assert list(g['name']) == ['Car', 'Car', 'Van', 'Van'] and len(d['score']) == 4


def test_scores_after_the_corrections_follow_the_official_evaluator():
    """Two thirds of the cars are lost as they stand (one misplaced, one without a box); each correction gives its car back."""
    off, v = frame()
    m175._G['official'] = off
    n = 50
    ap = {k: m175.ap_of(*zip(*[m.fix(k, v)] * n))['bev07'] for k in ('none', 'box', 'fp', 'miss')}
    assert ap['none'] < ap['box'] and ap['none'] <= ap['fp'] and ap['none'] < ap['miss']
    assert 30 < ap['none'] < 36 and 60 < ap['box'] < 68 and 46 < ap['miss'] < 52, ap


def test_greedy_prefers_counted_cars_and_ignores_the_rest():
    iou = np.array([[0.75, 0.9, 0.0], [0.8, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0]])
    got, tp, counted = m.greedy(iou, [0.9, 0.8, 0.7, 0.6, 0.5], np.array([0, 1, 0]), np.array([0, 0, 0, 0, 1]))
    assert got.tolist() == [0.9, -1, -1], 'the counted car is taken before the ignored one of higher IoU'
    assert tp.tolist() == [True, False, False, False, False]
    assert counted.tolist() == [True, True, False, True, False], 'on the ignored car and too small: neither right nor wrong'


def test_iou_states_and_found_cars():
    assert m.iou_state([0.71, 0.7, 0.6, 0.5, 0.2, 0.05, 0.0]).tolist() == [0, 0, 1, 1, 2, 3, 3]
    A = dict(got=np.array([0.9, 0.2, -1, -1, 0.8]), best=np.array([0.9, 0.8, 0.6, 0.0, 0.9]), score=np.array([0.9, 0.8, 0.5, 0.2]), tp=np.array([True, True, False, True]))
    B = dict(got=np.array([0.9, 0.8, 0.7, 0.6, -1]), best=np.array([0.9, 0.8, 0.8, 0.8, 0.3]), score=np.array([0.9, 0.8, 0.7, 0.6]), tp=np.ones(4, bool))
    x = m.found_lost(A, B, p=0.8)
    assert x['tau'] == (0.8, 0.6) and x['new'] == 3 and x['lost'] == 1
    assert np.allclose(x['state'], [1 / 3, 1 / 3, 0, 1 / 3]) and np.allclose(x['lost_state'], [0, 0, 1, 0])


def test_main_part_needs_half_of_the_gain_at_every_seed():
    assert m.main_part([4.0, 3.0], [2.0, 1.0]) and not m.main_part([4.0, 3.0], [2.0, 1.6]) and not m.main_part([4.0, -1.0], [0.0, -3.0])


def test_rank_correlation():
    assert abs(m.rank_corr([3, 2, 1], [30, 20, 10]) - 1) < 1e-9 and abs(m.rank_corr([3, 2, 1], [1, 2, 3]) + 1) < 1e-9
    assert abs(m.rank_corr([1, 2, 3, 4], [1, 3, 2, 4]) - 0.8) < 1e-9


def test_label_counts():
    ps = np.zeros((3, 9)); ps[:, 3:6] = [[4.4, 2, 1.5], [4, 2, 1.5], [4, 2, 1.5]]; ps[:, 8] = [0.9, 0.8, 0.7]
    gt = GB[:2]
    c = m.label_counts(ps, gt, np.array([[0.9, 0], [0.6, 0], [0, 0.05]]))
    assert (c['pos'], c['gt'], c['tp0.7'], c['rec0.7'], c['tp0.5'], c['far']) == (3, 2, 1, 1, 1, 1)
    assert np.allclose(c['ratio'], [[1.1, 1, 1], [1, 1, 1]])
    assert m.label_counts(ps[:0], gt, np.zeros((0, 2)))['gt'] == 2 and m.label_counts(ps, gt[:0], np.zeros((3, 0)))['far'] == 3


def test_rows_and_order():
    assert set(m.GAIN_ORDER) == set(m.PAIRS) and all(set(p['rows']) == set(m.ROWS) for p in m.PAIRS.values())
    assert all(Path(r[1]).name == 'result.pkl' for p in m.PAIRS.values() for r in p['rows'].values())


def test_the_nuscenes_conversion_runs_on_a_node_without_cuda():
    """45002-45005 died in the import of the evaluator's CUDA kernel. A fresh process, since another test may have replaced the kernel already."""
    import subprocess
    code = """
import sys; sys.path[:0] = [%r, %r]
import _init_path, numpy as np, item176_pl_errors as m
class Ds:
    infos = [dict(gt_names=np.array(['car']))]
    def kitti_eval(self, det, gt, names):
        from pcdet.datasets.kitti.kitti_object_eval_python import eval as e
        return e.get_official_eval_result(gt_annos=gt, dt_annos=det, current_classes=names)
g, d = m.to_kitti('L2N', dict(ds=Ds(), classes=['Car']), [dict(name=np.array(['Car']))])
assert list(g[0]['gt_names']) == ['car'] and list(d[0]['name']) == ['Car']
print('converted')
""" % (str(ROOT / 'tools'), str(ROOT / 'tools' / 'analysis'))
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert r.returncode == 0 and 'converted' in r.stdout, r.stderr[-800:]
