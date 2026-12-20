"""tools/analysis/item139_lyft64_small_val.py (experiments_md 20261003_05 §5 item 139).

The per-scene AP and the 5-scene subset AP are computed from per-frame step functions instead of re-running the
official evaluator on every subset. These tests pin that shortcut to the official evaluator (CPU IoU kernel) on
synthetic frames built to stress it: tied scores within and across frames, ignored classes (Van, Person_sitting,
Truck), frames without GT or without detections, and detections near several GT boxes.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import _init_path  # noqa: F401,E402
import item139_lyft64_small_val as m  # noqa: E402


@pytest.fixture(scope='module')
def off():
    return m.kitti_eval_cpu.load_official_eval()


def _frames(seed=0, n=16):
    """Lyft-style infos and detections: lidar boxes, GT names in Lyft's vocabulary, model names in KITTI's."""
    rng = np.random.default_rng(seed)
    infos, dets = [], []
    for f in range(n):
        k = 0 if f % 7 == 3 else int(rng.integers(1, 9))
        xy = rng.uniform(-50, 50, (k, 2))
        boxes = np.concatenate([xy, rng.uniform(-1, 1, (k, 1)), rng.uniform(3.8, 5.0, (k, 1)),
                                rng.uniform(1.6, 2.1, (k, 1)), rng.uniform(1.4, 1.8, (k, 1)),
                                rng.uniform(-np.pi, np.pi, (k, 1))], 1)
        names = rng.choice(['car', 'car', 'car', 'truck', 'other_vehicle', 'pedestrian'], k)
        infos.append({'gt_boxes': boxes, 'gt_names': np.array(names, dtype='<U20'), 'lidar_path': 'lidar/x_%d.bin' % f,
                      'token': 't%d' % f})
        if f % 5 == 4:                                   # a frame without detections
            dboxes = np.zeros((0, 7)); dnames = np.array([], dtype='<U10'); scores = np.zeros(0, np.float32)
        else:
            jitter = boxes + np.concatenate([rng.normal(0, 0.25, (k, 2)), np.zeros((k, 3)), rng.normal(0, 0.05, (k, 1)),
                                             rng.normal(0, 0.1, (k, 1))], 1)
            extra = rng.integers(0, 4)
            fp = np.concatenate([rng.uniform(-50, 50, (extra, 2)), np.zeros((extra, 1)), np.full((extra, 1), 4.5),
                                 np.full((extra, 1), 1.9), np.full((extra, 1), 1.6), np.zeros((extra, 1))], 1)
            dboxes = np.concatenate([jitter, fp, jitter[:1]], 0) if k else fp     # a duplicate of the first box
            nd = len(dboxes)
            dnames = rng.choice(['Car', 'Car', 'Car', 'Pedestrian'], nd)
            scores = (np.round(rng.uniform(0.1, 0.9, nd) * 10) / 10).astype(np.float32)   # many ties
        dets.append({'name': dnames, 'score': scores, 'boxes_lidar': dboxes.astype(np.float32),
                     'pred_labels': np.ones(len(dnames), np.int64), 'frame_id': 'x_%d' % f})
    return infos, dets


def test_subset_ap_equals_the_official_evaluator(off):
    infos, dets = _frames()
    gt, dt = m.kitti_format(m.lyft_stub('64'), dets, infos)
    frames = m.frame_tables(off, gt, dt)
    groups = [list(range(i, i + 4)) for i in range(0, 16, 4)]
    scenes = [m.scene_table([frames[i] for i in g]) for g in groups]
    tested = 0
    for r in range(1, 5):
        for c in itertools.combinations(range(4), r):
            idx = [i for j in c for i in groups[j]]
            official = m.official_ap(off, [gt[i] for i in idx], [dt[i] for i in idx])[0]
            mine = m.subset_ap(off, [scenes[j] for j in c])
            assert abs(mine - official) < 1e-9, (c, mine, official)
            tested += 1
    assert tested == 15
    assert 0 < m.official_ap(off, gt, dt)[0] < 100        # the fixture is neither trivial nor empty


def test_the_step_function_is_exact_between_scores(off):
    infos, dets = _frames(seed=3, n=4)
    gt, dt = m.kitti_format(m.lyft_stub('64'), dets, infos)
    frames = m.frame_tables(off, gt, dt)
    gds, dds, igs, ids, dcs, _, _ = off._prepare_data(gt, dt, m.CLASS, m.DIFFICULTY)
    overlaps = off.calculate_iou_partly(dt, gt, m.METRIC, 100)[0]
    for i, (scores, stats, _, _) in enumerate(frames):
        for t in np.linspace(0.0, 1.0, 41):
            ref = off.compute_statistics_jit(overlaps[i], gds[i], dds[i], igs[i], ids[i], dcs[i], m.METRIC,
                                             min_overlap=m.MIN_OVERLAP, thresh=float(t), compute_fp=True)[:3]
            assert tuple(stats[np.searchsorted(scores, t, 'left')]) == tuple(ref), (i, t)


def test_kitti_format_restores_the_evaluator():
    import pcdet.datasets.kitti.kitti_object_eval_python.eval as canon
    before = canon.get_official_eval_result
    infos, dets = _frames(n=2)
    gt, dt = m.kitti_format(m.lyft_stub('64'), dets, infos)
    assert canon.get_official_eval_result is before
    assert set(gt[0]['name']) <= {'Car', 'Truck', 'Pedestrian', 'Person_sitting'}   # Lyft names mapped
    assert 'location' in dt[0] and 'location' in gt[0]


class _SerialPool:
    @staticmethod
    def imap(f, jobs, chunksize=1):
        return map(f, jobs)


def test_gt_stats_bins_and_points(tmp_path):
    pts = np.zeros((7, 5), np.float32)
    pts[:3, :3] = [[10.0, 0.0, 0.0], [10.5, 0.2, 0.1], [9.6, -0.3, -0.2]]   # inside the 10 m car
    pts[3:, :3] = [[30.0, 30.0, 0.0], [0.0, 0.0, 0.0], [70.0, 0.0, 0.0], [5.0, 0.0, 5.0]]
    f = tmp_path / 'host-a101_lidar1_1.bin'
    pts.tofile(f)
    boxes = np.array([[10.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0],
                      [4.99, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0],
                      [5.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0],
                      [70.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0],
                      [69.99, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0],
                      [10.0, 0.0, 0.0, 9.0, 3.0, 3.0, 0.0]])
    names = np.array(['car', 'car', 'car', 'car', 'car', 'truck'])
    infos = [{'gt_boxes': boxes, 'gt_names': names, 'lidar_path': str(f), 'token': 'a'},
             {'gt_boxes': boxes[:1], 'gt_names': names[:1], 'lidar_path': str(f), 'token': 'b'}]
    st = m.gt_stats(infos, {'a': 's1', 'b': 's1'}, _SerialPool(), point_stride=2)
    s = st['s1']
    assert s['frames'] == 2 and s['cars'] == 6 and s['pt_frames'] == 1
    assert s['bins'].tolist() == [1, 1, 2] + [0] * 10 + [1, 1]   # <5, 5-10, 10-15, ..., 65-70, >=70
    assert s['pts'][2].tolist() == [3]                            # frame b is past the stride: not counted
    assert s['pts'][0].tolist() == [0] and s['pts'][14].tolist() == [1] and s['pts'][13].tolist() == [1]


def _scene(rng, frames):
    bins = rng.integers(0, 20, 15)
    return {'frames': frames, 'cars': int(bins.sum()), 'bins': bins, 'pt_frames': frames,
            'pts': [rng.integers(0, 500, b) for b in bins]}


def test_subset_stats_equal_pooling_each_subset():
    rng = np.random.default_rng(1)
    scenes = [_scene(rng, int(rng.integers(100, 130))) for _ in range(7)]
    d = m.subset_stats(scenes, k=5)
    for n, c in enumerate(itertools.combinations(range(7), 5)):
        p = m.pooled([scenes[i] for i in c])
        assert abs(d['S1'][n] - p['S1']) < 1e-12 and abs(d['S2'][n] - p['S2']) < 1e-12 and d['S3'][n] == p['S3']
    assert n + 1 == 21


def test_place_words():
    dist = np.arange(101, dtype=float)
    assert m.place(4.9, dist)['word'] == 'differs (below p5)'
    assert m.place(5.0, dist)['word'] == 'within'
    assert m.place(95.0, dist)['word'] == 'within'
    assert m.place(95.1, dist)['word'] == 'differs (above p95)'
