"""Item 188: `move` and `keep` act on the same objects and differ only in moving or leaving out; no label is read to build them."""
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import _init_path  # noqa: F401,E402
import analysis.item188_teacher_input_standing_only as M  # noqa: E402
from test_item187_teacher_input_labelfree import CAR, scene  # noqa: E402

BODY = np.array([[-1.5, 0.5, 0.3], [1.0, -0.8, 0.5], [0.2, 0.1, 0.6]])


def put(x, y=0.0):
    return np.c_[BODY + [x, y, 1.0], np.zeros(3)].astype(np.float32)


class DS:
    """Seven frames of a standing sensor: a car driving 7 m per 0.5 s, a standing car, a wall point."""
    def __init__(self):
        self.infos = {o: dict(pose=np.eye(4), frame_id='f%d' % o, point_cloud=dict(lidar_sequence='s', sample_idx=50 + o), annos=dict(obj_ids=['a', 'b'], name=['Vehicle', 'Vehicle'])) for o in (0,) + M.OFFSETS}
        self._sweep_infos = list(self.infos.values()); self._frame_index = {('s', i['point_cloud']['sample_idx']): k for k, i in enumerate(self._sweep_infos)}

    def get_lidar(self, seq, k, n=None):
        o = k - 50; r = np.repeat(np.arange(0.5, 70, 0.5), 2); far = np.c_[0 * r, -r, 0 * r, 0 * r]                     # something in every range bin: a bin is filled up to q times its own points
        return np.concatenate([put(20 + 1.4 * o), put(30, 6), [[40, 9, 1, 0]], far]).astype(np.float32)

    def _tracked_boxes(self, info, S):
        o = info['point_cloud']['sample_idx'] - 50; return {'a': np.array(CAR(20 + 1.4 * o)), 'b': np.array(CAR(30, 6))}


def clouds(missed=()):
    """The detector sees both cars everywhere but in the frames of `missed`, where the driving one is found below the cut alone."""
    c = object.__new__(M.Clouds); c.ds = DS(); c.q, c.c, c.shift, c.pcr = np.full(72, 20.0), 1.0, [0.0] * 3, [-75.2, -75.2, -2, 75.2, 75.2, 4]; c.det, c.all_det, c.stay = {}, {}, {}
    for o, i in c.ds.infos.items():
        b = np.array([CAR(20 + 1.4 * o), CAR(30, 6)]); c.all_det[i['frame_id']] = (b, np.zeros(2, int)); c.det[i['frame_id']] = (b[1:], np.zeros(1, int)) if o in missed else (b, np.zeros(2, int))
    return c


def trail(p, x=20.0):
    """Points of the driving car away from its present box."""
    return int(((np.abs(p[:, 1]) < 1.5) & (np.abs(p[:, 0] - x) > 2.5) & (p[:, 2] > 1)).sum())


def at(p, x, y=0.0):
    return int(((np.abs(p[:, 0] - x) < 2.2) & (np.abs(p[:, 1] - y) < 1.2)).sum())


def test_offsets_are_item_186_s_and_every_step_has_detections():
    assert sorted(M.OFFSETS) == [-15, -10, -5, 5, 10, 15] and all(o % 5 == 0 for o in M.OFFSETS) and M.C == 0.8


def test_arms():
    c = clouds(); v = c.build(c.ds.infos[0]); assert set(v) == set(M.ARMS)
    assert trail(v['ego']) == 18 and all(trail(v[a]) == 0 for a in M.ARMS if a != 'ego')
    assert at(v['move'], 20) == at(v['move-true'], 20) == 21 and at(v['keep'], 20) == at(v['keep-true'], 20) == at(v['S'], 20) == 3          # moved on, or the present points alone
    assert all(at(v[a], 30, 6) == 21 for a in M.ARMS[1:]) and all((np.abs(v[a][:, 0] - 40) < 0.1).sum() == 7 for a in M.ARMS[1:])             # what stands is accumulated


def test_a_missed_detection_leaves_a_trail_and_a_weak_one_does_not():
    """A step without a detection is bridged while a later one on that side has it; a car missed on the whole side keeps its trail in `move`, and `keep` sees the weak boxes."""
    c = clouds(missed=(5, 10, 15)); v = c.build(c.ds.infos[0]); assert trail(v['move']) == 9 and trail(v['keep']) == 0


def test_an_object_without_a_present_label_is_left_out():
    then = {'a': np.array(CAR(5)), 'b': np.array(CAR(30, 6)), 'p': np.array([10, 0, 1, 0.8, 0.8, 1.8, 0])}; now = {'b': np.array(CAR(30.5, 6)), 'p': np.array([10.6, 0, 1, 0.8, 0.8, 1.8, 0])}
    assert [b[0] for b in M.not_here_now(then, now, {})] == [5] and [b[0] for b in M.not_here_now(then, now, {'p': 0.5})] == [5, 10]


def test_the_cut_is_restored(monkeypatch):
    seen = []
    monkeypatch.setattr(M.A.Clouds, '__init__', lambda self, ds, idx, q, seed, c: (seen.append(M.A.CUT[seed]), setattr(self, 'det', M.A.CUT[seed]))[0])
    c = M.Clouds(None, [], None, 667); assert seen == [(0.0, 0.0, 0.0), (0.17, 0.36, 0.33)] and c.all_det == (0.0, 0.0, 0.0) and c.det == (0.17, 0.36, 0.33) == M.A.CUT[667]


def test_no_label_reaches_the_arms_without_labels():
    src = ''.join(inspect.getsource(f) for f in (M.Clouds.boxes, M.Clouds.without_labels, M.Clouds.clouds_around, M.leave_out, M.A.cloud, M.A.neighbours, M.A.partners, M.A.tracks, M.A.boxes_at, M.A.handle, M.A.stands)); assert 'annos' not in src and '_tracked_boxes' not in src
    c = clouds(); c.ds._tracked_boxes = None; c.without_labels(c.ds.infos[0], c.clouds_around(c.ds.infos[0])[1])


def test_a_moving_object_is_there_by_the_present_cloud_alone_and_whole():
    """At one recorded cloud's density per range bin the draw would leave 1/7 of a moving car's points; in the keep arms all its recorded points stay, and every arm holds as many points per bin."""
    c = clouds(); c.q = np.full(72, 1.0); v = c.build(c.ds.infos[0]); assert at(v['keep'], 20) == at(v['keep-true'], 20) == at(v['S'], 20) == 3
    n = {a: np.bincount((np.hypot(p[:, 0], p[:, 1]) / 1.5).astype(int), minlength=72) for a, p in v.items()}; assert all(np.array_equal(n[a], n['S']) for a in M.ARMS), n
    rng = np.random.default_rng(0); draw = lambda k: np.c_[rng.uniform(-50, 50, (k, 2)), rng.uniform(0, 1, k), np.zeros(k)].astype(np.float32); one, acc = draw(5000), [draw(5000) for _ in range(6)]  # noqa: E731
    r, box = np.linspace(3, 1, 72), ([0.0] * 3, [-75.2, -75.2, -2, 75.2, 75.2, 4]); count = lambda p: np.bincount((np.hypot(p[:, 0], p[:, 1]) / 1.5).astype(int), minlength=72)  # noqa: E731
    a, b = M.A.thin(one, acc, r, *box, 5), M.thin_around(one, np.zeros(5000, bool), acc, r, *box, 5); stay = one[:, 0] > 20; d = M.thin_around(one, stay, acc, r, *box, 5)
    assert np.array_equal(count(a), count(b)) and np.array_equal(count(a), count(d)); rows = {tuple(x) for x in d}; assert all(tuple(x) in rows for x in one[stay]) and not all(tuple(x) in rows for x in one[~stay])


def test_a_car_seen_only_now_keeps_its_points():
    c = clouds(); none = (np.zeros((0, 7)), np.zeros(0, int)); c.all_det = {f: (v if f == 'f0' else none) for f, v in c.all_det.items()}
    _, now, alone = c.boxes(c.ds.infos[0], c.all_det); assert len(now) == 2 and alone.all()
