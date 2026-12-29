"""CPU tests of the frame rule in tools/analysis/fig_example_preceding_car_dump.py on synthetic scenes."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import fig_example_preceding_car_dump as m  # noqa: E402

O = (0.0, 0.0, 0.0)


def car(x, y=0.0, h=0.0, l=4.5):
    return [x, y, -1.0, l, 1.9, 1.6, h]


def rear(box, n=300, seed=0):
    """Points on the rear face of a car heading away, inside the box."""
    r = np.random.default_rng(seed)
    return np.stack([np.full(n, box[0] - box[3] / 2 + 0.05), box[1] + r.uniform(-.9, .9, n), box[2] + r.uniform(-.7, .7, n)], 1)


def turn(a, deg):
    a = np.array(a, dtype=np.float64)
    t = np.radians(deg)
    a[..., 0], a[..., 1] = a[..., 0] * np.cos(t) - a[..., 1] * np.sin(t), a[..., 0] * np.sin(t) + a[..., 1] * np.cos(t)
    if a.shape[-1] == 7:
        a[..., 6] += t
    return a


@pytest.mark.parametrize('fwd', [0.0, 90.0, 180.0])
def test_placement_follows_the_forward_axis(fwd):
    ahead, left, dh = m.placement(turn([car(15, 0.8, 0.1)], fwd), O, fwd)
    assert np.allclose([ahead[0], left[0], dh[0]], [15, 0.8, np.degrees(0.1)])


@pytest.mark.parametrize('fwd', [0.0, 90.0, 180.0])
def test_boxes_in_front_uses_range_and_azimuth_on_every_forward_axis(fwd):
    b = turn([car(20), car(12, 0.5), car(30), car(12, 6), car(-8)], fwd)
    assert m.boxes_in_front(b, 0, O) == [1]        # not the farther one, not the one 26 deg aside, not the one behind
    assert m.boxes_in_front(b, 1, O) == []


@pytest.mark.parametrize('fwd', [0.0, 180.0])
def test_nearer_share_counts_only_points_in_the_footprint_before_the_car(fwd):
    b = car(15)
    face = rear(b, 990)
    pole = np.stack([np.full(10, 6.0), np.zeros(10), np.linspace(-.6, -.4, 10)], 1)      # on the ray to the rear face
    aside = np.stack([np.full(500, 6.0), np.full(500, 3.0), np.full(500, -.5)], 1)
    behind = np.stack([np.full(100, 40.0), np.zeros(100), np.full(100, -2.2)], 1)
    box = turn(b, fwd)
    assert m.nearer_share(turn(face, fwd), box, O) == (0.0, 990)
    share, n = m.nearer_share(turn(np.concatenate([face, pole, aside]), fwd), box, O)
    assert n == 1000 and share == pytest.approx(0.01)
    assert m.nearer_share(turn(np.concatenate([face, behind]), fwd), box, O)[0] == 0.0


def _pick(frames, sensor='kitti', **kw):
    ctx = dict(search={}, picked={})
    step = m.SEARCH[sensor][1]
    name = sorted(m.SEARCH[sensor][0])[0]
    out = m.pick_preceding(sensor, ctx, len(frames) * step, lambda i: (frames[i // step][0], [name] * len(frames[i // step][0]), O),
                           lambda i: frames[i // step][1], **kw)
    return out[0] // step, out[1], ctx


def test_pick_prefers_the_inner_band_and_skips_failing_frames():
    good, far = car(15), car(25)
    frames = [([far], rear(far)),                                                # outer band only
              ([car(15, 3.0)], rear(car(15, 3.0))),                              # beside
              ([car(15, 0, np.pi)], rear(car(15))),                              # oncoming
              ([car(15, l=7.0)], rear(car(15))),                                 # too long
              ([good, car(8)], rear(good)),                                      # hidden by a label
              ([good], rear(good, 100)),                                         # too few points
              ([good], np.concatenate([rear(good), np.tile([[6.0, 0, -.5]], (30, 1))])),   # hidden by unlabelled points
              ([], np.zeros((0, 3))),
              ([good], rear(good))]
    i, rec, ctx = _pick(frames)
    assert i == 8 and rec['ahead_m'] == 15.0 and rec['band_m'] == [12.0, 20.0] and rec['share_nearer'] == 0.0
    f = ctx['search']['kitti']['failed']
    assert f['another labelled box in front'] == 1 and f['fewer than 200 points inside'] == 1
    assert f['nearer points in the footprint'] == 1 and f['heading more than 10 deg from forward'] == 1
    i, rec, _ = _pick(frames[:-1])
    assert i == 0 and rec['band_m'] == [10.0, 30.0]


def test_pick_applies_the_second_sensor_and_reports_failures():
    good = car(15)
    frames = [([good], rear(good)), ([good], rear(good))]
    i, _, ctx = _pick(frames, also=lambda i, box: (None if i else 'PandarGT: x', dict(box=list(box))))
    assert i == 1 and ctx['picked']['pandargt']['box'][0] == 15
    with pytest.raises(AssertionError, match='failures'):
        _pick(frames, also=lambda i, box: ('PandarGT: x', None))


def test_finish_finds_the_row_and_counts_each_view(tmp_path):
    b = [car(40), car(15)]
    boxes = np.array([r + [1] for r in b], np.float32)
    boxes[:, 2] += 1.7
    p = rear(car(15)) + [0, 0, 1.7]
    for role, n in (('oracle', 300), ('scanpattern', 40), ('random', 50)):
        np.savez(tmp_path / ('waymo_%s.npz' % role), points=p[:n], gt_boxes=boxes, origin=np.array([0, 0, 1.7]))
    r = m.finish(tmp_path, 'waymo', dict(box=car(15)), 200)
    assert r['gt_boxes_row'] == 1 and r['passes_on_the_file'] and list(r['points_inside_by_view'].values()) == [300, 40, 50]


def test_every_exported_sensor_has_its_recorded_view():
    """Lyft-40 had none, and finish() stopped after the export (job 44545)."""
    for s in m.VIEWS:
        roles = set(m.sp.runs_of(s))
        assert roles == ({'oracle'} if s == 'nuscenes' else {'oracle', 'scanpattern', 'random'}), s
