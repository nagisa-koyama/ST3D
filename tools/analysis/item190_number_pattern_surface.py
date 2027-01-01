"""Item 190 (experiments_md 20261003_05 §5), ANALYSIS (labels align the objects and split the points): the teacher of N->W gains on accumulated Waymo clouds.
How much comes from the NUMBER of points, from the broken SCAN PATTERN, and from SURFACES that the recorded cloud does not see?

Evaluation only. In items 186 and 188 the gain follows how far the sensor moved, which changes all three. Here every arm holds the same number of points per labelled
object and per 1.5 m range bin of the background: max(q c, 1) x the recorded points, item 188's density (q, c = 0.80 there; beyond about 35 m it is the recorded
number). They are drawn at random from the same 16 TOP clouds within +-1.5 s, every object's points moved onto its present box by the labels.

    S        the recorded cloud
    on       points ON THE RECORDED LINES of surfaces that the recorded cloud scans
    any      points anywhere BETWEEN the recorded lines of the same surfaces
    all      points of any surface
on - S = the number (and a new draw along the lines), any - on = the scan pattern broken, all - any = other surfaces.
"Scanned": at the point's azimuth two neighbouring recorded lines both returned, at ranges around the point's (+-0.3 m). `phase` = its elevation between the two
lines, 0 to 1; on a line: < 1/8 or > 7/8. Lines = rows of the present TOP cloud, from the stored point order (waymo_rings.top_beam_ids), with the elevation and
the range that the cloud recorded, so the motion compensation within a rotation is in them. A group whose smallest pool is short of points is filled up with
recorded points, the same ones in every arm.

    python analysis/item190_number_pattern_surface.py check --out DIR [--frames 24]
    python analysis/item190_number_pattern_surface.py run --out DIR --seed 666 [--stride 4]      saves every 50 batches and goes on from there
    python analysis/item190_number_pattern_surface.py read --out DIR
"""
import argparse
import pickle
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import analysis.item187_teacher_input_labelfree as A  # noqa: E402

B = A.B
OFFSETS = tuple(s * o for o in range(1, 16, 2) for s in (-1, 1))         # frames of 0.1 s
ARMS = ('S', 'on', 'any', 'all')
C = 0.80
TOL = 0.3                                                               # metres
MIN_GAP = np.radians(0.05)


def line_maps(top, row, extrinsic, rows=64):
    """(rows x columns) elevation and range of the recorded TOP points, row 0 highest; an empty cell takes a neighbouring column's value, else NaN."""
    from pcdet.datasets.waymo.waymo_rings import W_TOP, top_columns_and_elevations
    col, el = top_columns_and_elevations(top, extrinsic); k = col.astype(int) % W_TOP; r = np.linalg.norm(top[:, :3] - np.asarray(extrinsic)[:3, 3], axis=1); out = []
    for v in (el, r):
        m = np.full((rows, W_TOP), np.nan, np.float32); m[row, k] = v
        for s in (1, -1):
            m = np.where(np.isnan(m), np.roll(m, s, 1), m)
        out.append(m)
    return out


def phases(p, el_map, r_map, extrinsic, chunk=40000):
    """Elevation of each point between the two recorded lines around it (0 = on the lower, 1 = on the upper); NaN where the recorded cloud does not hold both lines at the point's range."""
    from pcdet.datasets.waymo.waymo_rings import W_TOP, top_columns_and_elevations
    out = np.full(len(p), np.nan)
    for i in range(0, len(p), chunk):
        q = p[i:i + chunk]; col, el = top_columns_and_elevations(q, extrinsic); k = col.astype(int) % W_TOP; r = np.linalg.norm(q[:, :3] - np.asarray(extrinsic)[:3, 3], axis=1)
        E, R = el_map[:, k], r_map[:, k]; hi, lo = E[:-1], E[1:]
        with np.errstate(invalid='ignore'):
            ok = (lo <= el) & (el < hi) & (hi - lo > MIN_GAP) & (r >= np.fmin(R[:-1], R[1:]) - TOL) & (r <= np.fmax(R[:-1], R[1:]) + TOL)
        j = ok.argmax(0); n = np.arange(len(q)); good = ok[j, n]; out[i:i + chunk][good] = ((el - lo[j, n]) / (hi[j, n] - lo[j, n]))[good]
    return out


def pools(ph):
    return {'on': (ph < 1 / 8) | (ph > 7 / 8), 'any': ~np.isnan(ph), 'all': np.ones(len(ph), bool)}


def groups(p, boxes, shift, n_bins):
    """Labelled object (its index) or range bin of the background (len(boxes) + bin)."""
    g = len(boxes) + np.minimum((np.hypot(p[:, 0] + shift[0], p[:, 1] + shift[1]) / B.BIN).astype(int), n_bins - 1)
    for i, b in enumerate(boxes):
        near = np.flatnonzero((np.abs(p[:, 0] - b[0]) < 12) & (np.abs(p[:, 1] - b[1]) < 12)); g[near[A.in_box(p[near], b, 0.1)[0]]] = i
    return g


def first(i, g, n, rng):
    """Of the points `i` a random n[group] per group (fewer where the group holds fewer)."""
    i = rng.permutation(i); i = i[np.argsort(g[i], kind='stable')]; start = np.concatenate([[0], np.cumsum(np.bincount(g[i], minlength=len(n)))[:-1]]); return i[np.arange(len(i)) - start[g[i]] < n[g[i]]]


def draw(ph, g, mine, rate, rng):
    """arm -> indices of the drawn candidates, and the recorded points that fill every arm up. rate: wanted over recorded points per group. Every arm gets the same number per group."""
    m = len(rate); have = np.bincount(mine, minlength=m); want = np.round(have * rate).astype(int); pool = pools(ph); n = np.min([np.bincount(g[v], minlength=m) for v in pool.values()] + [want], 0)
    return {a: first(np.flatnonzero(v), g, n, rng) for a, v in pool.items()}, first(np.arange(len(mine)), mine, want - n, rng)


class Clouds(A.Clouds):
    def __init__(self, ds, idx, q, seed):
        super().__init__(ds, idx, q, seed, C); self.arms, self.calib = ARMS, pickle.load(open(A.CALIB, 'rb'))

    def recorded(self, info):
        """The recorded cloud and each point's TOP row (0 = highest, -1 = a side LiDAR's)."""
        from pcdet.datasets.waymo.waymo_rings import ring_labelled_points
        q = info['point_cloud']; cal = self.calib[q['lidar_sequence']]; p, label = ring_labelled_points(self.ds._raw_frame(info), info['num_points_of_each_lidar'], cal); return p, np.where(label >= 0, len(cal['inclinations']) - 1 - label, -1), cal['extrinsic']

    def aligned(self, info):
        """The neighbouring clouds in the present frame, every labelled object's points on its present box; the present boxes."""
        from pcdet.datasets.motion_compensation import move_points_between_boxes
        S = np.linalg.inv(np.asarray(info['pose'])); now = self.ds._tracked_boxes(info, S); out = []
        for i in A.neighbours(self.ds, info, OFFSETS).values():
            p, top = A.cloud(self.ds, i, return_top_mask=True); p, T = p[top], S @ np.asarray(i['pose']); p[:, :3] = p[:, :3] @ T[:3, :3].T + T[:3, 3]; out.append(move_points_between_boxes(p, self.ds._tracked_boxes(i, S), now))
        return np.concatenate(out) if out else np.zeros((0, 5), np.float32), list(now.values())

    def split(self, info):
        """The recorded cloud inside the range, the candidates, their phase and group, arm -> chosen candidates, the recorded points that fill up, the present boxes."""
        one, row, ext = self.recorded(info); acc, boxes = self.aligned(info); acc = acc[A.inside(acc, self.shift, self.pcr)]; ph = phases(acc, *line_maps(one[row >= 0], row[row >= 0], ext), ext); nb = len(self.q); rate = np.maximum(self.q * self.c, 1.0)
        one = one[A.inside(one, self.shift, self.pcr)]; g, mine = groups(acc, boxes, self.shift, nb), groups(one, boxes, self.shift, nb); at = np.array([min(int(np.hypot(b[0] + self.shift[0], b[1] + self.shift[1]) / B.BIN), nb - 1) for b in boxes], int)
        return (one, acc, ph, g) + draw(ph, g, mine, np.concatenate([rate[at], rate]), np.random.default_rng([190, info['point_cloud']['sample_idx'], len(one)])) + (boxes,)

    def build(self, info):
        one, acc, _, _, pick, fill, _ = self.split(info); rng = np.random.default_rng([191, info['point_cloud']['sample_idx'], len(one)]); return dict({'S': A.cloud(self.ds, info)}, **{a: rng.permutation(np.concatenate([one[fill], acc[i]])) for a, i in pick.items()})


def make(logger, seed, out, stride=4, start=0, limit=None):
    c = B.make(logger, stride=1); return Clouds(c.ds, list(range(start, len(c.ds), stride))[:limit], c.q, seed)


def heights(p, b):
    m, local = A.in_box(p, b, 0.0); return int(m.sum()), len(np.unique(np.floor(local[m, 2] / 0.05)))


_C = None


def _one(i):
    """Diagnosis of one frame: phases, and what each arm adds to the labelled vehicles."""
    info = _C.ds.infos[i]; one, acc, ph, g, pick, fill, boxes = _C.split(info); _, _, _, ego = B.frame_truth(_C, i); names = [n for n, t in zip(info['annos']['name'], info['annos']['obj_ids'])]; cars = []
    for j, b in enumerate(boxes):
        h = {'S': heights(one, b)}
        if h['S'][0] >= 5 and names[j] == 'Vehicle':
            h.update({a: heights(np.concatenate([one[fill], acc[k[g[k] == j]]]), b) for a, k in pick.items()}); cars.append((float(np.hypot(*b[:2])), [h[a] for a in ARMS]))
    return dict(i=i, ego=ego, n=(len(one), len(acc), int((~np.isnan(ph)).sum())), hist=np.histogram(ph[~np.isnan(ph)], np.linspace(0, 1, 9))[0], add=dict({a: len(k) for a, k in pick.items()}, filled=len(fill)), cars=cars)


def check(a):
    from multiprocessing import Pool
    from pcdet.utils import common_utils
    global _C
    _C = make(common_utils.create_logger(None, rank=0), 666, a.out); pick = list(range(13, len(_C.ds), len(_C.ds) // a.frames))[:a.frames]
    with Pool(min(a.workers, 8)) as pool:
        r = pool.map(_one, pick, chunksize=1)
    for lo, hi in ((0, 1), (1, 5), (5, 99)):
        x = [d for d in r if lo <= d['ego'] < hi]
        if not x:
            continue
        print('sensor moves %g-%g m: %d frames; points %s; phases in eighths %s; drawn %s' % (lo, hi, len(x), np.mean([d['n'] for d in x], 0).round().tolist(), (sum(d['hist'] for d in x) / max(sum(d['hist'].sum() for d in x), 1)).round(3).tolist(), {k: round(float(np.mean([d['add'][k] for d in x]))) for k in ARMS[1:] + ('filled',)}))
        for l, h in ((0, 20), (20, 35), (35, 50), (50, 80)):
            c = np.array([v for d in x for q, v in d['cars'] if l <= q < h], float)
            if len(c):
                print('   %g-%g m: %d vehicles; points %s; distinct 5 cm heights %s' % (l, h, len(c), dict(zip(ARMS, c[:, :, 0].mean(0).round(1).tolist())), dict(zip(ARMS, c[:, :, 1].mean(0).round(1).tolist()))))


def main(tag='item190'):
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['check', 'run', 'read']); p.add_argument('--out', type=Path, default=Path('/storage') / tag); p.add_argument('--seed', type=int, default=666); p.add_argument('--stride', type=int, default=4); p.add_argument('--start', type=int, default=0)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--workers', type=int, default=11); p.add_argument('--limit', type=int, default=None); p.add_argument('--frames', type=int, default=24); a = p.parse_args(); sys.path.insert(0, str(TOOLS / 'analysis')); a.out.mkdir(parents=True, exist_ok=True)
    check(a) if a.mode == 'check' else A.run(a, make, ARMS, tag) if a.mode == 'run' else A.read(a, ARMS)


if __name__ == '__main__':
    main()
