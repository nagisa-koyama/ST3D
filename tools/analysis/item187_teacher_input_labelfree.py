"""Item 187 (experiments_md 20261003_05 §5): the pseudo-label teacher reads Waymo accumulated like its own training clouds, moving objects handled WITHOUT
labels (N->W).

Evaluation only. The clouds are built from unlabelled target data alone: ego poses, the teacher's own stored detections on every 5th frame (above its
label-free pseudo-label cut) and the published pose of the TOP LiDAR. Labels score the result, and move points in the two arms named `true`.

The teacher is the paper's (nuScenes at 22 / 17 sweeps). In the paper the target is one frame; how many Waymo frames to put together is this item's own
definition, not the paper's rule:
    5         the smallest number at which Waymo's points reach the teacher's training clouds' in every 5 m bin from 5 to 70 m (`frames`, TRAIN clouds): the
              measurement of the paper's rule with the two domains exchanged. At 5-10 m all points of the 5 frames are used
    10        twice as many, so that about half are drawn at 5-10 m and fewer elsewhere. The density stays the same
Both take the present cloud and the ones before it. They are thinned at random to the points per 1.5 m range bin of the teacher's training clouds (q times the
recorded cloud's) times ONE factor c: the largest in steps of 0.05 at which, for both numbers, at most 10 % of 100 TRAIN clouds hold more than 150,000
occupied voxels (the limit of the paper's rule).
Arms:
    S         the recorded cloud
    5, 10     moving objects handled without labels: the points of moving detections moved onto the same object's present box, detections without a partner
              dropped unless they stand, and points dropped that lie where the present cloud's lasers passed through (`seen_through`). THE TWO DECIDING ARMS
    -ego      ego motion alone
    10-box, 10-see      one of the two operations alone
    10-floor  10, with no range bin below the recorded cloud's density (beyond 35 m the training clouds are sparser than Waymo's); own c
    -true     moving objects aligned by the labels (upper bound, ANALYSIS)

    python analysis/item187_teacher_input_labelfree.py frames --out DIR      the count behind the 5, from TRAIN clouds
    python analysis/item187_teacher_input_labelfree.py limit --out DIR      c, from TRAIN clouds
    python analysis/item187_teacher_input_labelfree.py check --out DIR --seed 666      (CPU, a few frames)
    python analysis/item187_teacher_input_labelfree.py run --out DIR --seed 666 [--stride 4]      saves every 50 batches and goes on from there
    python analysis/item187_teacher_input_labelfree.py read --out DIR
"""
import argparse
import copy
import json
import pickle
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import analysis.item186_teacher_input_bound as B  # noqa: E402
from analysis.item184_component_swap import load_part, save_part  # noqa: E402
from analysis.item185_target_resampled import MOVING, PAIRS, inside  # noqa: E402

TIMES = {'5': tuple(range(-1, -5, -1)), '10': tuple(range(-1, -10, -1))}      # the clouds before the present one, frames of 0.1 s
KEYS = (-5, -10)                                                        # the frames whose stored detections give the boxes, the same for both
ARMS = ('S', '5-ego', '5', '5-true', '10-ego', '10-see', '10-box', '10', '10-floor', '10-true')
NAMES = ('Car', 'Pedestrian', 'Cyclist')
CUT = {666: (0.17, 0.34, 0.33), 667: (0.17, 0.36, 0.33)}                 # rule B's SCORE_THRESH of teacher 29354 (students 29511 and 40089) and of teacher 38469
FIRST = {0: (15.0, 1.5), 1: (1.5, 1.5), 2: (7.5, 1.5)}                  # metres along / across the box over the first 0.5 s: 30, 3, 15 m/s
LATER = {0: (3.0, 1.5), 1: (1.0, 1.0), 2: (2.0, 1.5)}                   # residual of a constant velocity afterwards
MOVED = {0: 1.0, 1: 0.5, 2: 1.0}                                        # metres of displacement from which an object counts as moving
MARGIN = 0.3
CALIB = '/home/koyama/data/waymo_top_calib/top_calib.pkl'


def to_present(box, T):
    out = np.array(box, np.float64).reshape(-1, 7); out[:, :3] = out[:, :3] @ T[:3, :3].T + T[:3, 3]; out[:, 6] += np.arctan2(T[1, 0], T[0, 0]); return out


def _match(at, yaw, there, gate):
    """One-to-one partners of the predicted centres `at` among the centres `there`; (i, j) inside the gate along / across the heading."""
    from scipy.optimize import linear_sum_assignment
    if not len(at) or not len(there):
        return []
    d = there[None, :, :2] - at[:, None, :2]; c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]; al, ac = np.abs(d[..., 0] * c + d[..., 1] * s), np.abs(-d[..., 0] * s + d[..., 1] * c)
    cost = np.where((al <= gate[0]) & (ac <= gate[1]), al + 3 * ac, 1e6); i, j = linear_sum_assignment(cost); return [(a, b) for a, b in zip(i, j) if cost[a, b] < 1e6]


def partners(now, others):
    """now: (boxes, class) in the present frame; others: step (+-1 .. +-4 of 0.5 s) -> the same. Returns step -> index of the present box per detection, -1 without one."""
    out = {k: np.full(len(b), -1) for k, (b, _) in others.items()}
    for cls in range(3):
        mine = np.flatnonzero(now[1] == cls)
        for side in (-1, 1):
            at, vel, live = now[0][mine, :2].copy(), np.zeros((len(mine), 2)), np.ones(len(mine), bool)
            for n in (1, 2, 3, 4):
                if side * n not in others:
                    break
                b, c = others[side * n]; j = np.flatnonzero(c == cls); i = np.flatnonzero(live); hit = _match(at[i] + vel[i], now[0][mine[i], 6], b[j], (FIRST if n == 1 else LATER)[cls]); live[:] = False
                for p, q in hit:
                    k = i[p]; out[side * n][j[q]] = mine[k]; vel[k] = b[j[q], :2] - at[k]; at[k] = b[j[q], :2]; live[k] = True
    return out


def stands(box, cls, elsewhere):
    """A detection without a partner stands still if two of the other clouds with detections (one, when there are fewer than four) hold its class within MOVED of it."""
    return sum(bool(len(b)) and bool((np.hypot(*(b[c == cls, :2] - box[:2]).T) < MOVED[cls]).any()) for b, c in elsewhere) >= (2 if len(elsewhere) >= 4 else 1)


def fold(yaw, ref):
    """`yaw` or `yaw` + pi, whichever is nearer to `ref`: a detection's heading may be flipped."""
    return ref + (yaw - ref + np.pi / 2) % np.pi - np.pi / 2


def tracks(now, others, who):
    """Per present detection its boxes at the steps of 0.5 s (0 = now), headings unfolded, and whether it moves (a displacement above MOVED at any step)."""
    line = [{0: np.array(b)} for b in now[0]]
    for k, (b, _) in others.items():
        for j, i in enumerate(who[k]):
            if i >= 0:
                x = np.array(b[j]); x[6] = fold(x[6], now[0][i, 6]); line[i][k] = x
    return line, np.array([any(np.hypot(*(x[:2] - t[0][:2])) >= MOVED[c] for x in t.values()) for t, c in zip(line, now[1])], bool)


def boxes_at(o, line, moving, others, who, now):
    """The boxes to act on in the cloud `o` frames away: (boxes, index of the present detection or -1). Between two steps a box is interpolated, past its last
    partner it goes on at constant velocity; an unpartnered detection that does not stand acts on the clouds nearest to its own."""
    side = 1 if o > 0 else -1; a, b = side * (abs(o) // 5), side * -(-abs(o) // 5); f = abs(o) / 5 - abs(a); out, idx = [], []
    for i in np.flatnonzero(moving):
        t = line[i]
        if a in t and b in t:
            x = t[a] * (1 - f) + t[b] * f
        elif side in t:
            last = side * max(k * side for k in t if k * side > 0); x = t[last].copy(); x[:2] += (t[last][:2] - t[last - side][:2]) * (abs(o) / 5 - abs(last))
        else:
            continue
        out.append(x); idx.append(i)
    k = side * int(abs(o) / 5 + 0.5) or side
    if k in others:
        rest = [v for j, v in others.items() if j != k] + [now]
        for x, c, i in zip(others[k][0], others[k][1], who[k]):
            if i < 0 and not stands(x, c, rest):
                out.append(x); idx.append(-1)
    return np.array(out).reshape(-1, 7), np.array(idx, int)


def in_box(p, b, m):
    d = p[:, :3] - b[:3]; c, s = np.cos(b[6]), np.sin(b[6]); x, y = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    return (np.abs(x) <= b[3] / 2 + m) & (np.abs(y) <= b[4] / 2 + m) & (d[:, 2] >= -b[5] / 2) & (d[:, 2] <= b[5] / 2 + m), np.stack([x, y, d[:, 2]], 1)


def handle(p, boxes, idx, now):
    """Points of one neighbouring cloud -> (moved copy, which were moved, which are to be dropped): points in a box go to the present box `idx`, or drop where it is -1."""
    out, moved, drop, free = p.copy(), np.zeros(len(p), bool), np.zeros(len(p), bool), np.ones(len(p), bool)
    for b, i in zip(boxes, idx):
        near = np.flatnonzero(free & (np.abs(p[:, 0] - b[0]) < 12) & (np.abs(p[:, 1] - b[1]) < 12)); m, local = in_box(p[near], b, MARGIN); at = near[m]; free[at] = False
        if i < 0:
            drop[at] = True; continue
        t = now[i]; yaw = b[6] + fold(t[6], b[6]) - b[6]; q = local[m]; co, si = np.cos(yaw), np.sin(yaw)
        out[at, 0] = t[0] + q[:, 0] * co - q[:, 1] * si; out[at, 1] = t[1] + q[:, 0] * si + q[:, 1] * co; out[at, 2] = t[2] + q[:, 2]; moved[at] = True
    return out, moved, drop


def seen_through(p, top, origin, az=0.2, el=0.3):
    """Points of `p` in front of everything that the present TOP cloud returns around their direction: the laser passed there now, so what stood there has left.
    Nearest return per cell of 0.2 x 0.3 degrees, over 3 x 3 cells with at least two returns; margin 0.5 m or 2 % of the range. No return: unknown, kept."""
    from scipy.ndimage import minimum_filter, uniform_filter
    na, ne = int(round(360 / az)), int(round(40 / el))

    def cell(x):
        q = x[:, :3].astype(np.float64) - origin; r = np.linalg.norm(q, axis=1); a = np.floor(np.degrees(np.arctan2(q[:, 1], q[:, 0])) / az).astype(int) % na
        e = np.floor((np.degrees(np.arcsin(np.clip(q[:, 2] / np.maximum(r, 1e-6), -1, 1))) + 30) / el).astype(int); return r, a, e, (e >= 0) & (e < ne)
    r, a, e, ok = cell(top); near = np.full((ne, na), np.inf); np.minimum.at(near, (e[ok], a[ok]), r[ok]); full = np.isfinite(near)
    mode = ('constant', 'wrap'); low = minimum_filter(np.where(full, near, 1e9), 3, mode=mode, cval=1e9); n = uniform_filter(full.astype(np.float64), 3, mode=mode, cval=0.0) * 9
    r, a, e, ok = cell(p); out = np.zeros(len(p), bool); out[ok] = (n[e[ok], a[ok]] > 1.5) & (r[ok] + np.maximum(0.5, 0.02 * r[ok]) < low[e[ok], a[ok]]); return out


def top_origins():
    """sequence -> origin of the TOP LiDAR in the vehicle frame (the dataset's published extrinsic)."""
    return {k: np.asarray(v['extrinsic'], np.float64).reshape(4, 4)[:3, 3] for k, v in pickle.load(open(CALIB, 'rb')).items()}


def neighbours(ds, info, offsets):
    """offset -> that frame's info, where the sequence has it."""
    q = info['point_cloud']; f = ds._frame_index; return {o: ds._sweep_infos[f[q['lidar_sequence'], q['sample_idx'] + o]] for o in offsets if (q['lidar_sequence'], q['sample_idx'] + o) in f}


def cloud(ds, info, S_now=None, **kw):
    q = info['point_cloud']; p = ds.get_lidar(q['lidar_sequence'], q['sample_idx'], info.get('num_points_of_each_lidar', None), **kw)
    if S_now is not None:
        T = S_now @ np.asarray(info['pose']); p[:, :3] = p[:, :3] @ T[:3, :3].T + T[:3, 3]
    return p


def rate(q, c, floor):
    return np.maximum(q * c, 1.0) if floor else q * c


def thin(one, acc, r, shift, pcr, key):
    rng = np.random.default_rng([B.SEED, key, len(one)]); return rng.permutation(B.thin_to_rate(one, np.concatenate([one] + acc), r, shift, pcr, rng))


class Clouds(B.Clouds):
    """One item = the arms of one frame. `c`: [factor, factor with the floor]."""

    def __init__(self, ds, idx, q, seed, c):
        super().__init__(ds, idx, q); self.arms, self.c = ARMS, c; self.origin = top_origins(); self.det = {}
        for r in pickle.load(open(TOOLS.parent / 'output' / PAIRS['n2w']['det']['ACC', seed][1], 'rb')):
            k = np.array([NAMES.index(n) for n in r['name']], int); m = r['score'] >= np.asarray(CUT[seed])[k] if len(k) else np.zeros(0, bool); self.det[r['frame_id']] = (r['boxes_lidar'][m].astype(np.float64), k[m])

    def parts(self, info, timing):
        """The recorded cloud and, per neighbouring cloud, (ego-compensated points, moved copy, moved, drop, seen through). Reads no label."""
        S_now = np.linalg.inv(np.asarray(info['pose'])); one, top = cloud(self.ds, info, return_top_mask=True); near = neighbours(self.ds, info, TIMES[timing]); now = self.det[info['frame_id']]
        others = {o // 5: (to_present(self.det[i['frame_id']][0], S_now @ np.asarray(i['pose'])), self.det[i['frame_id']][1]) for o, i in neighbours(self.ds, info, KEYS).items()}
        who = partners(now, others); line, moving = tracks(now, others, who); out = {}
        for o, i in near.items():
            p = cloud(self.ds, i, S_now); out[o] = (p,) + handle(p, *boxes_at(o, line, moving, others, who, now), now[0]) + (seen_through(p, one[top], self.origin[info['point_cloud']['lidar_sequence']]),)
        return one, out

    def truly_moved(self, info, part, timing):
        """ANALYSIS: the labels move every labelled object's points onto its present box."""
        from pcdet.datasets.motion_compensation import move_points_between_boxes
        S_now = np.linalg.inv(np.asarray(info['pose'])); now = self.ds._tracked_boxes(info, S_now); return [move_points_between_boxes(part[o][0], self.ds._tracked_boxes(i, S_now), now) for o, i in neighbours(self.ds, info, TIMES[timing]).items()]

    def build(self, info):
        out, key = {}, info['point_cloud']['sample_idx']; r = [rate(self.q, self.c[f], f) for f in (0, 1)]
        for t in TIMES:
            one, part = self.parts(info, t); v = list(part.values()); both = [q[moved | ~(drop | gone)] for _, q, moved, drop, gone in v]
            acc = {t: (both, r[0]), t + '-ego': ([x[0] for x in v], r[0]), t + '-true': (self.truly_moved(info, part, t), r[0])}
            if t == '10':
                acc.update({'10-see': ([p[~gone] for p, _, _, _, gone in v], r[0]), '10-box': ([q[~drop] for _, q, _, drop, _ in v], r[0]), '10-floor': (both, r[1])})
            out['S'] = one; out.update({a: thin(one, x, y, self.shift, self.pcr, key) for a, (x, y) in acc.items()})
        return out

    def __getitem__(self, i):
        out = []; clouds = self.build(self.ds.infos[self.idx[i]])
        for a in self.arms:
            self.cloud = clouds[a]; d = self.ds[self.idx[i]]; d['item179_index'] = self.idx[i]; out.append(d)
        return out


def make(logger, seed, out, stride=4, start=0, limit=None):
    c = B.make(logger, stride=1); return Clouds(c.ds, list(range(start, len(c.ds), stride))[:limit], c.q, seed, json.load(open(out / 'limit.json'))['c'])


def occupied(one, acc, rates, shift, pcr, key):
    """Occupied voxels of thin(one, acc, r, ..) for every r in `rates`: the draw is the same, so points are ranked once."""
    rng = np.random.default_rng([B.SEED, key, len(one)]); acc = np.concatenate([one] + acc); one, acc = one[inside(one, shift, pcr)], acc[inside(acc, shift, pcr)]; n = len(rates[0])
    b1, bn = [np.minimum((np.hypot(p[:, 0] + shift[0], p[:, 1] + shift[1]) / B.BIN).astype(int), n - 1) for p in (one, acc)]; order = np.lexsort((rng.random(len(acc)), bn)); have = np.bincount(b1, minlength=n)
    rank = np.arange(len(acc)) - np.concatenate([[0], np.cumsum(np.bincount(bn, minlength=n))[:-1]])[bn[order]]; bn = bn[order]; v = (np.floor((acc[order, :3] + np.asarray(shift, np.float32) - np.asarray(pcr[:3], np.float32)) / np.array([0.1, 0.1, 0.15], np.float32)).astype(np.int64) @ [1, 2000, 4000000])
    return [len(np.unique(v[rank < np.round(have * r).astype(int)[bn]])) for r in rates]


def _voxels(job):
    """Occupied voxels of one TRAIN sample for every timing, density rule and factor."""
    ds, q, shift, pcr, grid = G; info = ds.infos[job]; S_now = np.linalg.inv(np.asarray(info['pose'])); one = cloud(ds, info); out = {}; key = [(f, c) for f in (0, 1) for c in grid]
    for t, offsets in TIMES.items():
        acc = [cloud(ds, x, S_now) for x in neighbours(ds, info, offsets).values()]; out.update({(t,) + k: v for k, v in zip(key, occupied(one, acc, [rate(q, c, f) for f, c in key], shift, pcr, info['point_cloud']['sample_idx']))})
    return out


def _histogram(job):
    """Points per 5 m bin of one TRAIN sample's 1 .. 15 last clouds; None at a sequence start."""
    ds, _, shift, pcr, _ = G; info = ds.infos[job]; S_now = np.linalg.inv(np.asarray(info['pose'])); near = neighbours(ds, info, range(-1, -15, -1)); h = []
    if len(near) < 14:
        return None
    for o in range(15):
        p = cloud(ds, info) if o == 0 else cloud(ds, near[-o], S_now); p = p[inside(p, shift, pcr)]; h.append(np.histogram(np.hypot(p[:, 0] + shift[0], p[:, 1] + shift[1]), np.arange(0, 80, 5))[0])
    return np.cumsum(h, 0)


G = None


def train_samples():
    """100 target TRAIN samples, one drawn uniformly from each of 100 evenly spaced sequences, for the two rules. No label, no detection is read."""
    global G
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.datasets.waymo.waymo_dataset import WaymoDataset
    from pcdet.utils import common_utils
    from analysis.item179_activations import load_cfg
    c = load_cfg(PAIRS['n2w']['cfg']); b = copy.deepcopy(c.DATA_CONFIG_TAR); b.DATA_SPLIT.test, b.SAMPLED_INTERVAL.test, b.MAX_SWEEPS = 'train', 1, 2; whole = WaymoDataset.include_waymo_data

    def some(self, mode):
        s = self.sample_sequence_list; self.sample_sequence_list = [s[j] for j in np.linspace(0, len(s) - 1, 100).round().astype(int)]; whole(self, mode)
    WaymoDataset.include_waymo_data = some
    ds = DATASETS[b.DATASET](dataset_cfg=b, class_names=c.CLASS_NAMES, root_path=None, training=False, logger=common_utils.create_logger(None, rank=0)); WaymoDataset.include_waymo_data = whole; rng, seqs = np.random.default_rng(187), {}
    for i, x in enumerate(ds.infos):
        seqs.setdefault(x['point_cloud']['lidar_sequence'], []).append(i)
    G = (ds, B.density_ratio(), list(b.SHIFT_COOR), list(b.POINT_CLOUD_RANGE), [round(x, 2) for x in np.arange(1.0, 0.29, -0.05)]); return [int(rng.choice(v)) for v in seqs.values()]


def frames(a):
    """The smallest N at which N clouds reach the teacher's training clouds in every 5 m bin from 5 to 70 m (BAND of depth_sensitivity_parity_curve, the paper's measurement)."""
    from multiprocessing import Pool
    pick = train_samples(); d = pickle.load(open(B.HIST + 'nuscenes.pkl', 'rb')); band = slice(1, 14)
    with Pool(a.workers) as pool:
        r = [x for x in pool.map(_histogram, pick, chunksize=1) if x is not None]
    h = np.mean(r, 0)[:, band]; src = {v: np.mean([x[0]['waymo'][n]['V1a'] for x in d[v]], 0)[band] for v, n in B.FRAMES.items()}; src['both'] = (15695 * src['n008'] + 12435 * src['n015']) / 28130; out = dict(samples=len(r))
    for k, g in src.items():
        ok = (h >= g).all(1); out[k] = dict(N=int(np.argmax(ok)) + 1 if ok.any() else None, per_bin=[int(x) + 1 for x in np.argmax(h >= g, 0)], ratio_to_one_frame=(g / h[0]).round(2).tolist())
    a.out.mkdir(parents=True, exist_ok=True); (a.out / 'frames.json').write_text(json.dumps(out)); print(out); assert out['both']['N'] == len(TIMES['5']) + 1 == 5 and len(TIMES['10']) + 1 == 10, out


def limit(a):
    """The paper's upper limit on the same samples (ego motion alone; aligned objects fill no more voxels)."""
    from multiprocessing import Pool
    if (a.out / 'limit.json').exists():
        print('limit.json exists:', open(a.out / 'limit.json').read()); return
    pick = train_samples(); grid = G[4]
    with Pool(a.workers) as pool:
        r = pool.map(_voxels, pick, chunksize=1)
    out = dict(samples=len(pick), c=[], over={}, mean={})
    for f in (0, 1):
        for t in TIMES:
            out['over']['%s, %s' % (t, ('density', 'floor')[f])] = {c: float(np.mean([x[t, f, c] > B.CAP for x in r])) for c in grid}; out['mean']['%s, %s' % (t, ('density', 'floor')[f])] = {c: float(np.mean([x[t, f, c] for x in r])) for c in grid}
        ok = [c for c in grid if all(np.mean([x[t, f, c] > B.CAP for x in r]) <= 0.10 for t in TIMES)]; assert ok, out; out['c'].append(ok[0])
    a.out.mkdir(parents=True, exist_ok=True); tmp = a.out / 'limit.tmp'; tmp.write_text(json.dumps(out, indent=1)); tmp.rename(a.out / 'limit.json'); print(json.dumps(out))


def check(a):
    """What the operations do to the points of labelled objects (diagnosis on a few frames, sets nothing)."""
    from pcdet.utils import common_utils
    c = make(common_utils.create_logger(None, rank=0), a.seed, a.out); keep = {}; tot = {t: np.zeros((2, 5)) for t in TIMES}
    for i in list(range(700, len(c.ds), len(c.ds) // 10))[:10]:
        info = c.ds.infos[i]; S_now = np.linalg.inv(np.asarray(info['pose'])); now = c.ds._tracked_boxes(info, S_now); f, box, speed, ego = B.frame_truth(c, i); t0 = time.time()
        for t in TIMES:
            _, part = c.parts(info, t)
            for o, x in neighbours(c.ds, info, TIMES[t]).items():
                p, q, moved, drop, gone = part[o]
                for tid, b in c.ds._tracked_boxes(x, S_now).items():
                    y = now.get(tid); m = in_box(p, b, 0.0)[0]
                    if y is None or not m.any():
                        continue
                    on = in_box(q[m], y, 0.3)[0]; tot[t][int(np.hypot(*(b[:2] - y[:2])) > 1.0)] += [m.sum(), gone[m].sum(), (moved[m] & on).sum(), (drop | gone | moved)[m].sum(), ((drop | gone)[m] & ~moved[m]).sum()]
        t1 = time.time(); keep[f] = dict(c.build(info), box=box, speed=speed, ego=ego); print('%s  parts %.1f s, build %.1f s, detections %d, points in the input %s' % (f[-30:], t1 - t0, time.time() - t1, len(c.det[f][0]), {k: int(inside(v, c.shift, c.pcr).sum()) for k, v in keep[f].items() if k in ARMS}), flush=True)
    for t in TIMES:
        for g, v in zip(('standing', 'moving'), tot[t]):
            print('%s, %s objects: %d neighbouring points; seen through %.3f, moved onto the true present box %.3f, taken from where they were %.3f, lost %.3f' % ((t, g, v[0]) + tuple(v[1:] / v[0])))
    pickle.dump({f: {k: (x[:, :3] if k in ARMS else x) for k, x in v.items()} for f, v in keep.items()}, open(a.out / ('clouds_%d.pkl' % a.seed), 'wb'))


def run(a, make=make, names=ARMS, tag='item187'):
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from torch.utils.data import DataLoader
    from analysis.item179_activations import in_boxes, load_cfg
    logger, t0 = common_utils.create_logger(None, rank=0), time.time(); cfg = load_cfg(PAIRS['n2w']['cfg']); c = make(logger, a.seed, a.out, a.stride, a.start, a.limit); name = 'run_%d_%d' % (a.seed, a.start)
    part, det = a.out / (name + '.part.pkl'), PAIRS['n2w']['det']['ACC', a.seed]; same = dict(stride=a.stride, start=a.start, batch=a.batch, limit=a.limit, seed=a.seed, det=det, q=[round(float(x), 6) for x in c.q], c=c.c)
    st = load_part(part, **same) or dict(same=same, k=0, rec={x: {} for x in names}, gt={}, cars=[], vox=[]); total = len(c); c.idx = c.idx[st['k'] * a.batch:]; logger.info('[%s] starts at batch %d, c %s' % (tag, st['k'], c.c))
    m = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=c.ds); m.load_params_from_file(filename=det[0], logger=logger, to_cpu=False); m.cuda().eval()
    shift = torch.tensor(c.shift, dtype=torch.float32).cuda(); low, size = torch.tensor(c.pcr[:3]).cuda().float(), torch.tensor([0.1, 0.1, 0.15]).cuda()
    with torch.no_grad():
        for k, arms in enumerate(DataLoader(c, batch_size=a.batch, shuffle=False, num_workers=a.workers, collate_fn=c.collate, prefetch_factor=1), st['k']):
            for d in arms:
                load_data_to_gpu(d); assert list(d['frame_id']) == list(arms[0]['frame_id'])
            for b, i in enumerate(B.frame_indices(arms[0]['item179_index'])):
                f, box, speed, ego = B.frame_truth(c, i); assert f == arms[0]['frame_id'][b]; st['gt'][f] = (box, speed, ego); g = torch.tensor(box).cuda(); g[:, :3] += shift; cols = [g[:, :2].norm(dim=1)]; vox = []
                for d in arms:
                    p = d['points'][d['points'][:, 0] == b][:, 1:4]; p = p[(p[:, 2] >= c.pcr[2]) & (p[:, 2] < c.pcr[5])]; vox.append(B.count_voxels(p, low, size)); cols.append(in_boxes(p, g, 0.0, 0.0).sum(1).float())
                st['vox'].append(vox); st['cars'].append(torch.stack(cols, 1).cpu().numpy())
            for x, d in zip(names, arms):
                for q in c.ds.generate_prediction_dicts(d, m(d)[0], cfg.CLASS_NAMES):
                    w = q['name'] == 'Car'; st['rec'][x][q['frame_id']] = (q['boxes_lidar'][w].astype(np.float32), q['score'][w].astype(np.float32))
            if k == 9:
                logger.info('[%s] S gives the stored detections on %d frames, largest score difference %.4f' % (tag, len(st['gt']), B.same_detections(st['rec']['S'], saved(det[1], set(st['gt'])))))
            if k % 50 == 49:
                st['k'] = k + 1; save_part(part, st); logger.info('[%s] %d/%d frames, %.0f min' % (tag, len(st['gt']), total, (time.time() - t0) / 60))
    pickle.dump(st, open(a.out / (name + '.pkl'), 'wb')); part.unlink(missing_ok=True); logger.info('[%s] done, %d frames, %.0f min' % (tag, len(st['gt']), (time.time() - t0) / 60))


def saved(path, keep):
    return {r['frame_id']: (r['boxes_lidar'][r['name'] == 'Car'].astype(np.float32), r['score'][r['name'] == 'Car']) for r in pickle.load(open(TOOLS.parent / 'output' / path, 'rb')) if r['frame_id'] in keep}


def read(a, names=ARMS):
    import item182_waymo_gap_by_car as I
    import waymo_target_residual as W
    ap, cred, seeds = {}, {}, [s for s in (666, 667) if list(a.out.glob('run_%d_?.pkl' % s))]
    for s in seeds:
        files = [pickle.load(open(f, 'rb')) for f in sorted(a.out.glob('run_%d_?.pkl' % s))]; arms = [x for x in names if all(x in d['rec'] for d in files)]; gt = {k: v for d in files for k, v in d['gt'].items()}; rec = {x: {k: v for d in files for k, v in d['rec'][x].items()} for x in arms}
        fids = list(gt); cars, vox = np.concatenate([y for d in files for y in d['cars']]), np.array([v for d in files for v in d['vox']]); off = np.concatenate([[0], np.cumsum([len(gt[f][0]) for f in fids])]); n = off[-1]; rec['stored'] = saved(PAIRS['n2w']['det']['ACC', s][1], set(fids))
        r, speed = [np.concatenate(x) for x in ([np.hypot(gt[f][0][:, 0], gt[f][0][:, 1]) for f in fids], [gt[f][1] for f in fids])]; ego = np.concatenate([[gt[f][2]] * len(gt[f][0]) for f in fids])
        G = {'all': r >= 0, '0-20 m': r < 20, '20-35 m': (r >= 20) & (r < 35), '35-50 m': (r >= 35) & (r < 50), '50+ m': r >= 50, 'standing': speed <= MOVING, 'moving': speed > MOVING, 'sensor < 1 m': ego < 1, 'sensor 1-5 m': (ego >= 1) & (ego < 5), 'sensor >= 5 m': ego >= 5}
        print('seed %d: %d frames, %d cars, c %s\n| input | voxels | over the cap, %% | points per standing / moving / 50+ m car with 5 or more in S |\n|---|---|---|---|' % (s, len(fids), n, files[0]['same']['c']))
        for j, x in enumerate(names):
            print('| %s | %.0f | %.1f | %s |' % (x, vox[:, j].mean(), 100 * (vox[:, j] > B.CAP).mean(), ' / '.join('%.0f' % cars[G[g] & (cars[:, 1] >= 5), j + 1].mean() for g in ('standing', 'moving', '50+ m'))))
        for x, v in rec.items():
            for thr in (0.7, 0.5):
                own = np.concatenate([np.where(m >= 0, m + off[j], -1) for j, f in enumerate(fids) for m in [W.greedy_match(gt[f][0], v[f][0], v[f][1], thr)[0]]]); sc = np.concatenate([v[f][1] for f in fids]); tp = own >= 0
                ap[x, s, thr] = I.ap_r40(sc, tp, n); e = np.zeros(n); e[own[tp]] = I.interpolated_credit(sc, tp, n)[tp]; cred[x, s, thr] = {g: 100 * e[m].sum() / n for g, m in G.items()}
    two = lambda f: ' / '.join('%+.2f' % f(s) for s in seeds)  # noqa: E731
    for thr in (0.7, 0.5):
        print('\n# Car BEV AP at IoU %.1f, seeds %s\n| input | AP | minus S |\n|---|---|---|' % (thr, seeds)); print('\n'.join('| %s | %s | %s |' % (x, ' / '.join('%.2f' % ap[x, s, thr] for s in seeds), two(lambda s: ap[x, s, thr] - ap['S', s, thr])) for x in rec))
        print('\nBy car, contributions in AP minus S\n| cars | %s |\n|%s' % (' | '.join(arms[1:]), '---|' * len(arms)))
        for g in G:
            print('| %s | %s |' % (g, ' | '.join(two(lambda s: cred[x, s, thr][g] - cred['S', s, thr][g]) for x in arms[1:])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['frames', 'limit', 'check', 'run', 'read']); p.add_argument('--out', type=Path, default=Path('/storage/item187')); p.add_argument('--seed', type=int, default=666); p.add_argument('--stride', type=int, default=4); p.add_argument('--start', type=int, default=0)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--workers', type=int, default=11); p.add_argument('--limit', type=int, default=None); a = p.parse_args(); sys.path.insert(0, str(TOOLS / 'analysis')); {'frames': frames, 'limit': limit, 'check': check, 'run': run, 'read': read}[a.mode](a)
