"""Item 193 (experiments_md 20261003_05 §5), ANALYSIS (labels align the objects): TRAINING clouds of the factor swap that belongs to accumulation, N->W.

The N->W row of the paper trains on accumulated nuScenes clouds and is scored on single Waymo clouds. Accumulation changes the training clouds in two ways that a
single target cloud does not share: points lie between the scan lines, and surfaces show up that one position of the sensor does not see. Here the Waymo oracle's
own TRAINING clouds get these two properties one after the other, at an unchanged number of points:

    recorded   the stored cloud (the oracle)
    broken     every TOP point drawn again from the accumulated TOP clouds, on SURFACES THAT THE RECORDED CLOUD SCANS, on a line or between two
    surfaces   the same, from EVERY surface of the accumulated TOP clouds

Accumulated: the recorded TOP cloud and the ones before it over the time that the paper's nuScenes rows accumulate (22 sweeps at 20 Hz in Boston, 17 in Singapore, i.e.
1.05 / 0.80 s, drawn per frame by the two platforms' share of the TRAIN split): 10 or 8 past clouds at 10 Hz. Ego motion by the poses, points of a labelled object (every class)
onto its present box, as in the paper's rows. Each labelled object and each 1.5 m range bin of the background keeps its number of recorded TOP points. The side LiDARs'
points stay as recorded in every arm. "Scans" is item 190b's rule: for an object the covered part of its box's faces, for the background the space between two
neighbouring lines that both returned around the point's range. The recorded points themselves are always among the candidates.

One draw per frame, fixed over the epochs, as the oracle's recorded cloud is. Files: OUT/<sequence>/<frame>.npy, int16 (2, n, 3) = (broken, surfaces) in steps of 4 mm, read
by TRAIN_FACTOR_SWAP.ACCUMULATED_TOP (pcdet/datasets/waymo/waymo_factor_swap.py).

    python analysis/item193_accumulated_top.py check --out DIR [--frames 40]      a few frames, against item 190b's functions; writes nothing but the printout
    python analysis/item193_accumulated_top.py make --out DIR [--part 0 --parts 2]      every TRAIN frame of the oracle; goes on where it stopped
    python analysis/item193_accumulated_top.py verify --out DIR      every file is there and has the recorded number of TOP points
"""
import argparse
import pickle
import sys
import time
import zlib
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

import analysis.item190_number_pattern_surface as M  # noqa: E402
import analysis.item190b_faces as F  # noqa: E402

CFG = 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo.yaml'
ARMS = ('broken', 'surfaces')
PAST = ((15695 / 28130, 10), (12435 / 28130, 8))                        # share of the nuScenes TRAIN samples, Waymo clouds before the present one (1.05 s, 0.80 s)
BIN, STEP = 1.5, 0.004                                                  # metres
CELL, HALF = 4.0, 30                                                    # grid of boxes: 60 x 60 cells of 4 m
BOX_REACH = 15.0                                                        # no labelled box reaches further from its centre


def frame_key(frame_id):
    return zlib.crc32(frame_id.encode())


def past_clouds(frame_id):
    return PAST[0][1] if np.random.default_rng([193, frame_key(frame_id)]).random() < PAST[0][0] else PAST[1][1]


def grid_of(boxes, margin):
    """Cell -> the boxes that may hold a point of it, in box order: (start per cell, box indices)."""
    lists = [[] for _ in range((2 * HALF) ** 2)]
    for i, b in enumerate(boxes):
        reach = np.hypot(b[3] / 2 + margin, b[4] / 2 + margin); lo, hi = [np.clip(np.floor((b[:2] + s * reach) / CELL).astype(int) + HALF, 0, 2 * HALF - 1) for s in (-1, 1)]
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                lists[x * 2 * HALF + y].append(i)
    return np.concatenate([[0], np.cumsum([len(v) for v in lists])]).astype(np.int64), np.array([i for v in lists for i in v], np.int64)


@nb.njit(cache=True)
def _claim(p, b, start, items, margin, low, last):
    """Index of the first (or last) box that holds each point, -1 without one. Height from -h/2 - low to h/2 + margin."""
    out = np.full(len(p), -1, np.int64)
    for n in range(len(p)):
        cx = min(max(int(np.floor(p[n, 0] / CELL)) + HALF, 0), 2 * HALF - 1); cy = min(max(int(np.floor(p[n, 1] / CELL)) + HALF, 0), 2 * HALF - 1); c = cx * 2 * HALF + cy
        for k in range(start[c], start[c + 1]):
            i = items[k]; dx, dy, dz = p[n, 0] - b[i, 0], p[n, 1] - b[i, 1], p[n, 2] - b[i, 2]; co, si = np.cos(b[i, 6]), np.sin(b[i, 6])
            if abs(dx * co + dy * si) <= b[i, 3] / 2 + margin and abs(-dx * si + dy * co) <= b[i, 4] / 2 + margin and -b[i, 5] / 2 - low <= dz <= b[i, 5] / 2 + margin:
                out[n] = i
                if not last:
                    break
    return out


def claim(p, boxes, margin=0.0, last=False):
    if not len(boxes) or not len(p):
        return np.full(len(p), -1, np.int64)
    b = np.asarray(boxes, np.float64).reshape(-1, 7); return _claim(np.asarray(p[:, :3], np.float64), b, *grid_of(b, margin), margin, 0.0, last)


def move(p, then, now):
    """motion_compensation.move_points_between_boxes with a grid in place of a pass over the cloud per box."""
    ids = [t for t in then if t in now]
    if not ids:
        return p
    a, b = np.array([then[t] for t in ids]), np.array([now[t] for t in ids]); i = claim(p, a); m = i >= 0; d = p[m].astype(np.float64) - a[i[m], :3]; w = b[i[m], 6] - a[i[m], 6]; co, si = np.cos(w), np.sin(w)
    out = p.copy(); out[m] = np.stack([d[:, 0] * co - d[:, 1] * si, d[:, 0] * si + d[:, 1] * co, d[:, 2]], 1) + b[i[m], :3]; return out


def groups(p, boxes, n_bins):
    """Labelled object (its index) or range bin of the background (len(boxes) + bin), as item 190's groups()."""
    i = claim(p, boxes, 0.1, last=True); return np.where(i >= 0, i, len(boxes) + np.minimum((np.hypot(p[:, 0], p[:, 1]) / BIN).astype(int), n_bins - 1))


@nb.njit(cache=True)
def _between(el, r, col, E, R, tol, min_gap):
    """Whether two neighbouring recorded lines around the point both returned at its azimuth, at ranges around its own (item 190's `phases` is not NaN)."""
    out = np.zeros(len(el), np.bool_)
    for n in range(len(el)):
        k = col[n]
        for j in range(E.shape[0] - 1):
            hi, lo = E[j, k], E[j + 1, k]
            if lo <= el[n] < hi and hi - lo > min_gap:
                a, b = R[j, k], R[j + 1, k]
                if min(a, b) - tol <= r[n] <= max(a, b) + tol:
                    out[n] = True; break
    return out


def scanned(acc, g, one, mine, boxes, maps, cal):
    """Item 190b's `any` for the points of the neighbouring clouds: on a surface that the recorded TOP cloud scans."""
    ext, inc = cal['extrinsic'], np.sort(np.asarray(cal['inclinations'], np.float64)); gaps = F.line_gaps(inc)[::-1]; az, el, r, col = F.view(acc, ext); E, R = [np.asarray(m, np.float64) for m in maps]
    out = np.zeros(len(acc), bool); bg = g >= len(boxes); out[bg] = _between(el[bg], r[bg], col[bg], E, R, M.TOL, M.MIN_GAP); obj = np.flatnonzero(~bg); order, rec = obj[np.argsort(g[obj], kind='stable')], np.argsort(mine, kind='stable')
    cut, cut_rec = np.searchsorted(g[order], np.arange(len(boxes) + 1)), np.searchsorted(mine[rec], np.arange(len(boxes) + 1)); az_rec = F.view(one, ext)[0]
    for n, b in enumerate(boxes):
        i, q = order[cut[n]:cut[n + 1]], rec[cut_rec[n]:cut_rec[n + 1]]
        if len(i) and len(q):
            local, local_rec = F.A.in_box(acc[i], b, 0.1)[1], F.A.in_box(one[q], b, 0.1)[1]
            out[i] = F.common(F.faces(local, b), az[i], local[:, 2], r[i], np.interp(el[i], inc, gaps) * r[i], F.faces(local_rec, b), az_rec[q], local_rec[:, 2])
    return out


class Maker:
    def __init__(self, ds, calib):
        self.ds, self.calib, self.frames = ds, calib, {}; self.n_bins = 80

    def top(self, info, rows=False):
        """xyz of a recorded cloud's TOP points, in the order get_lidar(.., return_top_mask=True) gives them, and with `rows` their row (0 = highest)."""
        from pcdet.datasets.waymo.waymo_rings import top_beam_ids
        raw = self.ds._raw_frame(info); n = int(info['num_points_of_each_lidar'][0]); assert int(np.sum(info['num_points_of_each_lidar'])) == len(raw); raw = raw[:n]; keep = raw[:, 5] == -1
        if not rows:
            return raw[keep, :3]
        cal = self.calib[info['point_cloud']['lidar_sequence']]; return raw[keep, :3], top_beam_ids(raw[:, :3], cal['extrinsic'], cal['inclinations'])[0][keep]

    def cached(self, info):
        """TOP points of a neighbouring cloud; the clouds of the last 12 frames stay in memory."""
        q = info['point_cloud']; key = q['lidar_sequence'], q['sample_idx']
        if key not in self.frames:
            self.frames[key] = self.top(info)
            while len(self.frames) > 12:
                del self.frames[next(iter(self.frames))]
        return self.frames[key]

    def accumulated(self, info):
        """The neighbouring TOP clouds in the present frame, labelled objects on their present boxes; the present boxes; how far the sensor moved."""
        q = info['point_cloud']; index = self.ds._frame_index; S = np.linalg.inv(np.asarray(info['pose'])); now = self.ds._tracked_boxes(info, S); out, moved = [], 0.0
        for o in range(past_clouds(info['frame_id']), 0, -1):                          # oldest first, so that the cache keeps what the next frame needs
            j = index.get((q['lidar_sequence'], q['sample_idx'] - o))
            if j is not None:
                i = self.ds._sweep_infos[j]; T = S @ np.asarray(i['pose']); p = self.cached(i); moved = max(moved, float(np.hypot(*T[:2, 3]))); out.append(move((p @ T[:3, :3].T + T[:3, 3]).astype(np.float32), self.ds._tracked_boxes(i, S), now))
        return np.concatenate(out) if out else np.zeros((0, 3), np.float32), list(now.values()), moved

    def split(self, info):
        """Recorded TOP points, accumulated neighbours, their groups, which neighbours lie on scanned surfaces, the boxes, the sensor's path."""
        one, row = self.top(info, rows=True); acc, boxes, moved = self.accumulated(info); cal = self.calib[info['point_cloud']['lidar_sequence']]; mine, g = groups(one, boxes, self.n_bins), groups(acc, boxes, self.n_bins)
        return one, acc, mine, g, scanned(acc, g, one, mine, boxes, M.line_maps(one, row, cal['extrinsic'], len(cal['inclinations'])), cal) if len(acc) else np.zeros(0, bool), boxes, moved

    def build(self, info):
        one, acc, mine, g, ok, boxes, _ = self.split(info); every, group = np.concatenate([one, acc]), np.concatenate([mine, g]); n = np.bincount(mine, minlength=len(boxes) + self.n_bins); rng = np.random.default_rng([194, frame_key(info['frame_id'])])
        pick = [M.first(i, group, n, rng) for i in (np.flatnonzero(np.concatenate([np.ones(len(one), bool), ok])), np.arange(len(every)))]; assert len(pick[0]) == len(pick[1]) == len(one); return one, [every[i] for i in pick]


def encode(clouds):
    q = np.round(np.stack(clouds) / STEP); assert np.abs(q).max(initial=0) < 32767, 'a point beyond 131 m'; return q.astype(np.int16)


def dataset():
    """The oracle's TRAIN set, indexed over every frame (MAX_SWEEPS 2; the clouds are built here, not by the reader)."""
    import copy
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.utils import common_utils
    from analysis.item179_activations import load_cfg
    c = load_cfg(CFG); b = copy.deepcopy(c.DATA_CONFIG); b.MAX_SWEEPS = 2; assert list(b.SHIFT_COOR) == [0.0, 0.0, 0.0]
    ds = DATASETS[b.DATASET](dataset_cfg=b, class_names=c.CLASS_NAMES, root_path=None, training=True, logger=common_utils.create_logger(None, rank=0), model_ontology=c.get('ONTOLOGY', None)); assert ds._compensate and ds._compensate_classes is None
    return ds


_K = None


def start(ds):
    global _K
    nb.set_num_threads(1); _K = Maker(ds, pickle.load(open(F.A.CALIB, 'rb')))


def path_of(out, info):
    q = info['point_cloud']; return out / q['lidar_sequence'] / ('%04d.npy' % q['sample_idx'])


def _sequence(job):
    out, idx = job; done = 0
    for i in idx:
        info = _K.ds.infos[i]; f = path_of(out, info)
        if f.exists():
            continue
        f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix('.tmp'); v = encode(_K.build(info)[1])
        with open(tmp, 'wb') as h:
            np.save(h, v)
        tmp.rename(f); done += 1
    _K.frames.clear(); return done, len(idx)


def by_sequence(ds):
    seqs = {}
    for i, x in enumerate(ds.infos):
        seqs.setdefault(x['point_cloud']['lidar_sequence'], []).append(i)
    return list(seqs.values())


def make(a):
    from multiprocessing import Pool
    ds = dataset(); start(ds); jobs = [(a.out, v) for v in by_sequence(ds)[a.part::a.parts]]; t0, n, made = time.time(), 0, 0; total = sum(len(v) for _, v in jobs); print('%d sequences, %d frames' % (len(jobs), total), flush=True)
    with Pool(a.workers) as pool:
        for k, (d, m) in enumerate(pool.imap_unordered(_sequence, jobs, chunksize=1)):
            n += m; made += d
            if k % 20 == 0:
                print('%d/%d frames, %d made, %.0f min' % (n, total, made, (time.time() - t0) / 60), flush=True)
    print('done: %d frames, %d made, %.0f min' % (n, made, (time.time() - t0) / 60))


def _shape(job):
    f, i = job; n = np.load(f, mmap_mode='r').shape if f.exists() else None; return n is not None and n[0] == 2 and n[2] == 3 and n[1] == len(_K.top(_K.ds.infos[i]))


def verify(a):
    from multiprocessing import Pool
    ds = dataset(); start(ds); jobs = [(path_of(a.out, x), i) for i, x in enumerate(ds.infos)]
    with Pool(a.workers) as pool:
        ok = np.array(pool.map(_shape, jobs[::a.stride], chunksize=50))
    print('%d of %d files are there with the recorded number of TOP points' % (ok.sum(), len(ok))); assert ok.all()
    missing = [str(f) for f, _ in jobs if not f.exists()]; print('files missing: %d of %d' % (len(missing), len(jobs))); assert not missing, missing[:3]


def heights(p, b):
    m, local = F.A.in_box(p, b, 0.0); return int(m.sum()), len(np.unique(np.floor(local[m, 2] / 0.05)))


def voxels(p):
    p = p[((p >= [-75.2, -75.2, -2]) & (p < [75.2, 75.2, 4])).all(1)]; return len(np.unique(np.floor((p + [75.2, 75.2, 2]) / [0.1, 0.1, 0.15]).astype(np.int64) @ [1, 2000, 4000000]))


def _check(i):
    from pcdet.datasets.motion_compensation import move_points_between_boxes
    info = _K.ds.infos[i]; one, acc, mine, g, ok, boxes, moved = _K.split(info); t0 = time.time(); _, arms = _K.build(info); dt = time.time() - t0; cal = _K.calib[info['point_cloud']['lidar_sequence']]; ext = cal['extrinsic']; out = dict(moved=moved, clouds=past_clouds(info['frame_id']), sec=dt)
    if len(acc):                                                        # the same answers as item 190 / 190b and the paper's compensation
        row = _K.top(info, rows=True)[1]; maps = M.line_maps(one, row, ext); sub = np.random.default_rng(0).choice(len(acc), min(len(acc), 200000), replace=False); ph = M.phases(acc[sub], *maps, ext)
        want = F.face_pools(acc[sub], one, g[sub], mine, boxes, maps, cal, ph)['any']; out['scanned differs'] = int((want != ok[sub]).sum()); out['groups differ'] = int((M.groups(acc[sub], boxes, [0, 0, 0], _K.n_bins) != g[sub]).sum())
        S = np.linalg.inv(np.asarray(info['pose'])); j = _K.ds._frame_index[info['point_cloud']['lidar_sequence'], info['point_cloud']['sample_idx'] - 1]; n = _K.ds._sweep_infos[j]; T = S @ np.asarray(n['pose']); p = (_K.top(n) @ T[:3, :3].T + T[:3, 3]).astype(np.float32); then, now = _K.ds._tracked_boxes(n, S), _K.ds._tracked_boxes(info, S)
        out['moved differs'] = float(np.abs(move_points_between_boxes(p, then, now) - move(p, then, now)).max())
    got = encode(arms) * np.float32(STEP); n_bins = len(boxes) + _K.n_bins; out['rounding'] = float(np.abs(got - np.stack(arms)).max()); out['group counts differ'] = [int((np.bincount(groups(x, boxes, _K.n_bins), minlength=n_bins) != np.bincount(mine, minlength=n_bins)).sum()) for x in arms]
    vehicle = [n == 'Vehicle' for n in info['annos']['name']]; cars = []; out['emptied'] = np.zeros(3, int)
    for b, v in zip(boxes, vehicle):
        h = [heights(x, b) for x in (one,) + tuple(arms)]; out['emptied'] += [h[0][0] > 0, h[0][0] > 0 and h[1][0] == 0, h[0][0] > 0 and h[2][0] == 0]
        if v and h[0][0] >= 5:
            cars.append((float(np.hypot(*b[:2])), h))
    n = np.bincount(mine, minlength=n_bins); w, h = [np.bincount(g[v], minlength=n_bins) + n for v in (~np.zeros(len(g), bool), ok)]; new = np.where(w > 0, 1 - h / np.maximum(w, 1), 0) * n; car = np.zeros(n_bins, bool); car[:len(boxes)] = vehicle
    out['new surface'] = [new[car].sum(), n[car].sum(), new[len(boxes):].sum(), n[len(boxes):].sum()]
    out.update(cars=cars, voxels=[voxels(x) for x in (one,) + tuple(arms)], points=len(one), pool=float(ok.mean()) if len(ok) else 1.0); return out


def check(a):
    from multiprocessing import Pool
    ds = dataset(); start(ds); pick = list(range(13, len(ds.infos), len(ds.infos) // a.frames))[:a.frames]; _K.build(ds.infos[pick[0]])
    with Pool(a.workers) as pool:
        r = pool.map(_check, pick, chunksize=1)
    for k in ('scanned differs', 'groups differ', 'moved differs', 'rounding'):
        print('%s: largest %s over %d frames' % (k, max(d.get(k, 0) for d in r), len(r)))
    print('groups whose number of points changed (float32 rounding at a box or bin edge), broken / surfaces:', np.sum([d['group counts differ'] for d in r], 0)); print('boxes with a TOP point / emptied by broken / by surfaces:', np.sum([d['emptied'] for d in r], 0))
    print('sec per frame %.2f; TOP points %.0f; voxels recorded / broken / surfaces %s; share of the neighbours on scanned surfaces %.2f' % (np.median([d['sec'] for d in r]), np.mean([d['points'] for d in r]), np.mean([d['voxels'] for d in r], 0).round().tolist(), np.mean([d['pool'] for d in r])))
    v = np.sum([d['new surface'] for d in r], 0); print('expected share of the points of `surfaces` on surfaces that the recorded cloud does not scan: vehicles %.2f, background %.2f' % (v[0] / v[1], v[2] / v[3]))
    m = np.array([d['moved'] for d in r]); print('sensor moves: median %.1f m, < 1 m %.2f, >= 5 m %.2f of the frames' % (np.median(m), (m < 1).mean(), (m >= 5).mean()))
    for name, sel in (('all', m >= 0), ('sensor moves >= 5 m', m >= 5)):
        for lo, hi in ((0, 20), (20, 35), (35, 50), (50, 80)):
            c = np.array([h for d, s in zip(r, sel) if s for q, h in d['cars'] if lo <= q < hi], float)
            if len(c):
                print('%s, %g-%g m: %d vehicles; points %s; distinct 5 cm heights %s' % (name, lo, hi, len(c), c[:, :, 0].mean(0).round(1).tolist(), c[:, :, 1].mean(0).round(1).tolist()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['check', 'make', 'verify']); p.add_argument('--out', type=Path, default=Path('/storage/item193/clouds')); p.add_argument('--frames', type=int, default=40); p.add_argument('--workers', type=int, default=8)
    p.add_argument('--part', type=int, default=0); p.add_argument('--parts', type=int, default=1); p.add_argument('--stride', type=int, default=1); a = p.parse_args(); {'check': check, 'make': make, 'verify': verify}[a.mode](a)
