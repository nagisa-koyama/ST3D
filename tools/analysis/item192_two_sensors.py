"""Item 192 (experiments_md 20261003_05 §5), ANALYSIS (labels align the objects and split the points): item 190b's measurement on two more targets, N->P_s (PandaSet's
Pandar64) and N->L_64 (Lyft's 64-line sensor).

Evaluation only. The teachers are those of N->W (nuScenes at 22 / 17 sweeps); the paper's accumulation rule gives the same numbers toward both targets (item 138).
Every arm holds the same number of points per labelled object and per 1.5 m range bin of the background: max(q c, 1) x the recorded points.

    S        the recorded cloud
    on       points on the recorded lines of the surfaces that the recorded cloud scans      on - S    the number
    any      points anywhere between those lines, same surfaces                              any - on  the scan pattern broken
    all      points of any surface                                                           all - any other surfaces
The definitions are item 190b's (surfaces of an object from the faces of its box; background: two neighbouring recorded lines around the point). What is new here is
the reading of the two sensors: the line of every point (caches of item 121 and 20261010_05), the sensor's origin, the neighbouring clouds within +-1.5 s (PandaSet
16 clouds, every second of 10 Hz; Lyft 14, its 5 Hz) with the boxes of every one of them, and q and c, from TRAIN clouds without a label as for Waymo.

    python analysis/item192_two_sensors.py density --out DIR           q and c of both targets (TRAIN clouds)
    python analysis/item192_two_sensors.py check --target p64 --out DIR [--frames 24]
    python analysis/item192_two_sensors.py run --target p64 --out DIR [--stride 2]      both teachers; saves every 25 batches and goes on from there
    python analysis/item192_two_sensors.py read --out DIR
"""
import argparse
import copy
import json
import pickle
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent)); sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import analysis.item190b_faces as F  # noqa: E402
from analysis.item113_rows import CTL  # noqa: E402
from analysis.item184_component_swap import load_part, save_part  # noqa: E402

M, A, B = F.M, F.A, F.B
ARMS, WIDTH, WINDOW = M.ARMS, 1800, 1.55                                 # azimuth columns of 0.2 degrees; seconds
NAME = {'p64': 'N->P_s', 'l64': 'N->L_64'}
RINGS = {'p64': '/home/koyama/data/pandaset_rings/v1', 'l64': '/home/koyama/data/lyft_rings/%s/rings_v2_64beam.pkl'}
DET = {s: B.DET[s][0] for s in (666, 667)}                              # teachers 29354 / 38469, epoch 20
CONTROL = (25743, 'wfdcq75s', 20)                                       # nuScenes, one sweep: its stored detections check the reading of the data
RECORD = {'p64': 7.2801, 'l64': 8.8222}                                 # its Car BEV AP (items 34 and 113), PandaSet by rule A
RADIUS = 75.0                                                            # rule A, PandaSet


# ------------------------------------------------------------------------------------------------ lines of a recorded cloud, any sensor
def view(p, origin):
    """Column (0.2 degrees of azimuth), elevation, range and azimuth about the sensor."""
    q = np.asarray(p, np.float64)[:, :3] - origin; az = np.arctan2(q[:, 1], q[:, 0]); return np.floor((az / (2 * np.pi) % 1.0) * WIDTH).astype(int) % WIDTH, np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])), np.linalg.norm(q, axis=1), az


def line_maps(col, el, r, row, rows=64, width=WIDTH):
    """item190.line_maps for given columns, elevations and ranges: (rows x columns) elevation and range, row 0 highest; an empty cell takes a neighbouring column's value, else NaN."""
    out = []
    for v in (el, r):
        m = np.full((rows, width), np.nan, np.float32); m[row, col] = v
        for s in (1, -1):
            m = np.where(np.isnan(m), np.roll(m, s, 1), m)
        out.append(m)
    return out


def phases(col, el, r, E, R, chunk=40000):
    """item190.phases for given columns, elevations and ranges: elevation between the two recorded lines around a point, NaN where the recorded cloud does not hold both at the point's range."""
    out = np.full(len(el), np.nan)
    for i in range(0, len(el), chunk):
        k, e, d = col[i:i + chunk], el[i:i + chunk], r[i:i + chunk]; up, dn, rup, rdn = E[:-1, k], E[1:, k], R[:-1, k], R[1:, k]
        with np.errstate(invalid='ignore'):
            ok = (dn <= e) & (e < up) & (up - dn > M.MIN_GAP) & (d >= np.fmin(rup, rdn) - M.TOL) & (d <= np.fmax(rup, rdn) + M.TOL)
        j = ok.argmax(0); n = np.arange(len(e)); good = ok[j, n]; out[i:i + chunk][good] = ((e - dn[j, n]) / (up[j, n] - dn[j, n]))[good]
    return out


def face_pools(acc, one, g, mine, boxes, maps, va, vo, levels, ph):
    """item190b.face_pools with the views `va`, `vo` of the two clouds and the lines' nominal elevations (radians, row 0 highest)."""
    gaps, inc = F.line_gaps(levels), np.sort(levels); pool = M.pools(ph); obj = np.flatnonzero(g < len(boxes)); pool['on'][obj] = pool['any'][obj] = False
    order = obj[np.argsort(g[obj], kind='stable')]; cut = np.searchsorted(g[order], np.arange(len(boxes) + 1))
    for n, b in enumerate(boxes):
        i, rec = order[cut[n]:cut[n + 1]], np.flatnonzero(mine == n)
        if not len(i) or not len(rec):
            continue
        col, el, r, az = [x[i] for x in va]; local, local_rec = A.in_box(acc[i], b, 0.1)[1], A.in_box(one[rec], b, 0.1)[1]; gap = np.interp(el, inc, gaps[::-1]) * r
        ok = F.common(F.faces(local, b), az, local[:, 2], r, gap, F.faces(local_rec, b), vo[3][rec], local_rec[:, 2]); pool['any'][i] = ok; pool['on'][i] = ok & (F.to_line(el, r, col, *maps, gaps) < 1 / 8)
    return pool


# ------------------------------------------------------------------------------------------------ the two sensors
def rigid(p, T):
    p = p.copy(); p[:, :3] = (p[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(p.dtype); return p


class Panda:
    def __init__(self, ds, split):
        from pcdet.datasets.pandaset.pandaset_rings import EL, ORIGIN
        self.ds, self.infos, self.levels, self.origin = ds, ds.pandaset_infos, np.radians(EL), np.array([ORIGIN[1], -ORIGIN[0], ORIGIN[2]])      # ego axes (right, forward, up) -> loader axes

    def key(self, i):
        x = self.infos[i]; return '%s/%02d' % (x['sequence'], x['frame_idx'])

    def group(self, i):
        return self.infos[i]['sequence']

    def one(self, i):
        x = self.infos[i]; return self.ds._get_lidar_points(x, self.ds._get_pose(x))

    def rows(self, i, n):
        from pcdet.datasets.pandaset.pandaset_rings import load_cached_labels
        return load_cached_labels(RINGS['p64'], self.infos[i]['sequence'], self.infos[i]['frame_idx'], n), self.levels

    def near(self, i):
        """[(seconds, index)] of the neighbouring clouds."""
        x = self.infos[i]; f = self.ds._frame_index; return [(o / 10, f[x['sequence'], x['frame_idx'] + o]) for o in M.OFFSETS if (x['sequence'], x['frame_idx'] + o) in f]

    def cloud(self, j, i):
        """The cloud j in the vehicle frame of i, by ego motion alone."""
        return self.ds._get_lidar_points(self.infos[j], self.ds._get_pose(self.infos[i]))

    def boxes(self, j, i):
        """track -> box of frame j in the vehicle frame of i."""
        return self.ds._tracked_boxes(self.infos[j], self.ds._get_pose(self.infos[i]))

    def moved(self, j, i):
        a, b = [np.array([self.ds._get_pose(self.infos[k])['position'][x] for x in 'xy']) for k in (j, i)]; return float(np.linalg.norm(a - b))

    def feed(self, get):
        self.ds._get_points_with_sweeps = lambda info, pose: get()

    def truth(self, i):
        """(index into the boxes of `names_boxes`, Car boxes, track ids) as rule A scores them: centre within 75 m and at least one point of the sensor."""
        x = self.infos[i]; pose = self.ds._get_pose(x); box, name, _, tid = self.ds._get_annotations(x, pose, return_uuids=True); n = count(self.one(i), box); k = (name == 'Car') & (np.hypot(box[:, 0], box[:, 1]) <= RADIUS) & (n >= 1); return box[k].astype(np.float32), [t for t, u in zip(tid, k) if u]

    def keep(self, box):
        return np.hypot(box[:, 0], box[:, 1]) <= RADIUS


class Lyft:
    origin = np.zeros(3)                                                 # the clouds are in the LiDAR's own frame

    def __init__(self, ds, split):
        from pcdet.datasets.motion_compensation import DevkitSweepCompensator, find_devkit_meta_dir
        self.ds, self.infos = ds, ds.infos; self.track = DevkitSweepCompensator(ds.infos, find_devkit_meta_dir(ds.root_path, 'trainval')); c = self.track; assert len(c.frames) == len(ds.infos)
        d = pickle.load(open(RINGS['l64'] % ('v2_64beam' if split == 'train' else 'v2_64beam_val'), 'rb')); self.cache = d[[k for k in d if k != 'meta'][0]]; self.at = {i: (s, k) for s, o in c.scene_order.items() for k, i in enumerate(o)}      # frames are in the order of the infos

    def key(self, i):
        return Path(self.infos[i]['lidar_path']).stem

    def group(self, i):
        return self.at[i][0]

    def one(self, i):
        return self._raw(i, 1)

    def _raw(self, i, n):
        return type(self.ds).get_lidar_with_sweeps(self.ds, i, n)

    def rows(self, i, n):
        e = self.cache[self.key(i)]; assert e['n'] == n and len(e['counts']) == 64 and sum(e['counts']) == n; return np.repeat(np.arange(64), e['counts']), np.radians(np.asarray(e['lev'], np.float64))

    def near(self, i):
        s, k = self.at[i]; f, o = self.track.frames, self.track.scene_order[s]; return [(f[j]['t'] - f[i]['t'], j) for j in o if j != i and abs(f[j]['t'] - f[i]['t']) <= WINDOW]

    def to(self, j, i):
        return self.track.frames[i]['S'] @ np.linalg.inv(self.track.frames[j]['S'])

    def cloud(self, j, i):
        return rigid(self.ds.remove_ego_points(self._raw(j, 1)), self.to(j, i))      # as the loader's sweeps: without the returns from the vehicle itself

    def boxes(self, j, i):
        return self.track._boxes_in(j, self.track.frames[i]['S'])

    def moved(self, j, i):
        return float(np.linalg.norm(self.to(j, i)[:2, 3]))

    def feed(self, get):
        self.ds.get_lidar_with_sweeps = lambda index, max_sweeps=1: get()

    def truth(self, i):
        x = self.infos[i]; k = np.asarray(x['gt_names']) == 'car'; return np.asarray(x['gt_boxes'])[k][:, :7].astype(np.float32), [t for t, u in zip(self.track.frames[i]['tids'], k) if u]

    def keep(self, box):
        return np.ones(len(box), bool)


SENSOR = {'p64': Panda, 'l64': Lyft}


def count(p, box):
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    return np.asarray(points_in_boxes_cpu(p[:, :3], box[:, :7].astype(np.float32))).sum(1) if len(box) else np.zeros(0, int)      # one row per box


def dataset(target, split, logger):
    """The target set of the paper's scoring of a nuScenes detector (its height shift included), evaluation mode."""
    from pcdet.datasets import __all__ as DATASETS
    from analysis.item179_activations import load_cfg
    c = load_cfg(CTL[target]); b = copy.deepcopy(c.DATA_CONFIG_TAR)
    if split == 'train':
        b.DATA_SPLIT['test'], b.INFO_PATH['test'] = b.DATA_SPLIT['train'], b.INFO_PATH['train']
    ds = DATASETS[b.DATASET](dataset_cfg=b, class_names=c.CLASS_NAMES, root_path=None, training=False, logger=logger, model_ontology=c.get('ONTOLOGY', None)); assert b.get('MAX_SWEEPS', 1) == 1; return ds, SENSOR[target](ds, split), c


# ------------------------------------------------------------------------------------------------ q and c, from TRAIN clouds
def rate_from(nus, tgt, weights=(15695 / 28130, 12435 / 28130)):
    """item186.density_ratio for another target: q per 1.5 m bin from mean points per 5 m bin, 0 to 75 m."""
    q = sum(w * np.asarray(nus[v]) for w, v in zip(weights, B.FRAMES)) / np.asarray(tgt); return np.interp((np.arange(72) + 0.5) * B.BIN, (np.arange(15) + 0.5) * 5.0, q)


_G = None


def _hist(i):
    s, shift, pcr, _, _ = _G; p = s.one(i); p = p[A.inside(p, shift, pcr)]; return np.histogram(np.hypot(p[:, 0] + shift[0], p[:, 1] + shift[1]), np.arange(0, 80, 5))[0]


def _vox(i):
    s, shift, pcr, q, grid = _G; one = s.one(i); return A.occupied(one, [s.cloud(j, i) for _, j in s.near(i)], [A.rate(q, c, True) for c in grid], shift, pcr, i)


def density(a):
    """q = the teacher's training density over the target's; c = the largest factor in steps of 0.05 at which at most 10 % of 100 TRAIN clouds fill more than 150,000 voxels."""
    from multiprocessing import Pool
    from pcdet.utils import common_utils
    global _G
    d = pickle.load(open(B.HIST + 'nuscenes.pkl', 'rb')); nus = {v: np.mean([x[0]['waymo'][n]['V1a'] for x in d[v]], 0) for v, n in B.FRAMES.items()}; known = json.load(open('/storage/item138/nuscenes_direction/item138_nuscenes_direction.json'))['pairs']; out = {}
    for t in SENSOR:
        ds, s, _ = dataset(t, 'train', common_utils.create_logger(None, rank=0)); shift, pcr = list(ds.dataset_cfg.SHIFT_COOR), list(ds.dataset_cfg.POINT_CLOUD_RANGE); rng = np.random.default_rng(192); pick = sorted(rng.choice(len(ds), 300, replace=False).tolist()); grid = [round(x, 2) for x in np.arange(1.0, 0.29, -0.05)]
        _G = (s, shift, pcr, None, grid)
        with Pool(a.workers) as pool:
            h = np.mean(pool.map(_hist, pick, chunksize=4), 0)
        q = rate_from(nus, h); _G = (s, shift, pcr, q, grid); some = sorted(rng.choice(pick, 100, replace=False).tolist())
        with Pool(a.workers) as pool:
            v = np.array(pool.map(_vox, some, chunksize=1))
        over = (v > B.CAP).mean(0); ok = [c for c, o in zip(grid, over) if o <= 0.10]; assert ok, over
        was = sum(w * np.array([r for r in known['%s, %s' % (NAME[t], p)]['rows'] if r['N'] == n][0]['ratio']) for w, (p, n) in zip((15695 / 28130, 12435 / 28130), B.FRAMES.items())); now = (sum(w * nus[p] for w, p in zip((15695 / 28130, 12435 / 28130), nus)) / h)[1:14]
        out[t] = dict(q=q.tolist(), c=ok[0], train_points=h.round(1).tolist(), frames=len(pick), over={c: float(o) for c, o in zip(grid, over)}, voxels={c: float(x) for c, x in zip(grid, v.mean(0))}, ratio=now.round(2).tolist(), ratio_item138=was.round(2).tolist())
        print(t, 'c', ok[0], 'ratio per 5 m from 5 m', out[t]['ratio'], 'item 138', out[t]['ratio_item138'], 'over the cap', out[t]['over'], flush=True)
    a.out.mkdir(parents=True, exist_ok=True); tmp = a.out / 'density.tmp'; tmp.write_text(json.dumps(out, indent=1)); tmp.rename(a.out / 'density.json')


# ------------------------------------------------------------------------------------------------ the four clouds of a frame
class Clouds:
    def __init__(self, target, logger, out, idx=None, stride=1, limit=None):
        self.ds, self.s, self.cfg = dataset(target, 'val', logger); d = json.load(open(out / 'density.json'))[target]; self.target, self.q, self.c = target, np.array(d['q']), d['c']
        c = self.ds.dataset_cfg; self.shift, self.pcr = list(c.SHIFT_COOR), list(c.POINT_CLOUD_RANGE); self.idx = list(range(0, len(self.ds), stride))[:limit] if idx is None else list(idx); self.cloud = None; self.s.feed(lambda: self.cloud.copy())

    def __len__(self):
        return len(self.idx)

    def aligned(self, i):
        """The neighbouring clouds in the present frame, every labelled object's points on its present box; the present boxes."""
        from pcdet.datasets.motion_compensation import move_points_between_boxes
        now = self.s.boxes(i, i); out = [move_points_between_boxes(self.s.cloud(j, i), self.s.boxes(j, i), now) for _, j in self.s.near(i)]; return np.concatenate(out), list(now.values())

    def split(self, i):
        raw = self.s.one(i); row, levels = self.s.rows(i, len(raw)); maps = line_maps(*view(raw, self.s.origin)[:3], row); acc, boxes = self.aligned(i); acc = acc[A.inside(acc, self.shift, self.pcr)]; va = view(acc, self.s.origin); ph = phases(*va[:3], *maps); nb = len(self.q); rate = np.maximum(self.q * self.c, 1.0)
        one = raw[A.inside(raw, self.shift, self.pcr)]; g, mine = M.groups(acc, boxes, self.shift, nb), M.groups(one, boxes, self.shift, nb); at = np.array([min(int(np.hypot(b[0] + self.shift[0], b[1] + self.shift[1]) / B.BIN), nb - 1) for b in boxes], int)
        pool = face_pools(acc, one, g, mine, boxes, maps, va, view(one, self.s.origin), levels, ph); return (raw, one, acc, ph, g) + F.draw(pool, g, mine, np.concatenate([rate[at], rate]), np.random.default_rng([192, i, len(one)])) + (boxes, maps)

    def build(self, i):
        raw, one, acc, _, _, pick, fill, _, _ = self.split(i); rng = np.random.default_rng([193, i, len(one)]); return dict({'S': raw}, **{a: rng.permutation(np.concatenate([one[fill], acc[k]])) for a, k in pick.items()})

    def truth(self, i):
        """Car boxes as scored, their speed in m/s (nan: not seen in the next clouds), the sensor's largest displacement among the clouds used."""
        box, tid = self.s.truth(i); near = sorted(self.s.near(i), key=lambda x: abs(abs(x[0]) - 0.3)); speed = np.full(len(box), np.nan)
        for dt, j in near[:2][::-1]:
            b = self.s.boxes(j, i); speed = np.array([np.linalg.norm(b[t][:2] - x[:2]) / abs(dt) if t in b else v for t, x, v in zip(tid, box, speed)])
        return box, speed, max(self.s.moved(j, i) for _, j in near)

    def __getitem__(self, n):
        i, out = self.idx[n], []; v = self.build(i); box = self.truth(i)
        for a in ARMS:
            self.cloud = v[a]; d = self.ds[i]; d['item192_index'] = i; out.append(d)
        return out, (i,) + box

    def collate(self, items):
        return [self.ds.collate_batch(list(x)) for x in zip(*[a for a, _ in items])], [b for _, b in items]


# ------------------------------------------------------------------------------------------------ checks without a detector
_C = None


def _truth(i):
    return _C.s.truth(i)[0]


def _one(i):
    c = _C; raw, one, acc, ph, g, pick, fill, boxes, maps = c.split(i); box, speed, ego = c.truth(i); E = maps[0]; both = ~np.isnan(E[:-1]) & ~np.isnan(E[1:]); cars = []; now = c.s.boxes(i, i)
    for b in box:
        k = int(np.argmin([np.linalg.norm(x[:3] - b[:3]) for x in boxes])); h = [M.heights(one, b)] + [M.heights(np.concatenate([one[fill], acc[v[g[v] == k]]]), b) for v in pick.values()]
        if h[0][0] >= 5:
            cars.append((float(np.hypot(*b[:2])), h))
    from scipy.spatial import cKDTree
    t = cKDTree(one[:, :3]); gap = []
    for dt, j in c.s.near(i):                                            # standing background 8 to 25 m away: how far a neighbouring cloud's points lie from the present cloud
        p = c.s.cloud(j, i); r = np.hypot(p[:, 0], p[:, 1]); p = p[(r > 8) & (r < 25)][::50, :3]; gap.append(np.median(t.query(p)[0]))
    off = [np.linalg.norm(now[k][:2] - b[:2]) for dt, j in c.s.near(i) if abs(dt) < 0.35 for k, b in c.s.boxes(j, i).items() if k in now]
    return dict(i=i, ego=ego, order=float((E[:-1][both] > E[1:][both]).mean()), n=(len(raw), len(one), len(acc), int((~np.isnan(ph)).sum())), hist=np.histogram(ph[~np.isnan(ph)], np.linspace(0, 1, 9))[0], add=dict({a: len(k) for a, k in pick.items()}, filled=len(fill)), cars=cars, gap=(float(np.median(gap)), float(np.max(gap))), still=float(np.mean(np.array(off) < 0.1)) if off else np.nan, near=len(c.s.near(i)), gt=len(box))


def check(a):
    from multiprocessing import Pool
    from pcdet.utils import common_utils
    global _C
    log = common_utils.create_logger(None, rank=0); _C = c = Clouds(a.target, log, a.out); plain = dataset(a.target, 'val', log)[0]; pick = list(range(13, len(c.ds), len(c.ds) // a.frames))[:a.frames]
    for i in pick[:6]:                                                    # the arm S is the sample that the paper's scoring reads
        c.cloud = c.s.one(i); x, y = c.ds[i], plain[i]; assert np.array_equal(x['points'], y['points']) and np.array_equal(x['voxel_coords'], y['voxel_coords']), i
    print('arm S equals the scoring\'s own sample on 6 frames')
    with Pool(a.workers) as pool:
        gt = dict(enumerate(pool.map(_truth, range(len(c.ds)), chunksize=8))); r = pool.map(_one, pick, chunksize=1)
    stored = detections(stored_control(a.target), c); ap = official((stored, gt))[0]; print('control %d, stored detections, scored here: Car BEV %.4f at IoU 0.7; on record %.4f' % (CONTROL[0], ap, RECORD[a.target]), flush=True); assert abs(ap - RECORD[a.target]) < 0.05
    print('%s: %d frames, c %.2f; neighbouring clouds %s; neighbouring lines in order %.4f; median distance of a neighbouring cloud\'s points to the present cloud %.3f m (largest %.3f)' % (NAME[a.target], len(r), c.c, sorted(set(d['near'] for d in r)), np.mean([d['order'] for d in r]), np.median([d['gap'][0] for d in r]), max(d['gap'][1] for d in r)))
    for lo, hi in ((0, 1), (1, 5), (5, 99)):
        x = [d for d in r if lo <= d['ego'] < hi]
        if not x:
            continue
        print('sensor moves %g-%g m: %d frames; points recorded / in range / candidates / between lines %s; phases in eighths %s; drawn %s' % (lo, hi, len(x), np.mean([d['n'] for d in x], 0).round().tolist(), (sum(d['hist'] for d in x) / max(sum(d['hist'].sum() for d in x), 1)).round(3).tolist(), {k: round(float(np.mean([d['add'][k] for d in x]))) for k in ARMS[1:] + ('filled',)}))
        for l, h in ((0, 20), (20, 35), (35, 50), (50, 80)):
            v = np.array([v for d in x for q, v in d['cars'] if l <= q < h], float)
            if len(v):
                print('   %g-%g m: %d cars; points %s; distinct 5 cm heights %s' % (l, h, len(v), dict(zip(ARMS, v[:, :, 0].mean(0).round(1).tolist())), dict(zip(ARMS, v[:, :, 1].mean(0).round(1).tolist()))))


# ------------------------------------------------------------------------------------------------ detectors and scores
def stored_control(target):
    from analysis.item113_rows import result_pkl
    return pickle.load(open(result_pkl('C', 'ctl_' + target, 666, CONTROL[0], CONTROL[2], CTL[target], 'none'), 'rb'))


def detections(annos, c):
    """Stored detections (one entry per val frame, in the order of the set) -> index: (Car boxes, scores)."""
    assert len(annos) == len(c.ds); return {i: cars(r, c.s) for i, r in enumerate(annos)}


def cars(r, s):
    k = np.asarray(r['name']) == 'Car'; box, sc = np.asarray(r['boxes_lidar'])[k][:, :7].astype(np.float32), np.asarray(r['score'])[k].astype(np.float32); m = s.keep(box); return box[m], sc[m]


_EV = None


def official(job):
    """Car BEV AP at IoU 0.7 and 0.5 by the evaluator of the paper's tables (run on the CPU), for boxes and detections that `truth` and `cars` have already filtered."""
    global _EV
    from kitti_eval_cpu import load_official_eval
    from pandaset_eval_protocols import ap_at_loose_iou
    from pcdet.datasets.kitti import kitti_utils
    rec, gt = job; _EV = _EV or load_official_eval(); name = lambda b: np.array(['Car'] * len(b), dtype='<U10')  # noqa: E731
    g, d = [dict(gt_boxes=gt[i].copy(), gt_names=name(gt[i])) for i in gt], [dict(boxes_lidar=rec[i][0].copy(), name=name(rec[i][0]), score=rec[i][1].copy()) for i in gt]
    kitti_utils.transform_annotations_to_kitti_format(d, map_name_to_kitti={'Car': 'Car'}); kitti_utils.transform_annotations_to_kitti_format(g, map_name_to_kitti={'Car': 'Car'}, info_with_fakelidar=False)
    for x in g:
        x['occluded'] = np.zeros(len(x['name']), int)
    text, ap = _EV.get_official_eval_result(g, d, ['Car']); return float(ap['Car_bev/moderate_R40']), ap_at_loose_iou(text)[0]


def shares(rec, gt, thr):
    """Per labelled car its share of the AP (AP points), for the split by distance and motion. Their sum lies up to one recall point (2.5 % of the cars) off `official`'s AP."""
    import item182_waymo_gap_by_car as I
    import waymo_target_residual as W
    ids = list(gt); off = np.concatenate([[0], np.cumsum([len(gt[i]) for i in ids])]); n = int(off[-1]); own = np.concatenate([np.where(m >= 0, m + off[j], -1) for j, i in enumerate(ids) for m in [W.greedy_match(gt[i], rec[i][0], rec[i][1], thr)[0]]]); sc = np.concatenate([rec[i][1] for i in ids]); tp = own >= 0
    e = np.zeros(n); e[own[tp]] = I.interpolated_credit(sc, tp, n)[tp]; return 100 * e / n


def run(a):
    import glob
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from torch.utils.data import DataLoader
    log, t0 = common_utils.create_logger(None, rank=0), time.time(); c = Clouds(a.target, log, a.out, stride=a.stride, limit=a.limit); part = a.out / ('run_%s.part.pkl' % a.target); same = dict(target=a.target, stride=a.stride, batch=a.batch, limit=a.limit, det=DET, c=c.c, q=[round(float(x), 6) for x in c.q])
    st = load_part(part, **same) or dict(same=same, k=0, rec={(s, x): {} for s in DET for x in ARMS}, gt={}, cars={}, vox=[]); total = len(c); c.idx = c.idx[st['k'] * a.batch:]; log.info('[item192] %s starts at batch %d, %d frames, c %.2f' % (a.target, st['k'], total, c.c)); nets = {}

    def net(path):
        m = build_network(model_cfg=c.cfg.MODEL, num_class=len(c.cfg.CLASS_NAMES), dataset=c.ds); m.load_params_from_file(filename=path, logger=log, to_cpu=False); return m.cuda().eval()
    for s, p in DET.items():
        nets[s] = net(p)
    ctl, stored = None, None
    if st['k'] == 0:
        p = glob.glob('/storage/wandb/run-*-%s/files/ckpt/checkpoint_epoch_%d.pth' % CONTROL[1:]); assert len(p) == 1, p; ctl, stored = net(p[0]), detections(stored_control(a.target), c)
    shift = torch.tensor(c.shift, dtype=torch.float32).cuda(); low, size = torch.tensor(c.pcr[:3]).cuda().float(), torch.tensor([0.1, 0.1, 0.15]).cuda()
    from analysis.item179_activations import in_boxes
    with torch.no_grad():
        for k, (arms, info) in enumerate(DataLoader(c, batch_size=a.batch, shuffle=False, num_workers=a.workers, collate_fn=c.collate, prefetch_factor=1), st['k']):
            for d in arms:
                load_data_to_gpu(d)
            for b, (i, box, speed, ego) in enumerate(info):
                assert i == B.frame_indices(arms[0]['item192_index'])[b]; st['gt'][i] = (box, speed, ego); g = torch.tensor(box).cuda(); g[:, :3] += shift; n, vox = [g[:, :2].norm(dim=1)], []
                for d in arms:
                    p = d['points'][d['points'][:, 0] == b][:, 1:4]; p = p[(p[:, 2] >= c.pcr[2]) & (p[:, 2] < c.pcr[5])]; vox.append(B.count_voxels(p, low, size)); n.append(in_boxes(p, g, 0.0, 0.0).sum(1).float())
                st['vox'].append(vox); st['cars'][i] = torch.stack(n, 1).cpu().numpy()
            todo = [(st['rec'][s, x], nets[s], d) for s in DET for x, d in zip(ARMS, arms)] + ([({}, ctl, arms[0])] if ctl is not None else [])
            for rec, m, d in todo:
                for (i, _, _, _), q in zip(info, c.ds.generate_prediction_dicts(d, m(dict(d))[0], c.cfg.CLASS_NAMES)):
                    rec[i] = cars(q, c.s)
                if m is ctl:
                    B.same_detections(rec, stored)                       # raises when the control does not give its stored detections
            if k == 9 and ctl is not None:
                log.info('[item192] control %d gives its stored detections on %d frames' % (CONTROL[0], len(st['gt']))); ctl = None
            if k % 25 == 24:
                st['k'] = k + 1; save_part(part, st); log.info('[item192] %s %d/%d frames, %.0f min' % (a.target, len(st['gt']), total, (time.time() - t0) / 60))
    pickle.dump(st, open(a.out / ('run_%s.pkl' % a.target), 'wb')); part.unlink(missing_ok=True); log.info('[item192] %s done, %d frames, %.0f min' % (a.target, len(st['gt']), (time.time() - t0) / 60))


STEPS = (('N, the number', 'on', 'S'), ('P, pattern broken', 'any', 'on'), ('V, other surfaces', 'all', 'any'))


def read(a):
    from multiprocessing import Pool
    for t in SENSOR:
        f = a.out / ('run_%s.pkl' % t)
        if not f.exists():
            continue
        d = pickle.load(open(f, 'rb')); gt = {i: v[0] for i, v in d['gt'].items()}; r, speed = [np.concatenate(x) for x in ([np.hypot(b[:, 0], b[:, 1]) for b in gt.values()], [v[1] for v in d['gt'].values()])]; ego = np.concatenate([[v[2]] * len(v[0]) for v in d['gt'].values()]); n = np.concatenate([d['cars'][i] for i in gt]); vox = np.array(d['vox'])
        G = {'all': r >= 0, '0-20 m': r < 20, '20-35 m': (r >= 20) & (r < 35), '35-50 m': (r >= 35) & (r < 50), '50+ m': r >= 50, 'standing': speed <= B.MOVING, 'moving': speed > B.MOVING, 'sensor < 1 m': ego < 1, 'sensor 1-5 m': (ego >= 1) & (ego < 5), 'sensor >= 5 m': ego >= 5}
        print('\n## %s: %d frames, %d cars, c %.2f\n| input | voxels | over the cap, %% | points per car with 5 or more in S: 0-20 / 20-35 / 35-50 / 50+ m |\n|---|---|---|---|' % (NAME[t], len(gt), len(r), d['same']['c']))
        for j, x in enumerate(ARMS):
            print('| %s | %.0f | %.1f | %s |' % (x, vox[:, j].mean(), 100 * (vox[:, j] > B.CAP).mean(), ' / '.join('%.0f' % n[G[g] & (n[:, 1] >= 5), j + 1].mean() for g in ('0-20 m', '20-35 m', '35-50 m', '50+ m'))))
        with Pool(min(a.workers, 8)) as pool:
            ap = dict(zip(d['rec'], pool.map(official, [(rec, gt) for rec in d['rec'].values()], chunksize=1)))
        for j, thr in enumerate((0.7, 0.5)):
            v = {k: (ap[k][j], shares(rec, gt, thr)) for k, rec in d['rec'].items()}; two = lambda f: ' / '.join('%+.2f' % f(s) for s in DET)  # noqa: E731
            print('\n# %s, Car BEV AP at IoU %.1f, seeds 666 / 667\n| input | AP | minus S |\n|---|---|---|' % (NAME[t], thr)); print('\n'.join('| %s | %s | %s |' % (x, ' / '.join('%.2f' % v[s, x][0] for s in DET), two(lambda s: v[s, x][0] - v[s, 'S'][0])) for x in ARMS))
            print('\n| step | AP | %s |\n|---|---|%s' % (' | '.join(G), '---|' * len(G)))
            for name, hi, lo in STEPS:
                print('| %s | %s | %s |' % (name, two(lambda s: v[s, hi][0] - v[s, lo][0]), ' | '.join(two(lambda s: (v[s, hi][1] - v[s, lo][1])[m].sum()) for m in G.values())))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['density', 'check', 'run', 'read']); p.add_argument('--target', choices=list(SENSOR)); p.add_argument('--out', type=Path, default=Path('/storage/item192')); p.add_argument('--stride', type=int, default=1)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--workers', type=int, default=11); p.add_argument('--limit', type=int, default=None); p.add_argument('--frames', type=int, default=24); a = p.parse_args(); {'density': density, 'check': check, 'run': run, 'read': read}[a.mode](a)
