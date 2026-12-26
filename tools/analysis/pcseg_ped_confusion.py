"""Where the S3 segmentation rows lose pedestrian (and car) points, and whether the class difference at equal points
remains at equal distance or equal number of scan lines (experiments_md episodes/20261225_18 §3; ANALYSIS, reads target
labels). No model runs here: the recorded cone matrices of tools/test_seg.py and the per-point predictions stored by
pcseg_dump_predictions.py (20261219_03).

  reading 1  the IoU term reference - arm split into misses and false positives: with IoU = T / (G + F) (G the class's
             ground-truth points, equal in both rows), the change of T alone and of F alone, averaged over the two orders
             of replacement. The parts add up to the term.
  reading 2  the increase of the misses by predicted class group, in percent of the class's ground-truth points.
  reading 3  per-object recall terms, pedestrian - car, in cells of points bin x distance bin (or x bin of scan lines in
             the box) with at least MIN_CELL objects of both classes, weighted by the pedestrians (D_match), beside the
             same objects compared by points bin alone (D_points).
A term or difference is readable by the S3 rule: |mean of three seeds| >= 2 with every sign the mean's.

Scan lines: Pandar64 = distinct channels of the pandaset_rings cache. PandarGT = its three sectors sweep together, about
SECTOR_STEP deg apart, back and forth (seen in the stored order of a TRAIN frame); every turn of the sweep starts a line.

    python3 analysis/pcseg_ped_confusion.py --part check_lines --out lines_check.json    # TRAIN frames, no labels
    python3 analysis/pcseg_ped_confusion.py --part frames --out frames.json
    python3 analysis/pcseg_ped_confusion.py --read frames.json --out readings.json
With b0d (20261226_02 §3): --same_density --s3_file <s3 readings with b0d> --seg_points <pcseg_points_terms.py --part seg
--same_density> for --part frames; --read takes them from the frames file.
CPU only, from <worktree>/tools.
"""
import argparse
import json
import os
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import pcseg_points_terms as T  # noqa: E402
import pcseg_s3_readings as R  # noqa: E402

CLASSES = {'Pedestrian': 'pedestrian', 'Car': 'car'}
GROUPS = {'static objects': ('vegetation', 'manmade', 'traffic_sign', 'barrier', 'traffic_cone'),
          'two-wheelers': ('bicycle', 'motorcycle'),
          'vehicles': ('car', 'truck', 'bus', 'other_vehicle'),
          'ground': ('road', 'road_marking', 'sidewalk', 'ground', 'driveway'),
          'pedestrian': ('pedestrian',)}
STATIC = 'static objects'
LINE_BINS = ((1, 3), (3, 5), (5, 9), (9, None))             # 1-2, 3-4, 5-8, 9 or more lines
MIN_CELL = 20                                                # objects of each class in a usable cell
COVERAGE = 0.5                                               # share of the pedestrians in usable cells
MOVED = 100                                                  # check 3, points
SEG_POINTS = '/home/koyama/data/pcseg/pred_pts/seg_points_s3.json'
CLASS_TERMS = '/home/koyama/data/pcseg/xtask/seg_class_terms_v1.json'
SECTOR_STEP = 19.83                                          # deg between the sectors' simultaneous rays
TURN = 1.0                                                   # deg back from the extreme = the sweep has turned
LINES_PER_FRAME = (60, 200)                                  # PandarGT, the sector with most: about 130, top rows twice
LINES_CHECK = [('002', 10), ('019', 40), ('035', 10), ('064', 60)]
LINES_CHECK_VAL = [('101', 42), ('101', 43), ('101', 44), ('101', 45)]       # geometry only: near returns, bottom rows


# --- pure helpers (tests/test_pcseg_ped_confusion.py) ---------------------------------------------------------------

def split_term(ref, arm, k):
    """(miss part, false-positive part) of 100 * (IoU_ref - IoU_arm) of class k, from two matrices (rows = GT)."""
    ref, arm = np.asarray(ref, np.float64), np.asarray(arm, np.float64)
    g = ref[k].sum()
    if g <= 0 or g != arm[k].sum():
        raise ValueError('class %d: ground-truth points %s and %s' % (k, g, arm[k].sum()))
    tr, ta = ref[k, k], arm[k, k]
    fr, fa = ref[:, k].sum() - tr, arm[:, k].sum() - ta
    miss = 0.5 * (tr - ta) * (1 / (g + fr) + 1 / (g + fa))
    fp = 0.5 * (tr + ta) * (1 / (g + fr) - 1 / (g + fa))
    return 100 * miss, 100 * fp


def group_ids(names, cls):
    """{group: class indices} without cls itself; every other class in exactly one group."""
    out = {g: [names.index(n) for n in m if n != cls] for g, m in GROUPS.items()}
    out = {g: v for g, v in out.items() if v}
    if sorted(i for v in out.values() for i in v) != [i for i, n in enumerate(names) if n != cls]:
        raise ValueError('the groups do not cover the classes %s' % (names,))
    return out


def group_changes(ref, arm, k, groups):
    """({group: increase of k's points predicted there}, {group: increase of its points predicted k}), 100 / GT_k."""
    d = np.asarray(arm, np.float64) - np.asarray(ref, np.float64)
    g = float(np.asarray(ref)[k].sum())
    return ({n: float(100 * d[k, i].sum() / g) for n, i in groups.items()},
            {n: float(100 * d[i, k].sum() / g) for n, i in groups.items()})


def side_reading(term, miss):
    """Reading 1, per term: lists over the seeds."""
    m, ok = T.readable(term)
    if not ok:
        return 'term not readable', None
    share = float(np.mean(miss)) / m
    return ('misses' if share >= 2 / 3 else 'false positives' if share <= 1 / 3 else 'both'), share


def static_reading(static, total):
    """Reading 2: increases of the misses, lists over the seeds."""
    m, ok = T.readable(static)
    if not ok or m < 0:
        return 'the explanation (poles and trees) is not supported', None
    share = m / float(np.mean(total)) if np.mean(total) > 0 else None
    if share is None:
        return 'only a part of the misses', None
    return ('agrees with the explanation (poles and trees)' if share >= 0.5 else 'only a part of the misses'), share


def matched_difference(ped, car, pb, pm, cb, cm, min_cell=MIN_CELL):
    """ped, car: per-object terms; pb, cb their points bins, pm, cm their second bins (-1 = outside).
    (D_match, D_points on the same objects, share of the pedestrians in usable cells, cells)."""
    ped, car, pb, pm, cb, cm = (np.asarray(x) for x in (ped, car, pb, pm, cb, cm))
    cells = []
    for b in sorted(set(pb[pb >= 0])):
        for m in sorted(set(pm[pm >= 0])):
            p, c = (pb == b) & (pm == m), (cb == b) & (cm == m)
            if p.sum() >= min_cell and c.sum() >= min_cell:
                cells.append((int(b), int(m), p, c))
    if not cells:
        return None, None, 0.0, []
    w = np.array([p.sum() for _, _, p, _ in cells], np.float64)
    d = np.array([ped[p].mean() - car[c].mean() for _, _, p, c in cells])
    wb, db = [], []
    for b in sorted({x[0] for x in cells}):
        p = np.any([x[2] for x in cells if x[0] == b], axis=0)
        c = np.any([x[3] for x in cells if x[0] == b], axis=0)
        wb.append(p.sum())
        db.append(ped[p].mean() - car[c].mean())
    return (float((w * d).sum() / w.sum()), float(np.dot(wb, db) / np.sum(wb)), float(w.sum() / len(ped)),
            [{'points_bin': b, 'second_bin': m, 'pedestrians': int(p.sum()), 'cars': int(c.sum()),
              'difference': float(x)} for (b, m, p, c), x in zip(cells, d)])


def matched_reading(d_match, d_points, coverage):
    """Reading 3, 20261225_18 §3.3: lists over the seeds."""
    if coverage < COVERAGE:
        return 'cannot be read (too few pedestrians in usable cells)'
    p, ok_p = T.readable(d_points)
    if not ok_p:
        return 'no difference to explain'
    m, ok_m = T.readable(d_match)
    if ok_m and np.sign(m) == np.sign(p):
        return 'the difference remains'
    if abs(m) < T.BAR:
        return 'the difference is explained by the matched quantity'
    return 'unclear'


def _scan_lines(az, t, step, amp, turn, gap_ms, speed, slack):
    """3 * (line of the sector) + sector per point (stored order). az deg, t ms. The sector (0 right, 1 middle, 2 left)
    is the one whose ray would bring the common azimuth phi = az - (sector - 1) * step nearest to the running phi, among
    those with |phi| <= amp. Each sector's own azimuth is followed for the turns, because the distance between the
    sectors is not constant: it shrinks to 18.6 deg on the bottom rows, where the middle one sweeps to 12.4 deg
    (VAL 101/43)."""
    n = len(az)
    out = np.zeros(n, np.int64)
    if n == 0:
        return out
    cur = np.zeros(3, np.int64)
    direction = np.zeros(3, np.int64)
    ext, last, last_t = np.zeros(3), np.zeros(3), np.zeros(3)
    ext_i = np.zeros(3, np.int64)
    seen = np.zeros(3, np.int64)
    sector = np.zeros(n, np.int64)
    phi = 0.0
    for i in range(n):
        k, best = -1, 0.0
        for limited in (1, 0):
            for c in range(3):
                f = az[i] - (c - 1) * step
                if (not limited or abs(f) <= amp) and (k < 0 or abs(f - phi) < abs(best - phi)):
                    k, best = c, f
            if k >= 0:
                break
        phi, sector[i], x = best, k, az[i]
        if not seen[k]:
            seen[k] = 1
            ext[k], ext_i[k] = x, i
        elif t[i] - last_t[k] >= gap_ms and abs(x - last[k]) < speed * (t[i] - last_t[k]) - slack:
            cur[k] += 1                           # silent for so long that the sweep must have turned in between
            direction[k], ext[k], ext_i[k] = 0, x, i
        elif direction[k] == 0:
            if abs(x - ext[k]) > turn:
                direction[k] = 1 if x > ext[k] else -1
                ext[k], ext_i[k] = x, i
        elif (x - ext[k]) * direction[k] >= 0:
            ext[k], ext_i[k] = x, i
        elif (ext[k] - x) * direction[k] > turn:  # turned: everything after the extreme is the next line
            cur[k] += 1
            for j in range(ext_i[k] + 1, i):
                if sector[j] == k:
                    out[j] = 3 * cur[k] + k
            direction[k] = -direction[k]
            ext[k], ext_i[k] = x, i
        last[k], last_t[k] = x, t[i]
        out[i] = 3 * cur[k] + k
    return out


try:
    from numba import njit
    _scan_lines_fast = njit(cache=False)(_scan_lines)
except ImportError:                               # the unit tests run either way
    _scan_lines_fast = _scan_lines


def scan_lines(az, t_ms, step=SECTOR_STEP, amp=14.5, turn=TURN, gap_ms=0.25, speed=50.0, slack=7.0):
    return _scan_lines_fast(np.asarray(az, np.float64), np.asarray(t_ms, np.float64), float(step), float(amp),
                            float(turn), float(gap_ms), float(speed), float(slack))


def lines_per_sector(line):
    """Distinct lines in each of the three sectors."""
    u = np.unique(line)
    return [int((u % 3 == k).sum()) for k in range(3)]


def lines_per_object(inside, line, sectors=False):
    """inside (B, N) bool, line (N,): distinct line ids per box (ids < 0 are not counted). With sectors (PandarGT's
    ids), the most lines of any one sector: a box across a sector border is not counted twice."""
    line = np.asarray(line)
    ids = [np.unique(line[m & (line >= 0)]) for m in np.asarray(inside, bool)]
    return np.array([max(int((u % 3 == k).sum()) for k in range(3)) if sectors else len(u) for u in ids], dtype=np.int64)


# --- data -------------------------------------------------------------------------------------------------------------

def recorded(names, s3_file=T.S3_FILE, same_density=False):
    """{(row, seed): recorded cone matrix}, rows named as in pcseg_points_terms."""
    out = {}
    for (row, seed), (_, _, d) in T.s3_checkpoints(s3_file, same_density).items():
        m = R.load_test_seg(d)
        if m is None or m['cone'].shape != (len(names),) * 2:
            raise ValueError('%s: no complete cone matrix' % d)
        out[(row, seed)] = m['cone']
    return out


def check_class_terms(mats, names):
    """Check 1: the per-class IoU terms of 20261212_03 come back. Returns the largest difference."""
    d = json.load(open(CLASS_TERMS))
    if d['names'] != names:
        raise ValueError('class order')
    worst = 0.0
    for arm, ref in T.TERMS.items():
        for n, v in d['terms']['term_' + arm].items():
            if n == '_of':
                continue
            mine = [100 * (R.per_class(mats[(ref, s)], names)[n] - R.per_class(mats[(arm, s)], names)[n])
                    for s in T.SEEDS]
            worst = max(worst, float(np.max(np.abs(np.subtract(mine, v['values'])))))
    return worst


_cache = {}


def gt_angles(root, seq, frame):
    """PandarGT's azimuth, elevation (deg) and time (ms) per point, stored order, about the sensor AT EACH POINT'S TIME.
    With the frame's one pose the ego motion during the scan shifts near points by up to some degrees, and the three
    sectors no longer look equally far apart (TRAIN frames 019/40, 064/60)."""
    from pcseg_render_common import load_models, raw_frame
    from pcseg.render import PoseTrack, angles_deg
    if 'origin' not in _cache:
        _cache['origin'] = np.asarray(load_models()['pandargt']['origin'], np.float64)
    if seq not in _cache:
        _cache[seq] = PoseTrack(root, seq)
    xyz, t, _ = raw_frame(seq, frame, 1)
    az, el, _ = angles_deg(_cache[seq].ego_at(xyz, t) - _cache['origin'])
    return az, el, (t - t.min()) * 1e3


def line_ids(dev, root, seq, frame, n_points):
    """Line id per point of read_frame's cloud."""
    from pcseg_render_common import ring_channels
    if dev == 0:
        return ring_channels(seq, frame, n_points)
    az, _, t_ms = gt_angles(root, seq, frame)
    if len(az) != n_points:
        raise ValueError('%s/%02d: %d angles for %d points' % (seq, frame, len(az), n_points))
    line = scan_lines(az, t_ms)
    if not LINES_PER_FRAME[0] <= max(lines_per_sector(line)) <= LINES_PER_FRAME[1]:
        raise RuntimeError('%s/%02d: scan lines per sector %s' % (seq, frame, lines_per_sector(line)))
    return line


def part_check_lines(a):
    """PandarGT lines of TRAIN frames (and four VAL frames that broke an earlier count): the elevation spread inside one line within 1 deg of azimuth, against the spacing
    of the lines that cross the same degree. Reads no label."""
    from pcseg_render_common import ROOT, split
    train = split('train')
    res = []
    if not {s for s, _ in LINES_CHECK} <= set(train):
        raise ValueError('LINES_CHECK holds sequences outside TRAIN')
    for seq, f in LINES_CHECK + LINES_CHECK_VAL:
        az, el, _ = gt_angles(ROOT, seq, f)
        line = line_ids(1, ROOT, seq, f, len(az))
        spread, step, crossing = [], [], []
        for c in (-25, -20, -15, -5, 0, 5, 15, 20, 25):
            m = np.abs(az - c) < 0.5
            med = []
            for k in np.unique(line[m]):
                e = el[m & (line == k)]
                if len(e) >= 4:
                    spread.append(float(np.percentile(e, 90) - np.percentile(e, 10)))
                    med.append(float(np.median(e)))
            crossing.append(len(med))
            step.extend(np.abs(np.diff(np.sort(med))).tolist())
        res.append({'seq': seq, 'frame': f, 'points': len(az), 'lines': lines_per_sector(line), 'crossings': crossing,
                    'spread_pct_50_90_99': np.percentile(spread, [50, 90, 99]).tolist(),
                    'step_pct_10_50_90': np.percentile(step, [10, 50, 90]).tolist()})
        print(json.dumps(res[-1]), flush=True)
    json.dump({'frames': res}, open(a.out, 'w'), indent=1)


def part_frames(a):
    import pandaset_eval_protocols as P
    import train_seg
    from pcdet.datasets.pandaset.pandaset_dataset import fov_mask
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from pcseg.class_map import build_class_map
    from pcseg.engine import cone_mask
    from pcseg.losses_metrics import ConfusionMatrix
    from pcseg_dump_predictions import frame_file
    ckpts, device = T.s3_checkpoints(a.s3_file, a.same_density), T.seg_rows(a.same_density)
    names = R.class_names(T.SEG_CFG[0])
    if names != R.class_names(T.SEG_CFG[1]):
        raise ValueError('class orders differ')
    mats = recorded(names, a.s3_file, a.same_density)
    old = json.load(open(a.seg_points))
    if bool(old.get('same_density', False)) != a.same_density or not old['checks_passed']:
        raise ValueError('%s: not the points file of these rows, or its checks failed' % a.seg_points)
    S = T.setup()
    out = {'names': names, 'checks': {'class_terms_max_difference': check_class_terms(mats, names)},
           'objects': {}, 'raw_predicted_pedestrian': {}, 'moved': {}, 's3_file': a.s3_file,
           'seg_points': a.seg_points, 'same_density': a.same_density}
    ped = names.index('pedestrian')
    for dev in (0, 1):
        cfg = train_seg.load_cfg(T.SEG_CFG[dev])
        cmap = build_class_map(cfg.DATA.CLASS_MAP)
        cone = (float(cfg.EVAL.CONE.FOV_DEG), float(cfg.EVAL.CONE.HEADING_DEG))
        runs = sorted('%s_%s' % k for k in ckpts if device[k[0]] == dev)
        cms = {r: ConfusionMatrix(len(names)) for r in runs}
        raw_fp = {r: np.zeros(64, np.int64) for r in runs}
        obj = {c: {'n_pts': [], 'dist': [], 'lines': []} for c in CLASSES}
        s = S[dev]
        for i, pts, raw, key in T.frames(dev, s):
            lab = cmap(raw)
            m = cone_mask(pts[:, :2], *cone)
            for r in runs:
                p = np.load(os.path.join(a.pred_root, r, frame_file(key))).astype(np.int64)
                cms[r].update(p[m], lab[m])
                raw_fp[r] += np.bincount(raw[m & (p == ped) & (lab != ped)], minlength=64)
            q, f = key.split('/')
            line = line_ids(dev, s['root'], q, int(f), len(pts))
            g = s['gts'][i]
            for c in CLASSES:
                k = T.object_mask(g, c, P.MAP, P.RADIUS, fov_mask)
                if not k.any():
                    continue
                b = g['gt_boxes'][k][:, :7].astype(np.float32)
                inside = np.asarray(points_in_boxes_cpu(pts[:, :3], b), bool)
                obj[c]['n_pts'].extend(int(x) for x in g['n_pts'][k])
                obj[c]['dist'].extend(np.hypot(b[:, 0], b[:, 1]).tolist())
                obj[c]['lines'].extend(lines_per_object(inside, line, sectors=dev == 1).tolist())
        for r in runs:
            row, seed = r.rsplit('_', 1)
            d = np.abs(cms[r].mat - mats[(row, seed)])
            out['moved'][r] = {c: int(d[names.index(n)].sum() + d[:, names.index(n)].sum()) for c, n in CLASSES.items()}
            out['raw_predicted_pedestrian'][r] = raw_fp[r].tolist()
        for c in CLASSES:
            o = old['objects']['dev%d_%s' % (dev, c)]
            same = (o['n_pts'] == obj[c]['n_pts'] and np.allclose(o['dist'], obj[c]['dist'], atol=1e-3))
            n, k = np.asarray(obj[c]['n_pts']), np.asarray(obj[c]['lines'])
            out['checks']['objects_dev%d_%s' % (dev, c)] = bool(same)
            out['checks']['lines_dev%d_%s' % (dev, c)] = bool(((k >= 1) & (k <= n)).all())
            out['checks']['objects_without_a_line_dev%d_%s' % (dev, c)] = int((k < 1).sum())
            out['objects']['dev%d_%s' % (dev, c)] = obj[c]
        print('device %d done' % dev, flush=True)
    c = out['checks']
    out['checks_passed'] = bool(c['class_terms_max_difference'] <= 1e-9
                                and all(v <= MOVED for r in out['moved'].values() for v in r.values())
                                and all(v for k, v in c.items() if k.startswith(('objects_dev', 'lines_dev'))))
    json.dump(out, open(a.out, 'w'))
    print('checks %s; most points moved %d' % (c, max(v for r in out['moved'].values() for v in r.values())))
    if not out['checks_passed']:
        raise SystemExit('checks failed: nothing is read')


# --- reading ----------------------------------------------------------------------------------------------------------

def read(a):
    fr = json.load(open(a.read))
    if not fr.get('checks_passed'):
        raise SystemExit('the frames part did not pass its checks')
    same_density = bool(fr.get('same_density', False))                          # files before b0d: the first rows
    names, seg = fr['names'], json.load(open(fr.get('seg_points', SEG_POINTS)))
    mats = recorded(names, fr.get('s3_file', T.S3_FILE), same_density)
    device, pairs = T.seg_rows(same_density), T.pairs(same_density)
    out = {'checks': fr['checks'], 'sides': {}, 'misses': {}, 'false_positives': {}, 'raw_false_positives': {},
           'matched': {}, 'sampling': {}}
    for name, (arm, ref) in pairs.items():
        for c, n in CLASSES.items():
            k, groups = names.index(n), group_ids(names, n)
            parts = [split_term(mats[(ref, s)], mats[(arm, s)], k) for s in T.SEEDS]
            term = [100 * (R.per_class(mats[(ref, s)], names)[n] - R.per_class(mats[(arm, s)], names)[n])
                    for s in T.SEEDS]
            if max(abs(sum(p) - t) for p, t in zip(parts, term)) > 1e-9:       # check 2
                raise RuntimeError('%s %s: the parts do not add up to the term' % (name, c))
            word, share = side_reading(term, [p[0] for p in parts])
            out['sides'].setdefault(name, {})[c] = {'term': term, 'miss': [p[0] for p in parts],
                                                   'false_positive': [p[1] for p in parts], 'reading': word,
                                                   'miss_share': share}
            ch = [group_changes(mats[(ref, s)], mats[(arm, s)], k, groups) for s in T.SEEDS]
            for what, j in (('misses', 0), ('false_positives', 1)):
                cell = {g: [x[j][g] for x in ch] for g in groups}
                cell['all'] = [sum(x[j].values()) for x in ch]
                diff = np.mean([mats[(arm, s)] - mats[(ref, s)] for s in T.SEEDS], axis=0)
                one = diff[k] if j == 0 else diff[:, k]
                g = float(mats[(ref, T.SEEDS[0])][k].sum())
                out[what].setdefault(name, {})[c] = {
                    'groups': cell, 'readable': {x: T.readable(v) for x, v in cell.items()},
                    'per_class': {m: float(100 * one[i] / g) for i, m in enumerate(names) if m != n}}
            if c == 'Pedestrian':
                w, sh = static_reading(out['misses'][name][c]['groups'][STATIC], out['misses'][name][c]['groups']['all'])
                out['misses'][name][c].update({'reading': w, 'static_share': sh})
        g = float(mats[(ref, T.SEEDS[0])][names.index('pedestrian')].sum())
        raw = [np.subtract(fr['raw_predicted_pedestrian']['%s_%s' % (arm, s)],
                           fr['raw_predicted_pedestrian']['%s_%s' % (ref, s)]) for s in T.SEEDS]
        out['raw_false_positives'][name] = {'building': [float(100 * x[41] / g) for x in raw],
                                           'other static object': [float(100 * x[42] / g) for x in raw]}
        dev = device[arm]
        for what, key, bins in (('distance', 'dist', T.RANGES), ('lines', 'lines', LINE_BINS)):
            dm, dp, cov, cells = [], [], [], []
            for s in T.SEEDS:
                x = {}
                for c in CLASSES:
                    o = fr['objects']['dev%d_%s' % (dev, c)]
                    lab = np.asarray(seg['runs']['%s_%s' % (ref, s)][c]['labelled'])
                    if (lab != np.asarray(seg['runs']['%s_%s' % (arm, s)][c]['labelled'])).any():
                        raise ValueError('labelled points differ between the rows')
                    h = [np.asarray(seg['runs']['%s_%s' % (r, s)][c]['hits']) for r in (ref, arm)]
                    u = lab > 0
                    x[c] = (100 * (h[0] - h[1])[u] / lab[u], T.bin_of(np.asarray(o['n_pts'])[u], T.BINS),
                            T.bin_of(np.asarray(o[key])[u], bins))
                p, q = x['Pedestrian'], x['Car']
                r = matched_difference(p[0], q[0], p[1], p[2], q[1], q[2])
                dm.append(r[0]), dp.append(r[1]), cov.append(r[2]), cells.append(r[3])
            out['matched'].setdefault(name, {})[what] = {
                'd_match': dm, 'd_points': dp, 'coverage': min(cov), 'cells': cells,
                'reading': matched_reading(dm, dp, min(cov))}
    if same_density:
        for c in CLASSES:
            T.parts_add_up({n: out['sides'][n][c]['term'] for n in ('b0-b0d', 'b0d-b1', 'b1')})
    for dev in (0, 1):
        for c in CLASSES:
            o = fr['objects']['dev%d_%s' % (dev, c)]
            b = T.bin_of(o['n_pts'], T.BINS)
            out['sampling']['dev%d_%s' % (dev, c)] = [
                {'objects': int((b == j).sum()), 'distance_p25_50_75': np.percentile(np.asarray(o['dist'])[b == j], [25, 50, 75]).tolist(),
                 'lines_p25_50_75': np.percentile(np.asarray(o['lines'])[b == j], [25, 50, 75]).tolist()}
                for j in range(len(T.BINS))]
    json.dump(out, open(a.out, 'w'), indent=1)
    f = lambda v: 'n.d.' if v is None or None in v else '%+.2f' % np.mean(v)       # noqa: E731
    for arm in pairs:
        for c in CLASSES:
            x = out['sides'][arm][c]
            print('%s %-10s term %s miss %s fp %s -> %s' % (arm, c, f(x['term']), f(x['miss']), f(x['false_positive']),
                                                          x['reading']))
        x = out['misses'][arm]['Pedestrian']
        print('   misses %s -> %s' % ({g: f(v) for g, v in x['groups'].items()}, x['reading']))
        for w, x in out['matched'][arm].items():
            print('   equal points and %s: %s, points only %s, coverage %.2f -> %s' % (
                w, f(x['d_match']), f(x['d_points']), x['coverage'], x['reading']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', choices=('check_lines', 'frames'))
    ap.add_argument('--pred_root', default='/home/koyama/data/pcseg/pred_pts')
    ap.add_argument('--read', metavar='FRAMES_JSON')
    ap.add_argument('--s3_file', default=T.S3_FILE, help='s3 readings that list the checkpoints')
    ap.add_argument('--seg_points', default=SEG_POINTS, help='pcseg_points_terms.py --part seg of the same rows')
    ap.add_argument('--same_density', action='store_true', help='with b0d')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if bool(a.part) == bool(a.read):
        raise SystemExit('give --part or --read')
    if os.path.exists(a.out):
        raise SystemExit('%s exists' % a.out)
    os.chdir(TOOLS)
    if a.read:
        read(a)
    else:
        {'check_lines': part_check_lines, 'frames': part_frames}[a.part](a)


if __name__ == '__main__':
    main()
