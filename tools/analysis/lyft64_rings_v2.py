"""Lyft-64 ring recovery v2: development, diagnosis and the CPU gate (experiments_md T05 §5, the Lyft-64 lattice term;
v1 and the gate: 20261010_07). CPU only; anything over about a minute runs as a Slurm CPU job.

  frames  - the development frame set, written once: the 30 moving 64-beam frames of v1's start-azimuth scan
            (startscan64_20261010.json) and the 200 64-beam frames of v1's gate at seed 202 (gate_20261010.json),
            each with the previous sweep's transform from the infos and the NEXT sweep's transform from Lyft's raw
            sample_data / ego_pose / calibrated_sensor tables (label-free). No other frame is read.
  diag    - v1 against v2 on the development set: exact ring count, count distribution, far purity, G1 swing, s / frame.
  gate    - v1's gate (lyft_deskew_rings.gate, 20261010_07 §4) with its metric code unchanged, the 64-beam platform run
            through v2. The frame draw replays v1's random stream exactly (the 40-beam draw and its two phase draws per
            frame come first), so --seed 202 reproduces v1's 64-beam frames; a new --seed draws fresh frames.

Usage (from ST3D/tools, inside the container):
  python3 analysis/lyft64_rings_v2.py frames --out /home/koyama/data/lyft_rings/v2_dev/frames_dev.pkl
  python3 analysis/lyft64_rings_v2.py diag --frames /home/koyama/data/lyft_rings/v2_dev/frames_dev.pkl --out ...json
  python3 analysis/lyft64_rings_v2.py gate --seed <new> --out ...json
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # tools/, for _init_path
import _init_path  # noqa: F401,E402  (the live pcdet, never the image's; tests/test_pcdet_import_order.py)
from pcdet.datasets.lyft import lyft_rings as lr  # noqa: E402
from pcdet.datasets.lyft import lyft_rings_v2 as lr2  # noqa: E402
import lyft_deskew_rings as v1tool  # noqa: E402

ROOT = v1tool.ROOT
RAW = ROOT + 'data/'
DEV = '/home/koyama/data/lyft_rings/v2_dev/'
STARTSCAN = '/home/koyama/data/lyft_rings/startscan64_20261010.json'


def quat_matrix(q):
    w, x, y, z = (float(a) for a in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rigid(t, q, inverse=False):
    R, t = quat_matrix(q), np.asarray(t, dtype=np.float64)
    T = np.eye(4)
    if inverse:
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ t
    else:
        T[:3, :3] = R
        T[:3, 3] = t
    return T


class RawTables:
    """Lyft's raw tables, only what the next sweep's transform needs (sample_data, ego_pose, calibrated_sensor)."""

    def __init__(self, raw=RAW):
        sd = json.load(open(raw + 'sample_data.json'))
        self.sd_by_token = {s['token']: s for s in sd if s['filename'].startswith('lidar/')}
        self.sd_by_file = {s['filename'].split('/')[-1]: s for s in self.sd_by_token.values()}
        self.pose = {e['token']: e for e in json.load(open(raw + 'ego_pose.json'))}
        self.cs = {c['token']: c for c in json.load(open(raw + 'calibrated_sensor.json'))}

    def sensor_to_global(self, s):
        p, c = self.pose[s['ego_pose_token']], self.cs[s['calibrated_sensor_token']]
        return rigid(p['translation'], p['rotation']) @ rigid(c['translation'], c['rotation'])

    def neighbour(self, fname, key):
        """(T mapping the `key` ('prev' / 'next') sweep's sensor frame into this sweep's sensor frame, signed time lag
        in s: positive for an earlier sweep, as the infos' time_lag), or None at a scene end."""
        s = self.sd_by_file[fname]
        o = self.sd_by_token.get(s[key]) if s.get(key) else None
        if o is None:
            return None
        T = np.linalg.inv(self.sensor_to_global(s)) @ self.sensor_to_global(o)
        return T, 1e-6 * (s['timestamp'] - o['timestamp'])


def gate_draw(infos, seed, n_gate=200):
    """v1's gate frame draw replayed: rng.choice over the 40-beam infos, two rng.random() per 40-beam frame (the
    RING_PATTERN phases), then rng.choice over the 64-beam infos. Returns (64-beam infos in draw order, rng) with the
    rng positioned where v1's 64-beam loop starts, so the caller draws its two phases per frame as v1 did."""
    rng = np.random.default_rng(seed)
    sel40 = [i for i in infos if v1tool.platform(i) == '40']
    sel64 = [i for i in infos if v1tool.platform(i) == '64']
    rng.choice(len(sel40), n_gate, replace=False)
    for _ in range(n_gate):
        rng.random()
        rng.random()
    pick = rng.choice(len(sel64), n_gate, replace=False)
    return [sel64[k] for k in pick], rng


def frames(args):
    t0 = time.time()
    infos = pickle.load(open(ROOT + 'lyft_infos_train.pkl', 'rb'))
    raw = RawTables()
    by_file = {i['lidar_path'].split('/')[-1]: i for i in infos}
    sets = {'startscan': [by_file[r['file']] for r in json.load(open(STARTSCAN))],
            'gate202': gate_draw(infos, 202)[0]}
    out = []
    for name, sel in sets.items():
        for inf in sel:
            f = inf['lidar_path'].split('/')[-1]
            nxt = raw.neighbour(f, 'next')
            prv = raw.neighbour(f, 'prev')
            out.append({'set': name, 'file': f, 'lidar_path': inf['lidar_path'],
                        'sweeps': [{k: s[k] for k in ('transform_matrix', 'time_lag')} for s in inf['sweeps'][:1]],
                        'prev_raw': prv, 'next_raw': nxt, 'speed': v1tool.speed(inf)})
    n64 = sum(v1tool.platform(i) == '64' for i in infos)
    pickle.dump({'frames': out, 'n_train_64': n64, 'n_train': len(infos)}, open(args.out, 'wb'))
    print('frames', {k: len(v) for k, v in sets.items()}, '64-beam train infos', n64, 'of', len(infos),
          'next missing', sum(o['next_raw'] is None for o in out), '%.0f s' % (time.time() - t0), 'wrote', args.out)


def load_points(fr):
    return np.fromfile(ROOT + fr['lidar_path'], np.float32).reshape(-1, 5)[:, :3].astype(np.float64)


def frame_stats(p, q, ring, lev, ts, moving, n=64):
    r = np.hypot(q[:, 0], q[:, 1])
    m = r >= 20.0
    n_ok = int(np.sum(np.argmin(np.abs(lr.elevation_deg(q[m])[:, None] - lev[None, :]), axis=1) == ring[m])) if m.any() else 0
    return {'rings': int(len(lev)), 'n_far': int(m.sum()), 'n_ok': n_ok,
            'purity': n_ok / max(int(m.sum()), 1),
            'swing': v1tool.lowest_laser_swing(q, n) if moving else float('nan'), 'sec': ts}


def v1_64(p, inf, prm):
    return v1tool.frame_rings(p, inf, prm['64'], 2, 'platform')


def config_from(pairs):
    """lr2.Config with `key=value` overrides (development only; the gate takes the frozen defaults)."""
    cfg = lr2.Config()
    for kv in pairs or []:
        k, v = kv.split('=', 1)
        cur = getattr(cfg, k)
        setattr(cfg, k, (v.lower() in ('1', 'true', 'yes')) if isinstance(cur, bool) else type(cur)(v))
    return cfg


def summarize(rows):
    rings = np.array([r['rings'] for r in rows])
    pur = np.array([r['purity'] for r in rows])
    sw = np.array([r['swing'] for r in rows], dtype=np.float64)
    return {'frames': len(rows), 'exact64_share': float(np.mean(rings == 64)),
            'under': int(np.sum(rings < 64)), 'over': int(np.sum(rings > 64)),
            'rings_min_max': [int(rings.min()), int(rings.max())],
            'G2_pooled': sum(r['n_ok'] for r in rows) / max(sum(r['n_far'] for r in rows), 1),
            'purity_mean': float(np.mean(pur)), 'purity_p5': float(np.percentile(pur, 5)),
            'frames_purity_ge_098': int(np.sum(pur >= 0.98)),
            'G1_swing_moving_median': float(np.nanmedian(sw)) if np.isfinite(sw).any() else None,
            'sec_mean': float(np.mean([r['sec'] for r in rows]))}


def diag(args):
    d = pickle.load(open(args.frames, 'rb'))
    prm = v1tool.params_from_explore(args.explore)
    cfg = config_from(args.cfg)
    out = {'config': cfg.__dict__, 'sets': {}}
    per = []
    for fr in d['frames']:
        if args.set and fr['set'] != args.set:
            continue
        p = load_points(fr)
        inf = {'sweeps': fr['sweeps']}
        moving = bool(np.isfinite(fr['speed']) and fr['speed'] > 8)
        row = {'set': fr['set'], 'file': fr['file'], 'speed': fr['speed']}
        if not args.skip_v1:
            t0 = time.time()
            q, ring, lev = v1_64(p, inf, prm)
            row['v1'] = frame_stats(p, q, ring, lev, time.time() - t0, moving)
        for name, kw in lr2.VARIANTS.items():
            if args.variants and name not in args.variants:
                continue
            t0 = time.time()
            res = lr2.recover(p, lr2.motion_from(fr, centred=kw['centred']), prm['64']['period'], prm['64']['ref'],
                              cfg, attitude=kw['attitude'], seam=kw['seam'])
            row[name] = frame_stats(p, res.q, res.ring, res.lev, time.time() - t0, moving)
            row[name]['info'] = res.info
        per.append(row)
        print('FRAME', json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != 'info'})
                                   for k, v in row.items()}), flush=True)
    keys = [k for k in per[0] if k not in ('set', 'file', 'speed')]
    for s in sorted({r['set'] for r in per}):
        rows = [r for r in per if r['set'] == s]
        out['sets'][s] = {k: summarize([r[k] for r in rows]) for k in keys}
        for k in keys:
            print('SUMMARY', s, k, json.dumps(out['sets'][s][k]), flush=True)
    out['frames'] = per
    json.dump(out, open(args.out, 'w'), indent=1, default=float)
    print('wrote', args.out)


GATE_BARS = {'G1': 0.2, 'G2': 0.98, 'G3': 0.95, 'G4': 0.1}   # episodes/20261010_07 §4, unchanged


def gate_metrics(recs, n_lasers=64):
    """G1-G4 of v1's gate (lyft_deskew_rings.gate) over per-frame records, the definitions unchanged: G1 the median
    lowest-laser swing over frames moving above 8 m/s, G2 the far purity pooled over frames (points >= 20 m that lie
    nearest their own ring's median elevation), G3 the share of frames with exactly n_lasers rings, G4 the mean seconds
    per frame. Item 121 (T05 §5) applies it to every drawn frame and to the frames outside the development set."""
    if not recs:
        return {'frames': 0, 'pass': {k: False for k in GATE_BARS}}
    sw = [r['swing'] for r in recs if r['swing'] is not None]
    ts = [r['sec'] for r in recs]
    counts = [r['rings'] for r in recs]
    pur = [r['n_ok'] / r['n_far'] for r in recs if r['n_far'] > 0]
    gaps = [r['kept_gap'] for r in recs if r['kept_gap'] is not None]
    still = [abs(r['tilt_deg']) for r in recs if r.get('tilt_deg') is not None and r['speed'] is not None
             and r['speed'] < 0.5]
    g = {'frames': len(recs), 'frames_without_ego_motion': sum(r['speed'] is None for r in recs),
         'G1_swing_moving_median_deg': float(np.median(sw)) if sw else float('nan'), 'G1_frames': len(sw),
         'G2_purity_r20': sum(r['n_ok'] for r in recs) / max(sum(r['n_far'] for r in recs), 1),
         'G3_exact_ring_count_share': float(np.mean([c == n_lasers for c in counts])),
         'G4_sec_per_frame_mean': float(np.mean(ts)), 'G4_sec_per_frame_p95': float(np.percentile(ts, 95)),
         'ring_count': {str(a): int(b) for a, b in zip(*np.unique(counts, return_counts=True))},
         'frame_purity_p5_p50': [float(np.percentile(pur, 5)), float(np.median(pur))] if pur else None,
         'pattern_kept_rings': {str(a): int(b) for a, b in
                                zip(*np.unique([r['kept_rings'] for r in recs], return_counts=True))},
         'pattern_kept_point_share_mean': float(np.mean([r['kept_share'] for r in recs])),
         'pattern_kept_ring_gap_deg_median': float(np.median(gaps)) if gaps else None,
         'standstill_fitted_tilt_abs_deg_median': float(np.median(still)) if still else None,
         'standstill_frames_with_fit': len(still)}
    g['pass'] = {'G1': bool(sw) and g['G1_swing_moving_median_deg'] <= GATE_BARS['G1'],
                 'G2': g['G2_purity_r20'] >= GATE_BARS['G2'],
                 'G3': g['G3_exact_ring_count_share'] >= GATE_BARS['G3'],
                 'G4': g['G4_sec_per_frame_mean'] <= GATE_BARS['G4']}
    return g


def gate_verdict(recs, n_lasers=64):
    """Item 121's verdict: every bar passes on all drawn frames AND on the frames outside the development set."""
    every = gate_metrics(recs, n_lasers)
    fresh = gate_metrics([r for r in recs if not r['dev_overlap']], n_lasers)
    return every, fresh, all(every['pass'].values()) and all(fresh['pass'].values())


def gate(args):
    """v1's gate (lyft_deskew_rings.gate) for the 64-beam platform, the metric code unchanged, rings from v2 (the
    frozen variant `--variant`). The draw replays v1's stream (see gate_draw). Per-frame records are written, and the
    metrics are given on every drawn frame and on the frames outside the development set (item 121)."""
    infos = pickle.load(open(ROOT + 'lyft_infos_train.pkl', 'rb'))
    raw = RawTables()
    prm = v1tool.params_from_explore(args.explore)
    cfg = lr2.Config()
    kw = lr2.VARIANTS.get(args.variant)    # 'v1': v1's recovery exactly as its gate ran 64-beam (reproduction check)
    sel, rng = gate_draw(infos, args.seed, args.n_gate)
    out = {'params': prm, 'v2_config': cfg.__dict__, 'variant': args.variant, 'seed': args.seed}
    dev = set()
    if os.path.exists(args.frames):       # frames v2 was developed on that this draw hits by chance
        dev = {f['file'] for f in pickle.load(open(args.frames, 'rb'))['frames']}
        out['overlap_with_dev_frames'] = sorted(i['lidar_path'].split('/')[-1] for i in sel
                                                if i['lidar_path'].split('/')[-1] in dev)
        print('overlap with development frames:', len(out['overlap_with_dev_frames']), flush=True)
    recs = []
    for inf in sel:
        f = inf['lidar_path'].split('/')[-1]
        fr = {'sweeps': inf['sweeps'][:1], 'next_raw': raw.neighbour(f, 'next')}
        p = v1tool.load(inf)
        v = v1tool.speed(inf)
        t0 = time.time()
        tilt = None
        if args.variant == 'v1':
            q, ring, lev = v1_64(p, inf, prm)
        else:
            res = lr2.recover(p, lr2.motion_from(fr, centred=kw['centred']), prm['64']['period'], prm['64']['ref'],
                              cfg, attitude=kw['attitude'], seam=kw['seam'])
            q, ring, lev = res.q, res.ring, res.lev
            tilt = res.info.get('tilt_deg')
        keep, kr = lr.ring_pattern_mask(p, ring, lev, 1.33, 0.332, rng.random(), rng.random())
        sec = time.time() - t0
        r = np.hypot(q[:, 0], q[:, 1]); m = r >= 20.0
        ok = int(np.sum(np.argmin(np.abs(lr.elevation_deg(q[m])[:, None] - lev[None, :]), axis=1) == ring[m])) \
            if m.any() else 0
        moving = bool(np.isfinite(v) and v > 8)
        recs.append({'file': f, 'dev_overlap': f in dev, 'speed': float(v) if np.isfinite(v) else None,
                     'rings': int(len(lev)), 'n_far': int(m.sum()), 'n_ok': ok,
                     'swing': float(v1tool.lowest_laser_swing(q, 64)) if moving else None, 'sec': float(sec),
                     'kept_rings': int(len(kr)), 'kept_share': float(keep.mean()),
                     'kept_gap': float(np.median(np.abs(np.diff(np.sort(lev[kr]))))) if len(kr) > 1 else None,
                     'tilt_deg': None if tilt is None else float(tilt)})
    every, fresh, ok_all = gate_verdict(recs)
    out['64'] = every
    out['64_without_dev_overlap'] = fresh
    out['verdict_pass'] = ok_all
    out['frames'] = recs
    print('64 GATE', json.dumps(every), flush=True)
    print('64 GATE without development frames', json.dumps(fresh), flush=True)
    print('VERDICT', 'PASS' if ok_all else 'FAIL', flush=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['frames', 'diag', 'gate'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', default=DEV + 'frames_dev.pkl')
    ap.add_argument('--set', default=None)
    ap.add_argument('--variants', nargs='*', default=None)
    ap.add_argument('--variant', default='v2', choices=['v1'] + sorted(lr2.VARIANTS))
    ap.add_argument('--skip_v1', action='store_true')
    ap.add_argument('--cfg', nargs='*', default=None, help='development overrides key=value (diag only)')
    ap.add_argument('--explore', default='/home/koyama/data/lyft_rings/explore_20261010.json')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--n_gate', type=int, default=200)
    args = ap.parse_args()
    if args.mode == 'gate' and args.seed is None:
        ap.error('gate needs --seed')
    {'frames': frames, 'diag': diag, 'gate': gate}[args.mode](args)
