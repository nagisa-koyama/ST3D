"""Ring recovery v2 on Lyft's 40-beam platform: v1's gate, its four bars unchanged with N = 40 (experiments_md 20261003_05 §5
item 124, the paper session's request; v1's 40-beam gate: episodes/20261010_07 §4b). CPU only.

v2 (pcdet/datasets/lyft/lyft_rings_v2.recover, variant 'v2') with ONE 40-beam change, v1's own 40-beam rule: the sweep start
is the frame's first stored point's azimuth minus 0.5 deg in the scan direction (lyft_deskew_rings.frame_rings,
start_rule 'first_point'), not the 64-beam platform constant. v2 counts lasers as turns of azimuth travel from that start, so a
start that is not the frame's own cuts every laser in two. The period and the reference fraction are explore_20261010.json's
40-beam values, as v1. Nothing else of v2 changes (Config defaults, n_lasers 40).

Modes:
  repro   seed 202, v1 (run 2: frame_rings(iters=2, 'first_point', unwrap=True), the Lyft-40 cache's method) through this
          tool's draw and records: G1, G2, G3 and the pattern (kept lines, kept share, gap) must equal the published run-2
          40-beam block (gate2_unwrap_20261010.json, job 28040). The code check before the fresh gate; exit 1 otherwise.
  gate    --seed (204 for item 124: fresh 40-beam frames from v1's gate stream; seed 203's first three were a smoke), v1
          (run 2) and v2-40 on the same 200 frames with the same RING_PATTERN phases; the verdict is v2-40's: PASS when
          G1-G4 all pass on all 200 frames.
  all     v2-40 over every 40-beam TRAIN frame, against the v1 cache's per-frame records (frames_v1_40beam.json): exact-40
          share, and which frames v1 rejected now hold 40 and which v1 accepted no longer do; the pattern with frame-seeded
          phases (crc32 of the stem, as the caches).

    python3 analysis/lyft40_rings_v2_gate.py repro --out X.json
    python3 analysis/lyft40_rings_v2_gate.py gate --seed 204 --out X.json
    python3 analysis/lyft40_rings_v2_gate.py all --out X.json --workers 8
"""
import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # tools/, for _init_path
import _init_path  # noqa: F401,E402  (the live pcdet, never the image's; tests/test_pcdet_import_order.py)
import lyft_deskew_rings as v1tool  # noqa: E402
import lyft64_rings_v2 as G  # noqa: E402  (RawTables, gate_metrics: the 64-beam gate's code)
from pcdet.datasets.lyft import lyft_rings as lr  # noqa: E402
from pcdet.datasets.lyft import lyft_rings_v2 as lr2  # noqa: E402

N = 40
V1_RUN2 = '/home/koyama/data/lyft_rings/gate2_unwrap_20261010.json'
V1_CACHE_FRAMES = '/home/koyama/data/lyft_rings/v1_40beam/frames_v1_40beam.json'
_S = {}


def start_40(p):
    """v1's 40-beam sweep start: the first stored point's azimuth minus 0.5 deg in the scan direction."""
    az = lr.azimuth_deg(p)
    sign = lr.scan_direction(az)
    return float(az[0]) - sign * 0.5


def v2_40(p, fr, prm40):
    cfg = dataclasses.replace(lr2.Config(), n_lasers=N, az_start_deg=start_40(p))
    kw = lr2.VARIANTS['v2']
    return lr2.recover(p, lr2.motion_from(fr, centred=kw['centred']), prm40['period'], prm40['ref'], cfg,
                       attitude=kw['attitude'], seam=kw['seam'])


def v1_40(p, info, prm40):
    return v1tool.frame_rings(p, info, prm40, 2, 'first_point', unwrap=True)


def draw40(infos, seed, n=200):
    """v1's gate draw for 40-beam (lyft_deskew_rings.gate): rng.choice over the 40-beam infos, then two rng.random() per frame
    (the RING_PATTERN phases), returned with the frames."""
    sel = [i for i in infos if v1tool.platform(i) == '40']
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(sel), n, replace=False)
    return [(sel[k], rng.random(), rng.random()) for k in pick]


def record(f, p, q, ring, lev, t0, speed, pv, ph, tilt=None):
    """One frame's gate record. The time covers the recovery and the pattern mask, as v1's gate (t0 before the recovery)."""
    keep, kr = lr.ring_pattern_mask(p, ring, lev, 1.33, 0.332, pv, ph)
    sec = time.time() - t0
    r = np.hypot(q[:, 0], q[:, 1])
    m = r >= 20.0
    ok = int(np.sum(np.argmin(np.abs(lr.elevation_deg(q[m])[:, None] - lev[None, :]), axis=1) == ring[m])) if m.any() else 0
    moving = bool(np.isfinite(speed) and speed > 8)
    sw = float(v1tool.lowest_laser_swing(q, N)) if moving else float('nan')
    return {'file': f, 'dev_overlap': False, 'speed': float(speed) if np.isfinite(speed) else None, 'rings': int(len(lev)),
            'n_far': int(m.sum()), 'n_ok': ok, 'swing': sw if np.isfinite(sw) else None,
            'sec': float(sec), 'kept_rings': int(len(kr)), 'kept_share': float(keep.mean()),
            'kept_gap': float(np.median(np.abs(np.diff(np.sort(lev[kr]))))) if len(kr) > 1 else None,
            'lev_range': [float(lev.min()), float(lev.max())] if len(lev) else None,
            'tilt_deg': None if tilt is None else float(tilt)}


def run_v1(inf, prm40, pv, ph):
    p = v1tool.load(inf)
    t0 = time.time()
    q, ring, lev = v1_40(p, inf, prm40)
    return record(inf['lidar_path'].split('/')[-1], p, q, np.asarray(ring), np.asarray(lev), t0, v1tool.speed(inf), pv, ph)


def run_v2(inf, fr, prm40, pv, ph):
    p = v1tool.load(inf)
    t0 = time.time()
    res = v2_40(p, fr, prm40)
    return record(inf['lidar_path'].split('/')[-1], p, res.q, res.ring, res.lev, t0, v1tool.speed(inf), pv, ph,
                  res.info.get('tilt_deg'))


def repro(args, infos, prm40):
    pub = json.load(open(V1_RUN2))
    assert pub['seed'] == 202 and pub['unwrap'] and pub['iters'] == 2, 'not run 2'
    pub = pub['40']
    recs = [run_v1(inf, prm40, pv, ph) for inf, pv, ph in draw40(infos, 202)]
    g = G.gate_metrics(recs, N)
    close = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))  # noqa: E731
    checks = {'G1': close(g['G1_swing_moving_median_deg'], pub['G1_swing_moving_median_deg']),
              'G2': close(g['G2_purity_r20'], pub['G2_purity_r20']),
              'G3': close(g['G3_exact_ring_count_share'], pub['G3_exact_ring_count_share']),
              'kept_rings': g['pattern_kept_rings'] == pub['pattern_kept_rings'],
              'kept_share': close(g['pattern_kept_point_share_mean'], pub['pattern_kept_point_share_mean']),
              'kept_gap': close(g['pattern_kept_ring_gap_deg_median'], pub['pattern_kept_ring_gap_deg_median'])}
    out = {'mode': 'repro', 'seed': 202, 'v1_run2': g, 'published': pub, 'checks': checks, 'match': all(checks.values()),
           'frames': recs}
    print('V1 RUN 2 at seed 202 through this tool', json.dumps(g), flush=True)
    print('published', json.dumps(pub), flush=True)
    print('REPRO', 'MATCH' if out['match'] else 'MISMATCH %s' % [k for k, v in checks.items() if not v], flush=True)
    return out


def gate(args, infos, prm40):
    raw = G.RawTables()
    seen = {i['lidar_path'].split('/')[-1] for i, _, _ in draw40(infos, 202)}   # v1's gate frames (viewed, 20261022_05)
    r1, r2 = [], []
    for inf, pv, ph in draw40(infos, args.seed):
        f = inf['lidar_path'].split('/')[-1]
        fr = {'sweeps': inf['sweeps'][:1], 'next_raw': raw.neighbour(f, 'next')}
        r1.append(run_v1(inf, prm40, pv, ph))
        r2.append(run_v2(inf, fr, prm40, pv, ph))
        r1[-1]['dev_overlap'] = r2[-1]['dev_overlap'] = f in seen
    g1, g2 = G.gate_metrics(r1, N), G.gate_metrics(r2, N)
    g2_fresh = G.gate_metrics([r for r in r2 if not r['dev_overlap']], N)
    ok = all(g2['pass'].values())
    fixed = sum(a['rings'] != N and b['rings'] == N for a, b in zip(r1, r2))
    broke = sum(a['rings'] == N and b['rings'] != N for a, b in zip(r1, r2))
    out = {'mode': 'gate', 'seed': args.seed, 'v1_run2': g1, 'v2_40': g2, 'v2_40_outside_seed202': g2_fresh,
           'overlap_with_seed202': sum(r['dev_overlap'] for r in r2), 'verdict_pass': ok,
           'v1_not_40_now_40': fixed, 'v1_40_now_not_40': broke, 'frames_v1': r1, 'frames_v2': r2}
    print('40 GATE v1 run 2', json.dumps(g1), flush=True)
    print('40 GATE v2-40', json.dumps(g2), flush=True)
    print('40 GATE v2-40 outside v1\'s gate frames (%d overlap)' % out['overlap_with_seed202'], json.dumps(g2_fresh), flush=True)
    print('v1 frames not at 40 that v2 puts at 40: %d; v1 frames at 40 that v2 does not: %d' % (fixed, broke), flush=True)
    print('VERDICT', 'PASS' if ok else 'FAIL', flush=True)
    return out


def _one(k):
    inf, fr = _S['frames'][k]
    p = v1tool.load(inf)
    res = v2_40(p, fr, _S['prm'])
    stem = inf['lidar_path'].split('/')[-1].replace('.bin', '')
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    keep, kr = lr.ring_pattern_mask(p, res.ring, res.lev, 1.33, 0.332, rng.random(), rng.random())
    gap = float(np.median(np.abs(np.diff(np.sort(res.lev[kr]))))) if len(kr) > 1 else None
    return stem, int(len(res.lev)), int(len(kr)), float(keep.mean()), gap


def all_frames(args, infos, prm40):
    raw = G.RawTables()
    sel = [i for i in infos if v1tool.platform(i) == '40']
    frames = [(i, {'sweeps': (i.get('sweeps') or [])[:1], 'next_raw': raw.neighbour(i['lidar_path'].split('/')[-1], 'next')})
              for i in sel]
    _S['frames'], _S['prm'] = frames, prm40
    out_r, pat = {}, {}
    with mp.get_context('fork').Pool(args.workers) as pool:
        for j, (stem, n, kr, ks, gap) in enumerate(pool.imap(_one, range(len(frames)), chunksize=16)):
            out_r[stem] = n
            pat[stem] = (kr, ks, gap)
            if (j + 1) % 2000 == 0:
                print('%d / %d' % (j + 1, len(frames)), flush=True)
    v1 = {r['stem']: r['rings'] for r in json.load(open(V1_CACHE_FRAMES))}
    assert set(v1) == set(out_r), 'the v1 cache and this pass cover different frames'
    v1_rej = [s for s in v1 if v1[s] != N]
    v1_acc = [s for s in v1 if v1[s] == N]

    def hist(a):
        return {str(int(k)): int(v) for k, v in zip(*np.unique(a, return_counts=True))}
    out = {'mode': 'all', 'frames': len(out_r), 'v2_exact_40': sum(n == N for n in out_r.values()),
           'v2_exact_40_share': float(np.mean([n == N for n in out_r.values()])),
           'v1_exact_40': len(v1_acc), 'v1_rejected': len(v1_rej),
           'v1_rejected_now_40': sum(out_r[s] == N for s in v1_rej),
           'v1_accepted_now_not_40': sum(out_r[s] != N for s in v1_acc),
           'v2_ring_count_hist': hist(list(out_r.values())),
           'v2_ring_count_hist_on_v1_rejected': hist([out_r[s] for s in v1_rej]),
           'pattern_kept_rings_on_exact_40': hist([pat[s][0] for s in out_r if out_r[s] == N]),
           'pattern_kept_share_mean_on_exact_40': float(np.mean([pat[s][1] for s in out_r if out_r[s] == N])),
           'pattern_kept_gap_median_on_exact_40': float(np.median([pat[s][2] for s in out_r
                                                                   if out_r[s] == N and pat[s][2] is not None])),
           'rings': out_r}
    print('ALL', json.dumps({k: v for k, v in out.items() if k != 'rings'}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['repro', 'gate', 'all'])
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--explore', default='/home/koyama/data/lyft_rings/explore_20261010.json')
    args = ap.parse_args()
    if args.mode == 'gate' and args.seed is None:
        ap.error('gate needs --seed')
    infos = pickle.load(open(v1tool.ROOT + 'lyft_infos_train.pkl', 'rb'))
    prm40 = v1tool.params_from_explore(args.explore)['40']
    print('params 40', prm40, 'v2 Config', dataclasses.asdict(lr2.Config()), flush=True)
    out = {'repro': repro, 'gate': gate, 'all': all_frames}[args.mode](args, infos, prm40)
    out['params_40'] = prm40
    json.dump(out, open(args.out, 'w'), indent=1)
    print('wrote', args.out)
    if args.mode == 'repro' and not out['match']:
        sys.exit(1)


if __name__ == '__main__':
    main()
