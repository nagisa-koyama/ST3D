"""How the hole rate and the excess drop of `reflection_raydrop_m1.py` depend on the longest gap that counts as a hole
(experiments_md 20261003_05 §5 item 35b fixed 1-4 missing slots on every sensor, without a recorded reason). TRAIN clouds
only; no label is read. Same frames, ground plane and duplicate rule as job 32100 (--draw_short spread --ground plane
--dup_frac 0.25).

Limits compared (a gap counts if it is at most the limit; the two returns beside it must agree in range as before):
    slots K     K missing slots on every sensor (K = 4 is item 35b)
    angle A     the gap's azimuth width, missing slots x step, at most A deg (1.32 deg = 4 slots of nuScenes)
    width W     its lateral width, missing slots x step x mean range, at most W m

    python3 analysis/reflection_raydrop_run_limit.py --out_dir /home/koyama/data/reflection_m1/run_limit --workers 8
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import reflection_raydrop_m1 as M

LONGEST = 100
LIMITS = [('slots', k) for k in (1, 2, 3, 4, 6, 8, 16, 32)] + [('angle', a) for a in (0.33, 0.66, 1.32, 2.64)] \
    + [('width', w) for w in (0.1, 0.25, 0.5, 1.0, 2.0)]
SENSORS = ('nuscenes', 'kitti', 'waymo', 'pandar64')      # the default; `pandargt` on request (item 172)


def counted(kind, limit, count, r, d0):
    """Which hole runs count under one limit. `count` missing slots, `r` the bracketing returns' mean range (m)."""
    eps = 1e-6
    if kind == 'slots':
        return count <= limit
    if kind == 'angle':
        return np.round(count * d0, 2) <= limit + eps
    return count * np.radians(d0) * r <= limit + eps


def pass2(args):
    arr, d0, dup_frac = args
    s, _, _ = M.frame_slots(arr['ring'], arr['az'], arr['r'], arr['dz'], arr['inten'], d0, dup_frac)
    rb, cl = M.range_bin(s['r']), M.height_class(s['dz'])
    k = (rb >= 0) & (cl >= 0)
    return {key: s[key][k] for key in ('hole', 'count', 'r')}, rb[k], cl[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='/home/koyama/data/reflection_m1/run_limit')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--sensors', nargs='+', default=list(SENSORS), help='the source nuscenes first')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    M.MAX_RUN = LONGEST                      # before the pool forks: every run is kept, the limits apply below
    out = dict(limits=LIMITS, longest=LONGEST, sensors={})
    with Pool(a.workers) as pool:
        for sensor in a.sensors:
            t0 = time.time()
            (frames, _), _ = M.DRAWS[sensor](np.random.default_rng(M.SEED), 'spread')
            frames = frames[:a.smoke] if a.smoke else frames
            res = pool.map(M.pass1, [(sensor, f, 'plane') for f in frames], chunksize=1)
            d0 = float(np.median(np.concatenate([r[2] for r in res])))
            parts = pool.map(pass2, [(r[1], d0, 0.25) for r in res], chunksize=1)
            sl = {k: np.concatenate([p[0][k] for p in parts]) for k in ('hole', 'count', 'r')}
            rb, cl = np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
            cells = {}
            for b in range(7):
                for c in range(2):
                    m = (rb == b) & (cl == c)
                    el = int((m & ~sl['hole']).sum())
                    hm = m & sl['hole']
                    cnt, r = sl['count'][hm], sl['r'][hm]
                    h = {}
                    for kind, lim in LIMITS:
                        n = int(cnt[counted(kind, lim, cnt, r, d0)].sum())
                        h['%s %g' % (kind, lim)] = n / (n + el) if n + el else None
                    cells['%d,%d' % (b, c)] = dict(eligible=el, h=h, runs=np.bincount(np.minimum(cnt, 40), minlength=41).tolist())
            out['sensors'][sensor] = dict(d0_deg=d0, frames=len(frames), cells=cells)
            print('[%s] %d frames, d0 %.4f deg, %.0f s' % (sensor, len(frames), d0, time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(a.out_dir, 'run_limit.json'), 'w'), indent=1)

    S = out['sensors']
    for c, cname in enumerate(M.CLASSES):
        for kind, lim in LIMITS:
            key = '%s %g' % (kind, lim)
            print('\n%s, %s' % (cname, key))
            for s in a.sensors:
                print('  h %-9s' % s + ' '.join('%6.3f' % (S[s]['cells']['%d,%d' % (b, c)]['h'][key] or 0) for b in range(7)))
            for s in a.sensors[1:]:
                e = [M.excess_drop(S['nuscenes']['cells']['%d,%d' % (b, c)]['h'][key] or 0,
                                   S[s]['cells']['%d,%d' % (b, c)]['h'][key] or 0) for b in range(7)]
                print('  e %-9s' % s + ' '.join('%+6.3f' % x for x in e))


if __name__ == '__main__':
    main()
