"""Reader of analysis/item179_activations.py (ANALYSIS; experiments_md T05 item 179, reading fixed there before the first run).

Every number is a comparison inside ONE detector: the same cars in two clouds. For a channel c of a layer,
    d_c   = mean over cars of (activation on cloud A - activation on cloud B), in units of sd_c,
    sd_c  = standard deviation over cars of the activation on the cloud the detector was trained on.
`level` = root mean square of d_c over the channels: how far the height of the activations on cars moved.
`pair`  = root mean square of the per-car differences over cars and channels, over sqrt(2): 1 = as different as another car.
`median` = median of |d_c| over the channels, beside `level`: a few channels that hardly vary over the cars can dominate a mean
square (added after smoke 45170, no verdict reads it).
`remains` = level with re-estimated statistics (AdaBN) / level as trained.

    python analysis/item179_read.py [--dir /storage/item179] [--min_points 5]
"""
import argparse
import json
from pathlib import Path

import numpy as np

HOME = {'scan': 'S', 'rand': 'R', 'oracle': 'T'}
PAIRS = (('T', 'S'), ('R', 'S'), ('T', 'R'))
HIGH, FLOOR = 0.5, 0.1     # a channel counts as changed from 0.5 sd; a layer's share is not read under 0.1 sd


def car_keys(cars):
    return [tuple(k) for k in np.round(cars[:, [0, 2, 3]] * [1, 100, 100]).astype(np.int64)]


def match(cars, min_points):
    """Row indices, per view, of the cars that every view holds with at least `min_points` distinct points."""
    index = {v: {k: i for i, k in enumerate(car_keys(c)) if c[i, 1] >= min_points} for v, c in cars.items()}
    common = sorted(set.intersection(*(set(i) for i in index.values())))
    return {v: np.array([index[v][k] for k in common], dtype=np.int64) for v in cars}, common


def channel_shift(a, b, sd):
    """Mean over cars of (a - b) in units of sd, per channel. Channels that do not vary over the cars are left out (NaN)."""
    alive = sd > 1e-3 * max(float(np.max(sd)), 1e-12)
    d = np.full(a.shape[1], np.nan)
    d[alive] = (a[:, alive] - b[:, alive]).mean(0) / sd[alive]
    return d


def level(d):
    return float(np.sqrt(np.nanmean(d ** 2)))


def pair_distance(a, b, sd):
    alive = sd > 1e-3 * max(float(np.max(sd)), 1e-12)
    return float(np.sqrt((((a[:, alive] - b[:, alive]) / sd[alive]) ** 2).mean() / 2))


def concentration(d, share=0.1):
    """Part of the squared shift that lies in the `share` of the channels with the largest shift (evenly spread = share)."""
    q = np.sort(d[np.isfinite(d)] ** 2)[::-1]
    k = max(1, int(round(share * len(q))))
    return float(q[:k].sum() / max(q.sum(), 1e-12))


def read_model(path, min_points=5):
    z = np.load(path)
    home = HOME[path.stem.split('_')[1]]
    cars = {v: z['%s|cars' % v] for v in 'SRT'}
    rows, common = match(cars, min_points)
    out = dict(model=path.stem, home=home, cars=len(common), layers={})
    for layer in [str(s) for s in z['layers']]:
        act = {(v, s): z['%s|%s|%s|act' % (v, layer, s)][rows[v]].astype(np.float64) for v in 'SRT' for s in ('stored', 'own')}
        n = {v: z['%s|%s|stored|n' % (v, layer)][rows[v]] for v in 'SRT'}
        ok = np.all([z['%s|%s|%s|n' % (v, layer, s)][rows[v]] > 0 for v in 'SRT' for s in ('stored', 'own')], axis=0)
        r = dict(cars=int(ok.sum()), channels=int(act[('T', 'own')].shape[1]),
                 locations={v: round(float(n[v][ok].mean()), 2) for v in 'SRT'})
        base = act[(home, 'stored')][ok].mean()
        r['height'] = {'%s %s' % k: round(float(a[ok].mean() / base), 3) for k, a in act.items()}
        for a, b in PAIRS:
            e = {}
            for s in ('stored', 'own'):
                x, y, sd = act[(a, s)][ok], act[(b, s)][ok], act[(home, s)][ok].std(0)
                d = channel_shift(x, y, sd)
                e[s] = dict(level=level(d), median=float(np.nanmedian(np.abs(d))), pair=pair_distance(x, y, sd), higher=float(np.nanmean(d >= HIGH)),
                            lower=float(np.nanmean(d <= -HIGH)), top10=concentration(d))
            e['remains'] = e['own']['level'] / max(e['stored']['level'], 1e-12)
            r['%s-%s' % (a, b)] = e
        out['layers'][layer] = r
    return out


def table(res, pair):
    lines = ['%s  (home %s, %d cars)  %s' % (res['model'], res['home'], res['cars'], pair),
             '  layer          cars loc(S/R/T)            level: trained AdaBN remains | pair: trained AdaBN | >=+0.5 / <=-0.5 sd under AdaBN | top10 | median: trained AdaBN']
    for name, r in res['layers'].items():
        e, l = r[pair], r['locations']
        lines.append('  %-12s %5d %6.1f /%6.1f /%6.1f   %6.2f %6.2f  %5.2f%s | %5.2f %5.2f | %4.0f%% / %4.0f%% | %4.0f%% | %5.2f %5.2f' % (
            name, r['cars'], l['S'], l['R'], l['T'], e['stored']['level'], e['own']['level'], e['remains'],
            ' ' if e['stored']['level'] >= FLOOR else '*', e['stored']['pair'], e['own']['pair'], 100 * e['own']['higher'],
            100 * e['own']['lower'], 100 * e['own']['top10'], e['stored']['median'], e['own']['median']))
    s = [r[pair]['stored']['level'] for r in res['layers'].values()]
    o = [r[pair]['own']['level'] for r in res['layers'].values()]
    m = [np.mean([r[pair][k]['median'] for r in res['layers'].values()]) for k in ('stored', 'own')]
    lines.append('  mean over layers: level %.3f -> %.3f, remains %.3f  (median %.3f -> %.3f, %.3f)'
                 % (np.mean(s), np.mean(o), np.mean(o) / np.mean(s), m[0], m[1], m[1] / m[0]))
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, default=Path('/storage/item179'))
    p.add_argument('--min_points', type=int, default=5)
    args = p.parse_args()
    everything = {}
    for path in sorted(args.dir.glob('??_*_66?.npz')):
        res = read_model(path, args.min_points)
        everything[res['model']] = res
        for a, b in PAIRS:
            print(table(res, '%s-%s' % (a, b)), '\n')
        print('  height of the activations on cars, over the training cloud as trained:')
        for name, r in res['layers'].items():
            print('  %-12s %s' % (name, '  '.join('%s %.2f' % kv for kv in r['height'].items())))
        print()
    json.dump(everything, open(args.dir / 'read.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
