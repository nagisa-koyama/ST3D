"""Do PandarGT's returns fall into sweeps as pcdet/datasets/pandaset/pandargt_sweeps.py assumes? 40 TRAIN frames, no label
(experiments_md 20261003_05 §5 item 172). Prints per frame group: sweeps, returns per sweep, the azimuth steps inside a
sweep in units of the median step, and the elevation spread left by a straight line per sweep."""
import numpy as np

import reflection_raydrop_m1 as M

rng = np.random.default_rng(M.SEED)
(frames, _), _ = M.DRAWS['pandargt'](rng, 'spread')
steps, n_sw, long_sw, share_long, resid, el_gap = [], [], [], [], [], []
for fr in frames[::5]:
    d = M.READERS['pandargt'](fr)
    ring, az = d['ring'], d['az']
    el = np.degrees(np.arcsin(d['z'] / d['r']))
    u, c = np.unique(ring, return_counts=True)
    n_sw.append(len(u)); long_sw.append(int((c >= 20).sum())); share_long.append(c[c >= 20].sum() / len(ring))
    steps.append(np.abs(M.ring_steps(ring, az)))
    for k in u[c >= 60][::6]:
        m = ring == k
        p = np.polyfit(az[m], el[m], 1)
        resid.append(np.median(np.abs(el[m] - np.polyval(p, az[m]))))
s = np.concatenate(steps); d0 = np.median(s)
print('frames %d, step median %.4f deg' % (len(n_sw), d0))
print('sweeps per frame %s, with 20 or more returns %s, share of returns in those %.3f' % (
    np.percentile(n_sw, [5, 50, 95]), np.percentile(long_sw, [5, 50, 95]), np.mean(share_long)))
q = np.floor(s / d0 + 0.5).astype(int)
print('steps in units of the median: ' + ' '.join('%d: %.4f' % (k, np.mean(q == k)) for k in range(0, 12)) + ' more: %.4f' % np.mean(q > 11))
f = s / d0
print('distance of a step from the nearest whole step, steps 1 / 2 / 3: ' + ' / '.join(
    '%.3f' % np.median(np.abs(f[q == k] - k)) for k in (1, 2, 3)))
print('elevation left by a line per sweep (deg), median and p95: %.4f %.4f' % (np.median(resid), np.percentile(resid, 95)))
