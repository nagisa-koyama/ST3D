"""Does the whole cloud's mean activation move as the cars' does? (ANALYSIS, CPU; experiments_md T05 item 181, reading fixed there
before the run.) Reads the recordings of analysis/item179_activations.py, nothing is computed on a GPU.

AdaBN takes its mean and variance from the whole cloud. It can undo a change on the cars only as far as the whole cloud changes
with them. For a detector as trained, a layer and a channel c, between two clouds A and B of the same frames,
    d_c = mean over cars of (activation on A - activation on B),      g_c = whole-cloud mean on A - whole-cloud mean on B,
both in units of the channel's whole-cloud standard deviation on the training cloud. `share` = sum(g d) / sum(d d): 1 if the cloud
moves as the cars do, 0 if it stays or moves in unrelated channels.

    python analysis/item179_cloud_share.py [--dir /storage/item179]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.item179_read import HOME, PAIRS, match  # noqa: E402


def cloud_share(cars_a, cars_b, mean_a, mean_b, sd):
    """(share, rms of d, rms of g) over the channels whose whole-cloud standard deviation is not negligible."""
    alive = sd > 1e-3 * max(float(np.max(sd)), 1e-12)
    d = (cars_a[:, alive] - cars_b[:, alive]).mean(0) / sd[alive]
    g = (mean_a[alive] - mean_b[alive]) / sd[alive]
    return float((g * d).sum() / max((d * d).sum(), 1e-12)), float(np.sqrt((d ** 2).mean())), float(np.sqrt((g ** 2).mean()))


def read(path, min_points):
    z = np.load(path)
    home = HOME[path.stem.split('_')[1]]
    rows, _ = match({v: z['%s|cars' % v] for v in 'SRT'}, min_points)
    out = {}
    for layer in [str(s) for s in z['layers']]:
        k = '%s|' + layer + '|stored|%s'
        n = {v: z[k % (v, 'n')][rows[v]] for v in 'SRT'}
        ok = np.all([n[v] > 0 for v in 'SRT'], axis=0)
        act = {v: z[k % (v, 'act')][rows[v]][ok].astype(np.float64) for v in 'SRT'}
        mean = {v: z[k % (v, 'gmean')] for v in 'SRT'}
        sd = np.sqrt(np.maximum(z[k % (home, 'gsq')] - mean[home] ** 2, 0))
        out[layer] = {'%s-%s' % (a, b): cloud_share(act[a], act[b], mean[a], mean[b], sd) for a, b in PAIRS}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, default=Path('/storage/item179'))
    p.add_argument('--min_points', type=int, default=5)
    a = p.parse_args()
    res = {q.stem: read(q, a.min_points) for q in sorted(a.dir.glob('??_*_66?.npz'))}
    for x, y in PAIRS:
        pair = '%s-%s' % (x, y)
        print('\n%s, as trained: share of the cars\' change that the whole cloud makes too (rms of cars / cloud, sd)' % pair)
        for det in ('cp', 'ia'):
            names = [m for m in res if m.startswith(det)]
            print('%-12s %s' % ('', '  '.join('%-20s' % m for m in names)))
            for layer in res[names[0]]:
                print('%-12s %s' % (layer, '  '.join('%5.2f (%4.2f / %4.2f) ' % res[m][layer][pair] for m in names)))
            print('%-12s %s' % ('mean', '  '.join('%5.2f %14s' % (np.mean([v[pair][0] for v in res[m].values()]), '') for m in names)))
    json.dump(res, open(a.dir / 'cloud_share.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
