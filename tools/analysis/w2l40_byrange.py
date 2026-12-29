"""W->L_40, scan-pattern downsampling against its random equal-density control by range (experiments_md T05 item 169, the
user's question of 2026-12-28 why this pair does not repeat the gain of the pairs with nuScenes as target). ANALYSIS: target
val labels score saved predictions of item 146 part 2 (41869) and part 1 (41741); nothing trains, nothing feeds a method.

Scoring = item 110's Lyft-40 path, unchanged (bands 0-10 / 10-20 / 20-30 / 30-40 / 40-inf m, Car BEV / 3D AP_R40 at IoU 0.7,
all objects); a row is read only if its pooled Car BEV reproduces the logged value within 0.02.

Expectation, written before any band is read, after the beam statistics of w2l40_range_views_dump.py: on Lyft-40 the two
downsampled clouds put about as many 0.15-m layers on a car as each other and as the target below 30 m, and begin to differ
beyond (30-40 m 6.98 against 7.87, 40-50 m 5.28 against 6.80; target 7.51 and 5.69). If the likeness of the clouds explains
the result, pattern minus random is under 2 AP below 30 m and, if it appears at all, appears beyond 30 m.

    python3 analysis/w2l40_byrange.py --out /home/koyama/data/w2l40_views/byrange.json [--workers 8]
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item110_iassd_rings as I  # noqa: E402

ROWS = [('pattern', 's666_41865', 41869, 'i146p2_w2lyft40-lattice_%s_s666_41865'), ('pattern', 's667_41866', 41869, 'i146p2_w2lyft40-lattice_%s_s667_41866'),
        ('random', 's666_41867', 41869, 'i146p2_w2lyft40-eqdensity_%s_s666_41867'), ('random', 's667_41868', 41869, 'i146p2_w2lyft40-eqdensity_%s_s667_41868'),
        ('source-only', 's666_31624', 41741, 'i146_w-on-lyft40-ruleg_%s_s666_31624'), ('source-only', 's667_31811', 41741, 'i146_w-on-lyft40-ruleg_%s_s667_31811')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    tasks = []
    for row, seed, job, tag in ROWS:
        lines = I.log_lines(job)
        for st in ('none', 'target'):
            res, bev, d3 = I.find_scoring(lines, '/' + tag % st)
            p = Path(res) / 'result.pkl'
            assert p.exists(), p
            tasks.append(dict(target='lyft40', det='centerpoint', row=row, job=int(seed.split('_')[1]), scoring=st, result=str(p), logged_bev=bev,
                              logged_3d=d3, seed=seed[:4], bands=I.BANDS['lyft40']))
    gt = str(Path(a.out).with_suffix('.gt.pkl'))
    I.build_gt('lyft40', gt)
    with mp.get_context('spawn').Pool(a.workers, initializer=I._init, initargs=('lyft40', False, gt)) as pool:
        scored = pool.map(I.score_one, tasks, chunksize=1)
    Path(a.out).write_text(json.dumps(scored, indent=1))
    for st in ('none', 'target'):
        v = {(s['row'], s['seed']): s for s in scored if s['scoring'] == st}
        print('== BN statistics', st, ' reproduced:', all(s['reproduced'] for s in v.values()))
        for m in ('bev', '3d'):
            for k in range(-1, 5):
                g = {key: (s['pooled'] if k < 0 else s['bands_ap'][k]) for key, s in v.items()}
                b = g[('pattern', 's666')]
                print(m, '%4.0f-%-4.0f n %6d' % (b['lo'], b['hi'], b['n_gt']), {'%s %s' % key: round(x[m], 2) for key, x in g.items()},
                      'pattern-random', [round(g[('pattern', s)][m] - g[('random', s)][m], 2) for s in ('s666', 's667')],
                      'pattern-source', [round(g[('pattern', s)][m] - g[('source-only', s)][m], 2) for s in ('s666', 's667')])


if __name__ == '__main__':
    main()
