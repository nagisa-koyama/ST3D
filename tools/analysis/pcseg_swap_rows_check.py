"""What each factor-swap row (tools/cfgs/pcseg/spunet-swap-*.yaml) trains on, against its base row: points and occupied
voxels per frame, the points kept per class and per range band, and that the val set is the base row's (experiments_md
episodes/20261230_01; bug_prevention_checklist rule 4). ANALYSIS: reads TRAIN labels. CPU only.

    python3 analysis/pcseg_swap_rows_check.py --out <dir> [--frames 180] [--workers 8]
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
BANDS = [0, 10, 20, 30, 40, 50, 75, 1000]


def load(name):
    import train_seg
    cfg = train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name)
    return cfg, train_seg.build_datasets(cfg)


def measure(ds, i, n_cls):
    from pcseg.grid_sample import grid_sample
    coord, strength, seg, key = ds.load(i)
    vox = len(grid_sample(coord, ds.grid_size, np.random.default_rng(0))[0])
    r = np.linalg.norm(coord[:, :2] - ds.shift[:2], axis=1)
    return dict(points=len(coord), voxels=vox, classes=np.bincount(seg[seg >= 0], minlength=n_cls),
                ignore=int((seg < 0).sum()), bands=np.histogram(r, bins=BANDS)[0], intensity=float(strength.mean()),
                z=float(np.median(coord[:, 2])))


def one(job):
    name, n = job
    cfg, sets = load(name)
    base_name = 'spunet-pandaset%s%s' % ('64' if '-p64-' in name else 'gt', '-xyz' if name.endswith('-xyz') else '')
    base = load(base_name)[1] if name != base_name else sets
    idxs = np.linspace(0, len(sets['train']) - 1, n).round().astype(int)
    k = sets['train'].class_map.num_classes
    rows = [[measure(s, int(i), k) for i in idxs] for s in (base['train'], sets['train'])]
    val = 0
    for i in np.linspace(0, len(sets['val']) - 1, 8).round().astype(int):
        a, b = base['val'][int(i)], sets['val'][int(i)]
        val += all(np.array_equal(a[x], b[x]) for x in ('grid_coord', 'feat', 'segment', 'inverse', 'origin_segment'))
    tot = [{x: np.sum([r[x] for r in rr], axis=0) for x in ('points', 'voxels', 'classes', 'ignore', 'bands')} for rr in rows]
    names = list(sets['train'].class_map.names)
    share = lambda x: (tot[1][x] / np.maximum(tot[0][x], 1)).tolist()                                    # noqa: E731
    return name, dict(base=base_name, frames=n, train_frames=len(sets['train']), val_equal='%d of 8' % val,
                      points=[int(t['points'] / n) for t in tot], voxels=[int(t['voxels'] / n) for t in tot],
                      ignore=[int(t['ignore'] / n) for t in tot],
                      kept_by_band=dict(zip(['%d-%d' % b for b in zip(BANDS[:-1], BANDS[1:])], share('bands'))),
                      kept_by_class={c: (s if t else None) for c, s, t in zip(names, share('classes'), tot[0]['classes'])},
                      points_by_class={c: int(v) for c, v in zip(names, tot[1]['classes'])},
                      intensity=[float(np.mean([r['intensity'] for r in rr])) for rr in rows],
                      median_z=[float(np.mean([r['z'] for r in rr])) for rr in rows],
                      ops=sets['train'].factor_ops.describe())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=180)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.chdir(TOOLS)
    names = sorted(os.path.basename(f)[:-5] for f in glob.glob('cfgs/pcseg/spunet-swap-*.yaml'))
    with Pool(a.workers) as p:
        res = dict(p.imap_unordered(one, [(n, a.frames) for n in names]))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'rows_check.json'), 'w') as f:
        json.dump(res, f, indent=1)
    for n in names:
        r = res[n]
        print('%-32s val equal %s | points %6d -> %6d (%.3f) | voxels %6d -> %6d (%.3f) | intensity %.3f -> %.3f | median z %.2f -> %.2f'
              % (n, r['val_equal'], *r['points'], r['points'][1] / r['points'][0], *r['voxels'],
                 r['voxels'][1] / r['voxels'][0], *r['intensity'], *r['median_z']))
        print('    kept by range: ' + '  '.join('%s %.2f' % kv for kv in r['kept_by_band'].items()))
        print('    kept by class: ' + '  '.join('%s %s' % (c, '-' if v is None else '%.2f' % v) for c, v in r['kept_by_class'].items()))
        print('    fewest labelled points: %s' % sorted(r['points_by_class'].items(), key=lambda kv: kv[1])[:4])


if __name__ == '__main__':
    main()
