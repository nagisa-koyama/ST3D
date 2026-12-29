"""Cache the Waymo SIDE lidars' row tables per segment, for TRAIN_BEAM_DOWNSAMPLE (DTS's per-row beam drop on a Waymo source;
pcdet/datasets/waymo/waymo_rings.py, experiments_md T05 §5 item 132 B2). SOURCE calibration, label-free.

For each segment, from its first frame (the calibration is per segment), for the four side lidars in the stored order
(FRONT, SIDE_LEFT, SIDE_RIGHT, REAR = blocks 1-4 of a processed file):
    inc_desc   (H,) the inclination of every range-image row, row 0 at the top, exactly as the extractor
               (analysis/waymo_reextract_bench.reconstruct) placed the points: the declared beam inclinations, or the uniform
               table between the declared minimum and maximum when none are declared, reversed so that row 0 is the top
    extrinsic  (4, 4) sensor -> vehicle
    shape      (H, W) of the range image
Writes /home/koyama/data/waymo_side_calib/side_calib.pkl (outside the repo: jobs run from a snapshot).

    python analysis/waymo_side_calib_cache.py [--workers 8]
"""
import argparse
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from waymo_reextract_bench import frames, parse_frame  # noqa: E402

RAW = Path('/home/koyama/code/ST3D/data/waymo/raw_data')
OUT = Path('/home/koyama/data/waymo_side_calib/side_calib.pkl')
SIDE = (2, 3, 4, 5)   # FRONT, SIDE_LEFT, SIDE_RIGHT, REAR (laser name numbers; stored blocks 1-4)


def row_table(inc, lo, hi, H):
    """Row inclinations, row 0 at the top, as reconstruct() builds them."""
    inc = np.asarray(inc, dtype=np.float64)
    if len(inc) == 0:
        inc = (0.5 + np.arange(H)) / H * (hi - lo) + lo
    assert len(inc) == H, 'declared %d inclinations for a range image of %d rows' % (len(inc), H)
    return inc[::-1].copy()


def one(path):
    buf = next(iter(frames(str(path))))
    _, cal, lasers = parse_frame(buf)
    out = {}
    for k, name in enumerate(SIDE, start=1):
        inc, lo, hi, ext = cal[name]
        H, W = lasers[name][0].shape[:2]
        out[k] = {'inc_desc': row_table(inc, lo, hi, H), 'extrinsic': np.asarray(ext, dtype=np.float64), 'shape': (H, W),
                  'declared': len(inc) > 0}
    return path.name.replace('.tfrecord', ''), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    files = sorted(RAW.glob('*.tfrecord'))
    t = time.time()
    with Pool(a.workers) as pool:
        d = dict(pool.map(one, files, chunksize=8))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'wb') as f:
        pickle.dump(d, f)
    shapes = sorted({(k, v[k]['shape']) for v in d.values() for k in v})
    declared = sum(v[k]['declared'] for v in d.values() for k in v)
    spacing = np.concatenate([np.abs(np.diff(v[k]['inc_desc'])) for v in d.values() for k in v])
    print('%d segments in %.0f s -> %s' % (len(d), time.time() - t, OUT))
    print('range-image shapes per stored block: %s' % shapes)
    print('blocks with declared inclinations: %d of %d' % (declared, 4 * len(d)))
    print('row spacing deg: min %.4f, median %.4f, max %.4f' % tuple(np.degrees(np.percentile(spacing, [0, 50, 100]))))


if __name__ == '__main__':
    main()
