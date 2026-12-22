"""Lyft-40's recovered lattice against Hesai's published Pandar40 angle file (experiments_md 20261003_05 §5 item 146,
part 2). CPU, label-free.

- Measured: `/home/koyama/data/item146/part2/lyft40_lattice.json` (analysis/item146_lyft40_lattice.py, CPU job 41831),
  the table the four W->L_40 rows train with (RING_PATTERN.ELEVATIONS_DEG).
- Published: Hesai's `config/Pandar40.csv` in its public ROS driver
  https://raw.githubusercontent.com/HesaiTechnology/HesaiLidar_General_ROS/master/config/Pandar40.csv (read 2026-12-22;
  columns Channel, Elevation, Azimuth). The file names no unit and does not say whether its angles are nominal or one
  unit's calibration; each sensor reports its own file to the driver, which falls back to this one. Hesai's manuals
  could not be read (HTTP 403 / bot block), and Lyft does not name its LiDAR model.
- Consequence for the thinning: per Waymo TRAIN segment (top_calib.pkl, the rows' own calibration cache), the TOP rows
  kept by `waymo_rings.ring_pattern_mask`'s ELEVATIONS_DEG rule (the source row nearest each table line inside TOP's
  view) under either table.

    python analysis/item146_published_vs_measured.py <out.json>
"""
import json
import pickle
import sys
from collections import Counter

import numpy as np

MEASURED = '/home/koyama/data/item146/part2/lyft40_lattice.json'
TOP_CALIB = '/home/koyama/data/waymo_top_calib/top_calib.pkl'
TRAIN_LIST = '/home/koyama/code/ST3D/data/waymo/ImageSets/train.txt'
HESAI_PANDAR40_CSV = [   # channel 1-40, elevation in degrees, copied from the file above
    7.25, 6.249, 5.243, 4.235, 3.222, 2.209, 1.874, 1.528, 1.194, 0.859, 0.513, 0.178, -0.161, -0.499, -0.838, -1.177,
    -1.514, -1.853, -2.191, -2.529, -2.867, -3.204, -3.541, -3.879, -4.212, -4.554, -4.888, -5.219, -5.56, -5.893,
    -6.894, -7.89, -8.88, -9.864, -10.841, -11.81, -12.767, -13.718, -14.659, -15.589]


def kept_rows(inc_desc_rad, table_deg):
    """ring_pattern_mask's ELEVATIONS_DEG row choice: lines inside [min, max] of the source rows, nearest row each."""
    t = np.radians(np.asarray(table_deg, dtype=np.float64))
    lo, hi = inc_desc_rad.min(), inc_desc_rad.max()
    t = t[(t >= lo) & (t <= hi)]
    return set(np.unique(np.argmin(np.abs(inc_desc_rad[None, :] - t[:, None]), axis=1)).tolist()), int(len(t))


def main(out):
    meas = np.asarray(json.load(open(MEASURED))['elevations_deg'], dtype=np.float64)
    pub = np.asarray(HESAI_PANDAR40_CSV, dtype=np.float64)
    assert len(meas) == len(pub) == 40 and np.all(np.diff(meas) < 0) and np.all(np.diff(pub) < 0)
    diff = meas - pub
    gm, gp = -np.diff(meas), -np.diff(pub)
    calib = pickle.load(open(TOP_CALIB, 'rb'))
    train = {l.strip().replace('.tfrecord', '') for l in open(TRAIN_LIST) if l.strip()}
    segs = sorted(s for s in calib if s in train)
    assert len(segs) == 798, len(segs)
    n_m, n_p, n_diff, swaps, only_m, only_p, top = [], [], [], [], Counter(), Counter(), []
    for s in segs:
        inc = np.sort(np.asarray(calib[s]['inclinations'], dtype=np.float64))[::-1]
        km, _ = kept_rows(inc, meas)
        kp, _ = kept_rows(inc, pub)
        n_m.append(len(km)); n_p.append(len(kp)); top.append(float(np.degrees(inc[0])))
        a, b = sorted(km - kp), sorted(kp - km)
        n_diff.append(len(a) + len(b)); only_m[tuple(a)] += 1; only_p[tuple(b)] += 1
        for r in a:
            j = min(b, key=lambda q: abs(q - r)) if b else None
            if j is not None and abs(j - r) == 1:
                swaps.append(float(abs(np.degrees(inc[r] - inc[j]))))
    n_m, n_p, n_diff, swaps, top = map(np.asarray, (n_m, n_p, n_diff, swaps, top))
    res = {
        'what': 'item 146: Lyft-40 recovered lattice vs Hesai Pandar40.csv (HesaiLidar_General_ROS config); label-free',
        'measured_deg': np.round(meas, 3).tolist(), 'published_deg': pub.tolist(),
        'diff_deg': np.round(diff, 3).tolist(),
        'max_abs_diff_lines_1_31': float(np.abs(diff[:31]).max()), 'max_abs_diff_lines_32_40': float(np.abs(diff[31:]).max()),
        'gaps_measured_deg': np.round(gm, 3).tolist(), 'gaps_published_deg': np.round(gp, 3).tolist(),
        'max_abs_gap_diff_deg': float(np.abs(gm - gp).max()),
        'waymo_train_segments': len(segs),
        'kept_rows_measured': {'mean': float(n_m.mean()), 'min': int(n_m.min()), 'max': int(n_m.max())},
        'kept_rows_published': {'mean': float(n_p.mean()), 'min': int(n_p.min()), 'max': int(n_p.max())},
        'segments_identical_kept_set': int((n_diff == 0).sum()),
        'rows_in_one_set_only_per_segment': {'mean': float(n_diff.mean()), 'median': float(np.median(n_diff)),
                                             'max': int(n_diff.max()),
                                             'hist_0_1to2_3to4_5plus': [int((n_diff == 0).sum()),
                                                                        int(((n_diff >= 1) & (n_diff <= 2)).sum()),
                                                                        int(((n_diff >= 3) & (n_diff <= 4)).sum()),
                                                                        int((n_diff >= 5).sum())]},
        'neighbour_swaps': {'n': int(len(swaps)), 'gap_deg_median': float(np.median(swaps)),
                            'gap_deg_p90': float(np.percentile(swaps, 90)), 'gap_deg_max': float(swaps.max())},
        'rows_only_measured_top': [[list(k), v] for k, v in only_m.most_common(6)],
        'rows_only_published_top': [[list(k), v] for k, v in only_p.most_common(6)],
        'waymo_top_row_deg': {'min': float(top.min()), 'median': float(np.median(top)), 'max': float(top.max()),
                              'below_published_2.209': int((top < 2.209).sum()),
                              'below_measured_2.190': int((top < meas[5]).sum())},
    }
    json.dump(res, open(out, 'w'), indent=1)
    for k, v in res.items():
        print(k, v)


if __name__ == '__main__':
    main(sys.argv[1])
