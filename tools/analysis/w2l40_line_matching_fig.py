"""How the scan-pattern downsampling picks Waymo's lines (user 2026-12-28: 「対応ビームを矢印で結んで、サンプリング後を右に示す」, after
"この左側の図が可変ビーム間隔の説明として分かりやすい" on panel (a) of w2l40_range_views_fig.py; the column of the remaining lines alone was
removed on 「downsampledは冗長なので消す」, since the blue lines of the left column show them). ANALYSIS, illustration, no labels.

Per pair, left to right: the 64 lines of Waymo's top LiDAR (median elevation over the calibration file; blue = kept) and the target's
lines. An arrow joins each target line inside Waymo's field of view with the Waymo line nearest in elevation, as
waymo_rings.ring_pattern_mask does (called here, so the drawn selection is the training code's).
Lyft-40: item 146's table measured on TRAIN clouds. nuScenes: the published 1.33 deg spacing from +10.67 deg; training draws the offset of
this grid at random per sample, so W->N shows one draw.
The shading is the elevations of a car 10 to 50 m away, seen from Waymo's sensor on flat ground: atan((0.2 - h) / 10 m) to atan((1.55 - h) / 50 m)
for a car body from 0.2 to 1.55 m and h = 2.184 m. Measured on 200 TRAIN frames, 92 % of Waymo's points on such cars lie inside
(w2l40_car_elevations.py). --band voxel draws the detector's voxel layers at --range m instead (tried and not taken, user 2026-12-28).
Run inside the container from ST3D/tools: python3 analysis/w2l40_line_matching_fig.py --out <pdf>   (also writes a PNG beside it)
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/koyama/code/paper_lidar2lidar_detection/draft_20261102/scripts')
from common import plt, INK, INK2  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _init_path  # noqa: E402,F401
from pcdet.datasets.waymo.waymo_rings import ring_pattern_mask  # noqa: E402

KEPT, DROPPED, ARROW, BAND = '#2370cd', '#c3c6cc', '#c2407c', '#f3e3da'
BAND2 = '#fbf6f2'
HALF, YLIM = 0.31, (-19.2, 11.6)
GRID_Z, LAYER = (-2.0, 4.0), 0.15                                    # POINT_CLOUD_RANGE and VOXEL_SIZE of both configs
SENSOR_Z = {'Waymo': 2.184, 'Lyft-40': 1.68, 'nuScenes': 1.75}       # in the grid's frame: TOP extrinsic, SHIFT_COOR of both targets
CAR_BAND = [float(np.degrees(np.arctan2(z - SENSOR_Z['Waymo'], d))) for z, d in ((0.2, 10.0), (1.55, 50.0))]


def layers(ax, x, sensor, rng):
    """The grid's layers at `rng` m as alternating tints, in elevation about the sensor."""
    z = np.arange(GRID_Z[0], GRID_Z[1] + 1e-6, LAYER)
    e = np.degrees(np.arctan2(z - SENSOR_Z[sensor], rng))
    for k in range(len(e) - 1):
        ax.fill_between([x - HALF, x + HALF], e[k], e[k + 1], color=BAND if k % 2 else BAND2, linewidth=0, zorder=0)
    return e


def tables():
    calib = pickle.load(open('/home/koyama/data/waymo_top_calib/top_calib.pkl', 'rb'))
    w = np.median([np.sort(np.degrees(np.asarray(v['inclinations'], float)))[::-1] for v in calib.values()], 0)
    l40 = np.array(json.load(open('/home/koyama/data/item146/part2/lyft40_lattice.json'))['elevations_deg'], float)
    return w, l40, np.linspace(10.67, -30.67, 32)


def match(w, target):
    """[(target line, index of its Waymo line)] inside Waymo's field of view; the set equals the training code's."""
    inside = target[(target >= w.min()) & (target <= w.max())]
    pairs = [(t, int(np.argmin(np.abs(w - t)))) for t in inside]
    beam = np.arange(len(w))
    _, kept = ring_pattern_mask(beam, np.zeros(len(w), int), np.radians(w), None, None, 0.0, 0.0, elevations_deg=target)
    assert sorted({i for _, i in pairs}) == sorted(kept.tolist()), 'the drawn selection is not the training code\'s'
    return pairs


def panel(ax, w, target, name, n_target, title, band, rng):
    pairs = match(w, target)
    kept = sorted({i for _, i in pairs})
    matched = np.array([t for t, _ in pairs])
    if band == 'cars':
        ax.axhspan(*CAR_BAND, color=BAND, zorder=0, linewidth=0)
    else:
        for x, n in ((0, 'Waymo'), (1, name)):
            e = layers(ax, x, n, rng)
            print('%s: grid at %g m from %.1f to %.1f deg, %d layers, %.2f deg each at the horizon' % (n, rng, e[0], e[-1], len(e) - 1, np.degrees(LAYER / rng)))
    for i, e in enumerate(w):
        on = i in kept
        ax.hlines(e, -HALF, HALF, color=KEPT if on else DROPPED, lw=0.8 if on else 0.55, zorder=3 if on else 2)
    seen = target[(target > YLIM[0]) & (target < YLIM[1])]
    for t in seen:
        m = np.isclose(matched, t).any()
        ax.hlines(t, 1 - HALF, 1 + HALF, color=INK, lw=0.8 if m else 0.6, linestyles='-' if m else (0, (2.2, 1.6)), zorder=3)
    for t, i in pairs:
        ax.annotate('', xy=(1 - HALF - 0.015, t), xytext=(HALF + 0.015, w[i]), zorder=4,
                    arrowprops=dict(arrowstyle='-|>', mutation_scale=3.0, color=ARROW, lw=0.4, shrinkA=0, shrinkB=0))
    ax.set_xlim(-0.36, 1.98)
    ax.set_ylim(*YLIM)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Waymo\n%d of 64 kept' % len(kept), '%s\n%d lines' % (name, n_target)], fontsize=6.2, color=INK)
    ax.tick_params(length=0, pad=2, labelsize=6.2)
    for s in ('top', 'right', 'bottom'):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=8, color=INK, pad=5)
    above, below = int((target > w.max()).sum()), int((target < w.min()).sum())
    print('%s: %d of %d lines matched, %d above and %d below Waymo\'s field, %d Waymo lines kept, largest distance %.2f deg' % (
        name, len(pairs), len(target), above, below, len(kept), max(abs(w[i] - t) for t, i in pairs)))
    return above, below


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--band', choices=['voxel', 'cars'], default='cars')
    ap.add_argument('--range', type=float, default=20.0)
    a = ap.parse_args()
    w, l40, nus = tables()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 4.3), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.998, top=0.945, bottom=0.165, wspace=0.03)
    panel(axes[0], w, l40, 'Lyft-40', 40, 'W$\\rightarrow$L$_{40}$', a.band, a.range)
    panel(axes[1], w, nus, 'nuScenes', 32, 'W$\\rightarrow$N', a.band, a.range)
    axes[1].spines['left'].set_visible(False)
    axes[0].set_ylabel('elevation of the lines (deg)', fontsize=7)
    note = dict(fontsize=5.8, color=INK2, va='center', ha='left', linespacing=1.15)
    for ax, y, t in ((axes[0], 5.2, '5 above\nWaymo\'s\nfield'), (axes[1], 6.7, '7 above\nWaymo\'s\nfield'),
                     (axes[1], -18.55, '10 below')):
        ax.text(1 + HALF + 0.05, y, t, **note)
    for ax, y0, y1, t in ((axes[0], 2.19, -5.88, '0.33°'), (axes[0], -5.88, -15.48, '1.0°'), (axes[1], 1.34, -17.33, '1.33°')):
        x = 1 + HALF + 0.055
        ax.plot([x, x + 0.03, x + 0.03, x], [y0 - 0.1, y0 - 0.1, y1 + 0.1, y1 + 0.1], color=INK2, lw=0.6, zorder=4)
        ax.text(x + 0.055, (y0 + y1) / 2, t, fontsize=5.8, color=INK2, va='center', ha='left', zorder=5)
    key = fig.add_axes([0.02, 0.0, 0.97, 0.085])
    key.set_xlim(0, 1)
    key.set_ylim(0, 2)
    key.axis('off')
    for x, y, c, ls, t in ((0.00, 1.5, KEPT, '-', 'line kept'), (0.27, 1.5, DROPPED, '-', 'line dropped'), (0.60, 1.5, None, None, 'nearest in elevation'),
                           (0.00, 0.5, INK, (0, (2.2, 1.6)), 'target line without a Waymo line')):
        if c:
            key.plot([x, x + 0.055], [y, y], color=c, lw=1.1, ls=ls)
        else:
            key.annotate('', xy=(x + 0.06, y), xytext=(x, y), arrowprops=dict(arrowstyle='-|>', mutation_scale=5, color=ARROW, lw=0.7, shrinkA=0, shrinkB=0))
        key.text(x + 0.072, y - 0.04, t, fontsize=5.9, color=INK, va='center')
    if a.band == 'cars':
        key.fill_between([0.60, 0.655], 0.2, 0.8, color=BAND, linewidth=0)
    else:
        for k in range(4):
            key.fill_between([0.60, 0.655], 0.1 + 0.2 * k, 0.3 + 0.2 * k, color=BAND if k % 2 else BAND2, linewidth=0)
    key.text(0.672, 0.46, 'cars at 10 to 50 m' if a.band == 'cars' else 'voxel layers at %g m' % a.range, fontsize=5.9, color=INK, va='center')
    fig.savefig(a.out, dpi=450)
    fig.savefig(a.out.replace('.pdf', '.png'), dpi=300)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
