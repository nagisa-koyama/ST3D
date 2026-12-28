"""How the scan-pattern downsampling picks Waymo's lines (user 2026-12-28: 「対応ビームを矢印で結んで、サンプリング後を右に示す」, after
"この左側の図が可変ビーム間隔の説明として分かりやすい" on panel (a) of w2l40_range_views_fig.py). ANALYSIS, illustration, no labels.

Per pair, left to right: the 64 lines of Waymo's top LiDAR (median elevation over the calibration file), the target's lines, and the
Waymo lines that remain. An arrow joins each target line inside Waymo's field of view with the Waymo line nearest in elevation, as
waymo_rings.ring_pattern_mask does (called here, so the drawn selection is the training code's).
Lyft-40: item 146's table measured on TRAIN clouds. nuScenes: the published 1.33 deg spacing from +10.67 deg; training draws the offset of
this grid at random per sample, so W->N shows one draw.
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
HALF, YLIM = 0.31, (-19.2, 11.6)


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


def panel(ax, w, target, name, n_target, title):
    pairs = match(w, target)
    kept = sorted({i for _, i in pairs})
    matched = np.array([t for t, _ in pairs])
    ax.axhspan(-11.2, -0.6, color=BAND, zorder=0, linewidth=0)
    for i, e in enumerate(w):
        on = i in kept
        ax.hlines(e, -HALF, HALF, color=KEPT if on else DROPPED, lw=0.9 if on else 0.7, zorder=3 if on else 2)
    ax.hlines(w[kept], 2 - HALF, 2 + HALF, color=KEPT, lw=0.9, zorder=3)
    seen = target[(target > YLIM[0]) & (target < YLIM[1])]
    for t in seen:
        m = np.isclose(matched, t).any()
        ax.hlines(t, 1 - HALF, 1 + HALF, color=INK, lw=0.9 if m else 0.7, linestyles='-' if m else (0, (2.2, 1.6)), zorder=3)
    for t, i in pairs:
        ax.annotate('', xy=(1 - HALF - 0.015, t), xytext=(HALF + 0.015, w[i]), zorder=4,
                    arrowprops=dict(arrowstyle='-|>', mutation_scale=3.6, color=ARROW, lw=0.45, shrinkA=0, shrinkB=0))
    ax.set_xlim(-0.42, 2.42)
    ax.set_ylim(*YLIM)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Waymo\n64 lines', '%s\n%d lines' % (name, n_target), 'Waymo, downsampled\n%d lines' % len(kept)], fontsize=6.6, color=INK)
    ax.tick_params(length=0, pad=3, labelsize=6.6)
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
    a = ap.parse_args()
    w, l40, nus = tables()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.75), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.94, bottom=0.145, wspace=0.05)
    panel(axes[0], w, l40, 'Lyft-40', 40, 'W$\\rightarrow$L$_{40}$')
    panel(axes[1], w, nus, 'nuScenes', 32, 'W$\\rightarrow$N')
    axes[1].spines['left'].set_visible(False)
    axes[0].set_ylabel('elevation of the lines (deg)', fontsize=7)
    note = dict(fontsize=6.2, color=INK2, va='center', ha='left', linespacing=1.2)
    for ax, y, t in ((axes[0], 5.2, '5 lines above\nWaymo\'s field'), (axes[1], 6.7, '7 lines above\nWaymo\'s field'),
                     (axes[1], -18.55, '10 lines below the field')):
        ax.text(1 + HALF + 0.05, y, t, **note)
    for ax, y0, y1, t in ((axes[0], 2.19, -5.88, '0.33°'), (axes[0], -5.88, -15.48, '1.0°'), (axes[1], 1.34, -17.33, '1.33°')):
        x = 1 + HALF + 0.055
        ax.plot([x, x + 0.03, x + 0.03, x], [y0 - 0.1, y0 - 0.1, y1 + 0.1, y1 + 0.1], color=INK2, lw=0.6, zorder=4)
        ax.text(x + 0.055, (y0 + y1) / 2, t, fontsize=6.2, color=INK2, va='center', ha='left', zorder=5)
    key = fig.add_axes([0.065, 0.0, 0.93, 0.055])
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.axis('off')
    for x, c, ls, t in ((0.00, KEPT, '-', 'line kept'), (0.125, DROPPED, '-', 'line dropped'), (0.275, INK, (0, (2.2, 1.6)), 'target line without a Waymo line'),
                        (0.555, None, None, 'nearest in elevation')):
        if c:
            key.plot([x, x + 0.03], [0.5, 0.5], color=c, lw=1.1, ls=ls)
        else:
            key.annotate('', xy=(x + 0.032, 0.5), xytext=(x, 0.5), arrowprops=dict(arrowstyle='-|>', mutation_scale=5, color=ARROW, lw=0.7, shrinkA=0, shrinkB=0))
        key.text(x + 0.038, 0.47, t, fontsize=6.4, color=INK, va='center')
    key.fill_between([0.76, 0.79], 0.25, 0.75, color=BAND, linewidth=0)
    key.text(0.798, 0.47, 'cars at 10 to 50 m', fontsize=6.4, color=INK, va='center')
    fig.savefig(a.out, dpi=450)
    fig.savefig(a.out.replace('.pdf', '.png'), dpi=300)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
