"""W->L_40 beside W->N in the style of the manuscript's Fig. 3 (user 2026-12-28, w2l40_range_views_dump.py). ANALYSIS, illustration.

(a) The elevations of the three sensors' lines: Waymo's TOP (median over the calibration file), Lyft-40 (item 146's table from
    TRAIN clouds) and nuScenes-32 (published, 1.33 deg). Shaded: the directions of cars 10 to 50 m away.
(b)-(h) Range views about the sensor origin, 40 deg of azimuth, one scale, points coloured by range, points on cars orange, by
    the labels of a source frame (black boxes) and the teacher's car pseudo-labels of a target frame (green, dashed).
Run inside the container: python3 analysis/w2l40_range_views_fig.py --w 2 --l 0 --out <pdf>   (also writes a PNG beside it)
"""
import argparse
import json
import pickle
import sys

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, '/home/koyama/code/paper_lidar2lidar_detection/draft_20261102/scripts')
from common import plt, INK, INK2, MUTED, SERIES  # noqa: E402

D = '/home/koyama/data/w2l40_views/'
ORANGE, PSEUDO, MAGENTA = SERIES[1], '#006b12', '#c2407c'
CM = LinearSegmentedColormap.from_list('range', ['#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])   # Fig. 1's scale
DASH = (0, (3.2, 1.6))
RMAX, HALF, ELO, EHI = 75.0, 20.0, -18.0, 9.6


def on_cars(p, boxes):
    hit = np.zeros(len(p), bool)
    for b in np.asarray(boxes, float):
        q = p - b[None, :3]
        c, s = np.cos(b[6]), np.sin(b[6])
        u, v = q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c
        hit |= ((np.abs(u) <= b[3] / 2 + 0.05) & (np.abs(v) <= b[4] / 2 + 0.05) & (q[:, 2] <= b[5] / 2 + 0.05) & (q[:, 2] >= -b[5] / 2 + 0.20))
    return hit


def box_edges(b, n=12):
    k = np.array([[i, j, l] for i in (-.5, .5) for j in (-.5, .5) for l in (-.5, .5)])
    c, s = np.cos(b[6]), np.sin(b[6])
    u = k * np.asarray(b[3:6], float)
    v = np.stack([b[0] + u[:, 0] * c - u[:, 1] * s, b[1] + u[:, 0] * s + u[:, 1] * c, b[2] + u[:, 2]], 1)
    t = np.linspace(0, 1, n)[:, None]
    return np.stack([v[i] * (1 - t) + v[j] * t for i in range(8) for j in range(i + 1, 8) if (k[i] != k[j]).sum() == 1])


def range_view(ax, name, target=False, boxes=None):
    d = np.load(D + name + '.npz', allow_pickle=True)
    o, centre = d['origin'].astype(float), float(d['centre_deg'])
    p = d['points'][:, :3].astype(float)
    q = p - o
    rng = np.hypot(q[:, 0], q[:, 1])
    az = (np.degrees(np.arctan2(q[:, 1], q[:, 0])) - centre + 180) % 360 - 180
    el = np.degrees(np.arctan2(q[:, 2], rng))
    m = np.abs(az) <= HALF
    g = d['gt_boxes']
    cars = boxes if boxes is not None else (d['pseudo_labels'] if target else g[g[:, 7] == 1])
    car = m & on_cars(p, cars)
    n = int(m.sum())
    m &= ~car
    k = np.argsort(rng[m])
    size = 0.55 if n < 5000 else 0.32
    ax.scatter(az[m][k], el[m][k], s=size, c=rng[m][k], cmap=CM, vmin=0, vmax=RMAX, linewidths=0, rasterized=True)
    ax.scatter(az[car], el[car], s=size * 1.2, color=ORANGE, linewidths=0, rasterized=True)
    for b in sorted(cars, key=lambda b: -np.hypot(b[0] - o[0], b[1] - o[1])):
        e3 = box_edges(b) - o
        a = (np.degrees(np.arctan2(e3[..., 1], e3[..., 0])) - centre + 180) % 360 - 180
        e = np.degrees(np.arctan2(e3[..., 2], np.hypot(e3[..., 0], e3[..., 1])))
        if a.max() - a.min() > 90 or a.min() > HALF or a.max() < -HALF:
            continue
        lw = 0.6 if np.hypot(b[0] - o[0], b[1] - o[1]) < 30 else 0.4
        for c, w in (('white', lw + 0.7), (PSEUDO if target else INK, lw)):
            dash = target and c != 'white'
            ax.add_collection(LineCollection(np.stack([a, e], -1), colors=c, linewidths=w, zorder=3, linestyles=DASH if dash else '-',
                                             capstyle='butt' if dash else 'round'))
    ax.set_xlim(HALF, -HALF)
    ax.set_ylim(ELO, EHI)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED)
        s.set_linewidth(0.5)
    ax.text(0.98, 0.03, '%s pts' % format(len(p), ','), transform=ax.transAxes, ha='right', va='bottom', fontsize=5.4, color=INK2,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.85))
    print('%-24s %6d points, %5d in the panel, %4d on cars, lines %d, %s' % (name, len(p), n, car.sum(), len(np.unique(d['line'])), d['frame_id']))
    return cars


def below(ax, text):
    ax.annotate(text, xy=(0.5, 0), xycoords='axes fraction', xytext=(0, -3), textcoords='offset points', ha='center', va='top',
                fontsize=6.3, color=INK2, linespacing=1.15)


def tag(ax, text):
    ax.text(0.03, 0.96, text, transform=ax.transAxes, ha='left', va='top', fontsize=6.3, color=INK, fontweight='bold',
            bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))


def arrow(fig, a, b, y=None):
    pa, pb = a.get_position(), b.get_position()
    ya, yb = (pa.y0 + pa.y1) / 2, (pb.y0 + pb.y1) / 2
    fig.patches.append(FancyArrowPatch((pa.x1 + 0.003, ya if y is None else y), (pb.x0 - 0.003, yb), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=7, color=MAGENTA, linewidth=0.8))


def line_tables():
    calib = pickle.load(open('/home/koyama/data/waymo_top_calib/top_calib.pkl', 'rb'))
    w = np.median([np.sort(np.degrees(np.asarray(v['inclinations'], float))) for v in calib.values()], 0)
    l40 = np.array(json.load(open('/home/koyama/data/item146/part2/lyft40_lattice.json'))['elevations_deg'], float)
    return [('Waymo\n64 lines', w), ('Lyft-40\n40 lines', l40), ('nuScenes\n32 lines', np.linspace(10.67, -30.67, 32))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--w', type=int, default=2)
    ap.add_argument('--l', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    H = 3.05
    fig = plt.figure(figsize=(7.16, H))
    ax = fig.add_axes([0.05, 0.175, 0.155, 0.755])
    ax.axhspan(-11.2, -0.6, color='#f3e3da', zorder=0, linewidth=0)
    for i, (name, t) in enumerate(line_tables()):
        ax.hlines(t, i - 0.36, i + 0.36, color=INK, lw=0.55)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-32, 12)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for n, _ in line_tables()], fontsize=5.4)
    ax.tick_params(length=0, pad=2)
    ax.set_ylabel('elevation of the lines (deg)', fontsize=6.3, labelpad=1)
    ax.text(-0.5, -31.3, 'shaded: cars at\n10 to 50 m', fontsize=5.4, color=INK2, ha='left', va='bottom', linespacing=1.15)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.annotate('(a) laser lines', xy=(0.5, 0), xycoords='axes fraction', xytext=(0, -17.5), textcoords='offset points', ha='center', va='top', fontsize=6.3, color=INK2)
    X, WI = [0.232, 0.434, 0.608, 0.782], 0.160
    HI = WI * 7.16 / H * (EHI - ELO) / (2 * HALF)
    y1, y2 = 0.93 - HI, 0.475 - HI
    rec = fig.add_axes([X[0], (y1 + y2) / 2, WI, HI])
    up, lo = ([fig.add_axes([x, y, WI, HI]) for x in X[1:]] for y in (y1, y2))
    W = 'W%d_waymo_' % a.w
    cars = range_view(rec, W + 'recorded')
    range_view(up[0], W + 'L40scanpattern', boxes=cars)
    range_view(up[1], W + 'L40random', boxes=cars)
    range_view(up[2], 'L%d_lyft40_target' % a.l, True)
    range_view(lo[0], W + 'Nscanpattern', boxes=cars)
    range_view(lo[1], W + 'Nrandom', boxes=cars)
    range_view(lo[2], 'N1_nuscenes_target', True)
    for x, t in zip([rec] + up + lo, ['(b) Waymo, 1 frame', '(c) Lyft-40\'s scan pattern', '(d) random, equal density', '(e) Lyft-40, pseudo-lab.',
                                     '(f) nuScenes\' scan pattern', '(g) random, equal density', '(h) nuScenes, pseudo-lab.']):
        below(x, t)
    for x, t in zip([rec] + up + lo, ['source', 'method', 'control', 'target', 'method', 'control', 'target']):
        tag(x, t)
    arrow(fig, rec, up[0], (y1 + y2) / 2 + HI * 0.72)
    arrow(fig, rec, lo[0], (y1 + y2) / 2 + HI * 0.28)
    for y, t in ((y1, 'W$\\rightarrow$L$_{40}$'), (y2, 'W$\\rightarrow$N')):
        fig.text(X[0] + WI / 2, y + HI * (0.93 if y == y1 else 0.02), t, fontsize=7.5, color=MAGENTA, ha='center', va='center')
    bar = fig.add_axes([0.951, y2, 0.009, y1 + HI - y2])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, RMAX), cmap=CM), cax=bar)
    cb.set_ticks([0, 25, 50, 75])
    cb.set_ticklabels(['0', '25', '50', '75+'])
    cb.outline.set_linewidth(0.4)
    bar.tick_params(length=0, pad=1.5, labelsize=5.8)
    bar.set_ylabel('range (m)', fontsize=6.2, labelpad=1.5)
    key = fig.add_axes([X[0], 0.0, X[3] + WI - X[0], 0.05])
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.axis('off')
    for x, c, t in ((0.10, None, 'points on a car'), (0.40, INK, 'car label (source)'), (0.68, PSEUDO, 'car pseudo-label (target)')):
        if c is None:
            key.scatter([x], [0.5], s=9, color=ORANGE, linewidths=0)
        else:
            key.plot([x - 0.022, x + 0.012], [0.5, 0.5], color=c, lw=0.9, ls=DASH if c == PSEUDO else '-')
        key.text(x + 0.02, 0.47, t, ha='left', va='center', fontsize=6.0, color=INK)
    fig.savefig(a.out, dpi=450)
    fig.savefig(a.out.replace('.pdf', '.png'), dpi=330)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
