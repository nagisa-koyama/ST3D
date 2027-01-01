"""Item 190b (experiments_md 20261003_05 §5), ANALYSIS: item 190 with the surfaces of an object taken from the faces of its labelled box (user, 2027-01-01).

Item 190 calls a surface "scanned" only between two recorded lines, so the edge of a face above its highest or below its lowest line counts as another surface. Here,
for the points of a labelled object:

    face        the nearest of the box's four sides and its top
    common      the recorded cloud holds a point of the same object on the same face within 0.2 m sideways (azimuth x range), and on a side face the point's height
                lies between the lowest and the highest recorded point of that face, each widened by one gap between two lines at the point's range
    on a line   within 1/8 of the gap of a recorded TOP line at the point's azimuth, at a range within 0.5 m of the line's

    on = common and on a line, any = common, all = every point of the object.
Background points, the number of points per group, the clouds, the drawing and the teachers are item 190's.

    python analysis/item190b_faces.py check | run | read --out DIR ...      as item190_number_pattern_surface.py
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import analysis.item190_number_pattern_surface as M  # noqa: E402

A, B = M.A, M.B
SIDE, NEAR = 0.2, 0.5                                                   # metres
TOP_FACE = 4


def line_gaps(inclinations):
    """Gap in radians around every TOP line, row 0 highest: the mean distance to its neighbours."""
    d = -np.diff(np.sort(np.asarray(inclinations, np.float64))[::-1]); return np.concatenate([d[:1], (d[1:] + d[:-1]) / 2, d[-1:]])


def view(p, ext):
    """Azimuth, elevation and range from the TOP LiDAR, and its range-image column."""
    from pcdet.datasets.waymo.waymo_rings import W_TOP, top_columns_and_elevations
    col, el = top_columns_and_elevations(p, ext); q = p[:, :3] - np.asarray(ext)[:3, 3]; return np.arctan2(q[:, 1], q[:, 0]), el, np.linalg.norm(q, axis=1), col.astype(int) % W_TOP


def to_line(el, r, col, el_map, r_map, gaps):
    """Distance to the nearest recorded line at the point's azimuth and range, in gaps (inf without one)."""
    if not len(el):
        return np.zeros(0)
    with np.errstate(invalid='ignore'):
        d = np.abs(el_map[:, col] - el) / gaps[:, None]; d[~(np.abs(r_map[:, col] - r) <= NEAR)] = np.inf
    return d.min(0)


def faces(local, b):
    return np.argmin(np.stack([b[3] / 2 - local[:, 0], b[3] / 2 + local[:, 0], b[4] / 2 - local[:, 1], b[4] / 2 + local[:, 1], b[5] / 2 - local[:, 2]]), 0)


def common(f, az, z, r, gap, f_rec, az_rec, z_rec):
    """Which points lie on the part of their face that the recorded points cover. gap: metres between two lines at the point."""
    out = np.zeros(len(f), bool)
    for k in np.unique(f_rec):
        i, q = np.flatnonzero(f == k), f_rec == k; a = np.sort(az_rec[q]); a = np.concatenate([a - 2 * np.pi, a, a + 2 * np.pi]); j = np.clip(np.searchsorted(a, az[i]), 1, len(a) - 1); ok = np.minimum(np.abs(a[j] - az[i]), np.abs(a[j - 1] - az[i])) * r[i] <= SIDE
        out[i] = ok if k == TOP_FACE else ok & (z[i] >= z_rec[q].min() - gap[i]) & (z[i] <= z_rec[q].max() + gap[i])
    return out


def face_pools(acc, one, g, mine, boxes, maps, cal, ph):
    """Item 190's pools, with the points of labelled objects judged by the faces of their boxes."""
    ext, inc = cal['extrinsic'], np.sort(np.asarray(cal['inclinations'], np.float64)); gaps = line_gaps(inc); pool = M.pools(ph); obj = np.flatnonzero(g < len(boxes)); pool['on'][obj] = pool['any'][obj] = False
    order = obj[np.argsort(g[obj], kind='stable')]; cut = np.searchsorted(g[order], np.arange(len(boxes) + 1))
    for n, b in enumerate(boxes):
        i, rec = order[cut[n]:cut[n + 1]], np.flatnonzero(mine == n)
        if not len(i) or not len(rec):
            continue
        az, el, r, col = view(acc[i], ext); local, local_rec = A.in_box(acc[i], b, 0.1)[1], A.in_box(one[rec], b, 0.1)[1]; gap = np.interp(el, inc, gaps[::-1]) * r
        ok = common(faces(local, b), az, local[:, 2], r, gap, faces(local_rec, b), view(one[rec], ext)[0], local_rec[:, 2]); pool['any'][i] = ok; pool['on'][i] = ok & (to_line(el, r, col, *maps, gaps) < 1 / 8)
    return pool


def draw(pool, g, mine, rate, rng):
    """Item 190's draw from given pools: arm -> drawn candidates, and the recorded points that fill every arm up."""
    m = len(rate); want = np.round(np.bincount(mine, minlength=m) * rate).astype(int); n = np.min([np.bincount(g[v], minlength=m) for v in pool.values()] + [want], 0)
    return {a: M.first(np.flatnonzero(v), g, n, rng) for a, v in pool.items()}, M.first(np.arange(len(mine)), mine, want - n, rng)


class Clouds(M.Clouds):
    def split(self, info):
        one, row, ext = self.recorded(info); acc, boxes = self.aligned(info); acc = acc[A.inside(acc, self.shift, self.pcr)]; maps = M.line_maps(one[row >= 0], row[row >= 0], ext); ph = M.phases(acc, *maps, ext); nb = len(self.q); rate = np.maximum(self.q * self.c, 1.0)
        one = one[A.inside(one, self.shift, self.pcr)]; g, mine = M.groups(acc, boxes, self.shift, nb), M.groups(one, boxes, self.shift, nb); at = np.array([min(int(np.hypot(b[0] + self.shift[0], b[1] + self.shift[1]) / B.BIN), nb - 1) for b in boxes], int)
        pool = face_pools(acc, one, g, mine, boxes, maps, self.calib[info['point_cloud']['lidar_sequence']], ph); return (one, acc, ph, g) + draw(pool, g, mine, np.concatenate([rate[at], rate]), np.random.default_rng([190, info['point_cloud']['sample_idx'], len(one)])) + (boxes,)


if __name__ == '__main__':
    M.Clouds = Clouds; M.main('item190b')
