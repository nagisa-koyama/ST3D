"""KEEP_SCANNED_SURFACES (experiments_md episodes/20270102_01, item 195; ANALYSIS, training only): of an accumulated nuScenes cloud, the
points of the other frames that lie on a surface which the present frame scans, on one of its lines or between two.

Accumulation puts points between the scan lines AND shows surfaces that the present position of the sensor does not see. This keeps the
first change and takes the second away. The rule is item 190b's, which item 193 used on Waymo (tools/analysis/item190b_faces.py,
item193_accumulated_top.py; tests/test_item195_scanned_surfaces.py compares the two):

    labelled object   (its present box, 0.1 m wider and higher) each point belongs to the nearest of four sides and the top; it stays if the present frame has a
                      point of the same object on the same face within 0.2 m sideways (azimuth x range) and, on a side, if its height lies between
                      that face's lowest and highest present point, each widened by one line gap at the point's range
    background        two neighbouring present lines around the point's elevation both returned at its azimuth, at ranges around its own (+- 0.3 m)

An object without a present point has no scanned surface. All coordinates are the present LIDAR_TOP frame's (sensor at the origin).
"""
import numba as nb
import numpy as np

N_RINGS, N_COLS = 32, 1084                                              # HDL-32E at 20 Hz: 0.332 deg per column
LINE_GAP = np.radians(41.33 / 31)                                       # uniform, +10.67 to -30.67 deg
MARGIN, SIDE, TOL = 0.1, 0.2, 0.3                                       # metres
TOP_FACE = 4


def angles(p):
    """Azimuth, elevation, range and range-image column."""
    az = np.arctan2(p[:, 1], p[:, 0]); r = np.linalg.norm(p[:, :3], axis=1)
    return az, np.arcsin(np.clip(p[:, 2] / np.maximum(r, 1e-6), -1.0, 1.0)), r, np.floor((az + np.pi) / (2 * np.pi) * N_COLS).astype(int) % N_COLS


def range_image(one, ring):
    """(rings x columns) elevation and range of the present frame, row 0 the highest line; an empty cell takes a neighbouring column's value, else NaN."""
    _, el, r, col = angles(one); row = N_RINGS - 1 - ring.astype(int); out = []
    for v in (el, r):
        m = np.full((N_RINGS, N_COLS), np.nan); m[row, col] = v
        for s in (1, -1):
            m = np.where(np.isnan(m), np.roll(m, s, 1), m)
        out.append(m)
    return out


@nb.njit(cache=True)
def between_lines(el, r, col, E, R, tol):
    """Whether two neighbouring present lines around the point both returned at its azimuth, at ranges around its own."""
    out = np.zeros(len(el), np.bool_)
    for n in range(len(el)):
        k = col[n]
        for j in range(E.shape[0] - 1):
            if E[j + 1, k] <= el[n] < E[j, k]:
                a, b = R[j, k], R[j + 1, k]
                if min(a, b) - tol <= r[n] <= max(a, b) + tol:
                    out[n] = True
                    break
    return out


@nb.njit(cache=True)
def owner(p, boxes, margin):
    """Index of the last box (grown by `margin` sideways and upwards, not below: the ground) that holds each point, -1 without one."""
    out = np.full(len(p), -1, np.int64)
    for i in range(len(boxes)):
        b = boxes[i]; co, si = np.cos(b[6]), np.sin(b[6]); reach = np.hypot(b[3] / 2 + margin, b[4] / 2 + margin)
        for n in range(len(p)):
            dx, dy = p[n, 0] - b[0], p[n, 1] - b[1]
            if abs(dx) > reach or abs(dy) > reach:
                continue
            if abs(dx * co + dy * si) <= b[3] / 2 + margin and abs(-dx * si + dy * co) <= b[4] / 2 + margin and -b[5] / 2 <= p[n, 2] - b[2] <= b[5] / 2 + margin:
                out[n] = i
    return out


def local(p, b):
    d = p[:, :3].astype(np.float64) - b[:3]; co, si = np.cos(b[6]), np.sin(b[6]); return np.stack([d[:, 0] * co + d[:, 1] * si, -d[:, 0] * si + d[:, 1] * co, d[:, 2]], 1)


def face_of(q, b):
    return np.argmin(np.stack([b[3] / 2 - q[:, 0], b[3] / 2 + q[:, 0], b[4] / 2 - q[:, 1], b[4] / 2 + q[:, 1], b[5] / 2 - q[:, 2]]), 0)


def on_covered_part(f, az, z, r, f_one, az_one, z_one):
    """Which points of an object lie on the part of their face that the object's present points cover."""
    out = np.zeros(len(f), bool)
    for k in np.unique(f_one):
        i, q = np.flatnonzero(f == k), f_one == k
        if not len(i):
            continue
        a = np.sort(az_one[q]); a = np.concatenate([a - 2 * np.pi, a, a + 2 * np.pi]); j = np.clip(np.searchsorted(a, az[i]), 1, len(a) - 1)
        ok = np.minimum(np.abs(a[j] - az[i]), np.abs(a[j - 1] - az[i])) * r[i] <= SIDE
        if k != TOP_FACE:
            ok &= (z[i] >= z_one[q].min() - LINE_GAP * r[i]) & (z[i] <= z_one[q].max() + LINE_GAP * r[i])
        out[i] = ok
    return out


def scanned(acc, one, ring, boxes):
    """Mask over `acc` (points of the other frames): on a surface that the present frame `one` (with its ring index, 0 the lowest) scans.
    `boxes`: every labelled object of the present frame, (n, 7)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 7); out = np.zeros(len(acc), bool)
    if not len(acc):
        return out
    az, el, r, col = angles(acc); az1 = angles(one)[0]; mine, g = owner(one[:, :3].astype(np.float64), boxes, MARGIN), owner(acc[:, :3].astype(np.float64), boxes, MARGIN)
    bg = g < 0; out[bg] = between_lines(el[bg], r[bg], col[bg], *range_image(one, ring), TOL)
    for n in np.unique(g[~bg]):
        q = np.flatnonzero(mine == n)
        if not len(q):
            continue
        i = np.flatnonzero(g == n); b = boxes[n]; p, p1 = local(acc[i], b), local(one[q], b)
        out[i] = on_covered_part(face_of(p, b), az[i], p[:, 2], r[i], face_of(p1, b), az1[q], p1[:, 2])
    return out
