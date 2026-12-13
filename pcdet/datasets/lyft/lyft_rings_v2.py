"""Lyft-64 laser rings, recovery v2 (experiments_md T05 §5, the Lyft-64 lattice term; v1 and its gate: 20261010_07).

v1 failed the pre-declared gate on the 64-beam platform (hosts a101 / a102) for two recorded reasons, and v2 changes
exactly those two steps. Everything else is v1's: the cloud is motion-compensated to the end of a 0.1 s rotation, the
stored order is laser-major (top laser first), the recovery undoes the compensation only to identify the lasers, and
thinning keeps the ORIGINAL points.

1. Where one laser's sweep ends and the next begins. v1 starts a new ring wherever the de-skewed azimuth's phase about
   one platform azimuth wraps. Two things break that on 64-beam clouds (measured on v1's already-seen frames):
   - points under ~2 m from the sensor (returns off the vehicle, at a fixed azimuth) sit inside a laser's sweep and
     wrap the phase on their own, giving the 65-125 "rings";
   - each laser has its own small horizontal offset, so a laser's first points can sit just before the platform
     azimuth and read as the END of a rotation (a fragment of a few points, de-skewed a whole rotation wrong).
   v2 cuts the laser-major order by the UNWRAPPED azimuth travel of the points >= `seg_rmin` from the sensor: each
   laser turns once, so laser k is the k-th turn of travel. Back-steps up to `back_tol_deg` stay back-steps and a gap
   of up to 360 - back_tol_deg (a laser that sees sky) stays a gap. A first or last block spanning under
   `seam_win_deg` of travel is a fragment of its neighbour and is merged into it. Near points take the laser of the
   stored-order neighbour. The per-laser firing phase is then unwrapped as in v1 (lyft_rings.unwrap_phase_by_ring),
   and after step 2 each cut is moved, within +-`seam_win_deg` of travel, to where the two lasers' elevations separate.
2. The vehicle's roll / pitch during the rotation. Lyft gives one ego pose per 0.2 s, so v1 de-skews with one
   constant angular velocity from the previous sweep. A pitch change inside the rotation then tilts every laser's cone
   by the same azimuth-dependent amount (up to ~0.2 deg against 64-beam's 0.17 deg line spacing), so far points sit
   nearer a neighbouring line. v2 (a) starts from the previous AND next sweep's poses (attitude and position quadratic
   in time through the three poses), and (b) fits the remaining roll / pitch change from the cloud itself: a rotation
   delta(tau) = A tau + B tau^2 about x and y (tau = firing time minus the reference time, 0 at the end of the
   rotation, where the compensation leaves no error), chosen so that each laser's far points lie on one cone. Four
   parameters per frame against tens of thousands of far points; label-free.

`recover` returns the de-skewed points, the ring per point (0 = top laser) and the ring elevations, like v1's
`deskew_and_rings`, so lyft_rings.ring_pattern_mask and v1's gate metrics apply unchanged.
"""
from dataclasses import dataclass, field

import numpy as np

from pcdet.datasets.lyft import lyft_rings as lr


@dataclass
class Config:
    n_lasers: int = 64             # the platform's line count (reported in Result.info['count_ok'])
    az_start_deg: float = -1.6499929524499515  # v1's platform sweep start (explore_20261010.json, standstill frames)
    seg_rmin: float = 3.0          # points nearer than this (m) do not steer the cut (vehicle returns at a fixed azimuth)
    back_tol_deg: float = 30.0     # a step back in azimuth up to this is a back-step, not a full forward turn
    start_tol_deg: float = 20.0    # a first point this far before the sweep start belongs to the first laser's start
    seam_win_deg: float = 6.0      # a laser's own horizontal offset moves its start this far at most (cut refinement)
    fit_rmin: float = 10.0         # far points used in the attitude fit (m)
    fit_stride: int = 3            # every n-th far point in the fit (speed)
    fit_trim_deg: float = 0.12     # residuals beyond this are left out of the next fit pass
    fit_iters: int = 4
    fit_quadratic: bool = True     # A tau + B tau^2 (4 parameters); False: A tau only (2)
    max_tilt_deg: float = 1.0      # a fitted attitude change larger than this over the rotation is refused (fallback)
    rounds: int = 1                # segment -> fit rounds before the final cut (2 measured: no gain, 1.6x the time)
    deskew_iters: int = 2


# Variants used by the diagnosis (tools/analysis/lyft64_rings_v2.py). 'v2' is the full method.
VARIANTS = {
    'seam': dict(seam=True, attitude=False, centred=False),
    'attitude': dict(seam=False, attitude=True, centred=True),
    'seam_centred': dict(seam=True, attitude=False, centred=True),
    'v2': dict(seam=True, attitude=True, centred=True),
}


@dataclass
class Result:
    q: np.ndarray
    ring: np.ndarray
    lev: np.ndarray
    info: dict = field(default_factory=dict)


def _rotvec(R):
    return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def motion_from(fr, centred=True):
    """Ego motion over the rotation as polynomials in tau (s; 0 at the reference time): attitude
    theta(tau) = a tau + b tau^2 and position p(tau) = c tau + d tau^2, both in the keyframe's LIDAR_TOP frame.

    `fr['sweeps'][0]` is the infos' previous sweep ({transform_matrix, time_lag > 0}); `fr.get('next_raw')` is
    (T, lag < 0) of the next sweep from the raw tables (T maps that sweep's sensor frame into this one). With both and
    `centred`, the quadratics pass through the three poses; otherwise the motion is constant-rate from the one
    available neighbour (v1's model when it is the previous sweep). None when neither exists."""
    pts = []
    for sw in (fr.get('sweeps') or [])[:1]:
        T, lag = sw.get('transform_matrix', None), sw.get('time_lag', 0.0)
        if T is not None and lag and lag > 0:
            pts.append((-float(lag), np.asarray(T, dtype=np.float64)))
    nx = fr.get('next_raw')
    if centred and nx is not None and nx[1] < 0:
        pts.append((-float(nx[1]), np.asarray(nx[0], dtype=np.float64)))
    if not pts:
        return None
    th = [(h, _rotvec(T[:3, :3]), T[:3, 3]) for h, T in pts]
    if len(th) == 1:
        h, r, t = th[0]
        z = np.zeros(3)
        return {'a': r / h, 'b': z, 'c': t / h, 'd': z}
    (h1, r1, t1), (h2, r2, t2) = th            # h1 < 0 < h2
    M = np.array([[h1, h1 * h1], [h2, h2 * h2]])
    Mi = np.linalg.inv(M)
    ab = Mi @ np.stack([r1, r2])
    cd = Mi @ np.stack([t1, t2])
    return {'a': ab[0], 'b': ab[1], 'c': cd[0], 'd': cd[1]}


def _coef(motion, extra):
    a = np.zeros(3) if motion is None else np.asarray(motion['a'], dtype=np.float64).copy()
    b = np.zeros(3) if motion is None else np.asarray(motion['b'], dtype=np.float64).copy()
    c = np.zeros(3) if motion is None else np.asarray(motion['c'], dtype=np.float64)
    d = np.zeros(3) if motion is None else np.asarray(motion['d'], dtype=np.float64)
    if extra is not None:
        a[:2] += extra[0]
        b[:2] += extra[1]
    return a, b, c, d


def _deskew_cols(X, Y, Z, motion, tau, extra=None):
    """Column form of deskew_poly (contiguous 1-D arrays; the per-frame hot path)."""
    a, b, c, d = _coef(motion, extra)
    t2 = tau * tau
    qx = X - (c[0] * tau + d[0] * t2)
    qy = Y - (c[1] * tau + d[1] * t2)
    qz = Z - (c[2] * tau + d[2] * t2)
    tx = a[0] * tau + b[0] * t2
    ty = a[1] * tau + b[1] * t2
    tz = a[2] * tau + b[2] * t2
    return qx - (ty * qz - tz * qy), qy - (tz * qx - tx * qz), qz - (tx * qy - ty * qx)


def deskew_poly(xyz, motion, tau, extra=None):
    """Points in the sensor frame at their firing time: y = R(tau)^T (x - p(tau)), first order in the rotation.
    `extra` = (A, B) adds a fitted attitude change about x / y (rad/s, rad/s^2) on top of `motion`."""
    xyz = np.asarray(xyz, dtype=np.float64)
    X, Y, Z = (np.ascontiguousarray(xyz[:, i]) for i in range(3))
    return np.stack(_deskew_cols(X, Y, Z, motion, np.asarray(tau, dtype=np.float64), extra), 1)


def _phase(az_deg, sign, a0):
    return (((np.asarray(az_deg) - a0) * sign) % 360.0) / 360.0


def segment_by_travel(qx, qy, sign, cfg, qz=None):
    """Laser per point from the unwrapped azimuth travel of the points >= cfg.seg_rmin m away (see the module doc).

    Laser k is the k-th turn of travel, counted from the platform start azimuth. Each laser's own horizontal offset
    moves its true start off the turn boundary by that offset, so (1) a first or last block spanning under
    cfg.seam_win_deg of travel is a fragment of its neighbour and is merged into it, and (2) with `qz` given (after the
    attitude step, when every cone is flat) each boundary is moved, within +-seam_win_deg of travel, to the cut that best
    separates the two lasers' elevations. Returns (ring per point, non-decreasing in stored order; the number of turns
    of travel). A turn that holds no point >= seg_rmin (a laser with no return) gets no ring: the count is then lower."""
    n = len(qx)
    r = np.hypot(qx, qy)
    keep = r >= cfg.seg_rmin
    rel = np.flatnonzero(keep)
    if len(rel) < 2:
        return np.zeros(n, dtype=np.int64), 1
    az = np.degrees(np.arctan2(qy[rel], qx[rel]))
    tol = cfg.back_tol_deg
    step = ((np.diff(az) * sign + tol) % 360.0) - tol
    ph0 = ((az[0] - cfg.az_start_deg) * sign) % 360.0
    if ph0 > 360.0 - cfg.start_tol_deg:          # the first laser's first points, just before the platform start
        ph0 -= 360.0
    U = np.empty(len(rel))
    U[0] = ph0
    np.cumsum(step, out=U[1:])
    U[1:] += ph0
    turn = np.maximum.accumulate(np.clip(np.floor(U / 360.0).astype(np.int64), 0, None))
    n_turns = int(turn[-1] + 1)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(turn)) + 1])     # first reliable index of each block
    ends = np.concatenate([starts[1:], [len(rel)]])
    W = cfg.seam_win_deg
    if len(starts) > 1 and U[ends[-1] - 1] - U[starts[-1]] < W:          # a tail fragment of the last laser
        starts = starts[:-1]
    if len(starts) > 1 and U[starts[1] - 1] - U[starts[0]] < W:          # a head fragment of the first laser
        starts = np.concatenate([[0], starts[2:]])
    if qz is not None and len(starts) > 1:
        el = np.degrees(np.arctan2(qz[rel], r[rel]))
        bnd = np.concatenate([starts, [len(rel)]])
        lev = np.array([np.median(el[a:b]) for a, b in zip(bnd[:-1], bnd[1:])])
        new = starts.copy()
        for k in range(1, len(starts)):
            j = starts[k]
            lo = int(np.searchsorted(U, U[j] - W, side='left'))
            hi = int(np.searchsorted(U, U[j] + W, side='right'))
            lo, hi = max(lo, starts[k - 1] + 1), min(hi, bnd[k + 1] - 1)
            if hi - lo < 2:
                continue
            e = el[lo:hi]
            a_cost = np.abs(e - lev[k - 1])
            b_cost = np.abs(e - lev[k])
            # cut c in [lo, hi]: points lo..c-1 to laser k-1, c..hi-1 to laser k
            cost = np.concatenate([[0.0], np.cumsum(a_cost)]) + np.concatenate([np.cumsum(b_cost[::-1])[::-1], [0.0]])
            new[k] = lo + int(np.argmin(cost))
        starts = np.maximum.accumulate(new)
    lab = np.zeros(len(rel), dtype=np.int64)
    lab[starts[1:]] = 1
    lab = np.cumsum(lab)
    # near points take the laser of the previous point >= seg_rmin (the first reliable point's before it)
    pos = np.cumsum(keep) - 1
    ring = lab[np.clip(pos, 0, len(rel) - 1)]
    ring = np.concatenate([[0], np.cumsum(np.diff(ring) > 0)]).astype(np.int64)   # consecutive labels
    return ring, n_turns


def ring_bounds(ring):
    """Start index of each ring and the end of the last, for a ring array non-decreasing in stored order."""
    return np.concatenate([[0], np.flatnonzero(np.diff(ring)) + 1, [len(ring)]])


def unwrap_phase_contiguous(phase, bounds):
    """lyft_rings.unwrap_phase_by_ring for rings that are contiguous in stored order (same rule, slices for speed):
    leading points of a ring before its first phase < 0.5 that read > 0.5 lose one turn; trailing points after its
    last phase >= 0.5 that read < 0.5 gain one."""
    phase = np.asarray(phase, dtype=np.float64)
    out = phase.copy()
    for s, e in zip(bounds[:-1], bounds[1:]):
        ph = phase[s:e]
        low = np.flatnonzero(ph < 0.5)
        if len(low) == 0 or len(low) == len(ph):
            continue
        head = out[s:s + low[0]]
        head[head > 0.5] -= 1.0
        high = np.flatnonzero(ph >= 0.5)
        tail = out[s + high[-1] + 1:e]
        tail[tail < 0.5] += 1.0
    return out


def _fit_attitude(qx, qy, qz, ring, tau, cfg):
    """(A, B) about x / y and the trimmed residual RMS (deg), fitted on far points: e_i = m_ring + dE_i(A, B) + noise
    with dE = delta_x sin(phi) - delta_y cos(phi), delta(tau) = A tau + B tau^2 (first order in the rotation)."""
    st = max(1, cfg.fit_stride)
    x, y, z, g, t = qx[::st], qy[::st], qz[::st], ring[::st], tau[::st]
    rxy = np.hypot(x, y)
    m = rxy >= cfg.fit_rmin
    if m.sum() < 200:
        return None
    x, y, z, g, t, rxy = x[m], y[m], z[m], g[m], t[m], rxy[m]
    el = np.arctan2(z, rxy)
    s, c = y / rxy, x / rxy
    cols = [t * s, -t * c] + ([t * t * s, -t * t * c] if cfg.fit_quadratic else [])
    X = np.stack(cols, 1)
    k = int(g.max()) + 1
    p = np.zeros(X.shape[1])
    use = np.ones(len(g), dtype=bool)
    trim = np.radians(cfg.fit_trim_deg)
    res = el
    for _ in range(cfg.fit_iters):
        r0 = el - X @ p
        cnt = np.bincount(g[use], minlength=k)
        mu = np.bincount(g[use], weights=r0[use], minlength=k) / np.maximum(cnt, 1)
        yv = el - mu[g]
        Xu = X[use]
        p = np.linalg.solve(Xu.T @ Xu + 1e-12 * np.eye(X.shape[1]), Xu.T @ yv[use])
        res = yv - X @ p
        use = np.abs(res) < trim
        if use.sum() < 100:
            return None
    A = np.array([p[0], p[1]])
    B = np.array([p[2], p[3]]) if cfg.fit_quadratic else np.zeros(2)
    return A, B, float(np.degrees(np.sqrt(np.mean(res[use] ** 2))))


def recover(xyz, motion, period_s, ref_fraction, cfg=None, attitude=True, seam=True):
    """De-skewed points, ring per point and ring elevations of one stored 64-beam scan (see the module doc).
    `seam` False keeps v1's ring cut (lyft_rings.rings_from_deskewed); `attitude` False skips the attitude fit."""
    cfg = cfg or Config()
    xyz = np.asarray(xyz, dtype=np.float64)
    info = {}
    n = len(xyz)
    if n < 10:
        ring = np.zeros(n, dtype=np.int64)
        return Result(xyz.copy(), ring, np.array([np.median(lr.elevation_deg(xyz))]) if n else np.zeros(0), info)
    X, Y, Z = (np.ascontiguousarray(xyz[:, i]) for i in range(3))
    az = np.degrees(np.arctan2(Y, X))
    sign = lr.scan_direction(az)
    a0 = cfg.az_start_deg

    def cut(qx, qy, qz, refine=False):
        if seam:
            ring, n_turns = segment_by_travel(qx, qy, sign, cfg, qz if refine else None)
            info['turns'] = n_turns
            return ring
        ring, _ = lr.rings_from_deskewed(np.stack([qx, qy, qz], 1), sign, a0)
        return ring

    # 1. de-skew with the sweep-level motion; firing phase about the platform start, as v1
    qx, qy, qz = X, Y, Z
    for _ in range(max(1, cfg.deskew_iters)):
        tau = (_phase(az, sign, a0) - ref_fraction) * period_s
        qx, qy, qz = _deskew_cols(X, Y, Z, motion, tau)
        az = np.degrees(np.arctan2(qy, qx))
    extra = None
    for _ in range(max(1, cfg.rounds)):
        ring = cut(qx, qy, qz)
        bounds = ring_bounds(ring)
        # firing phase unwrapped per laser (a laser's first points before the platform start, or its last after)
        ph = unwrap_phase_contiguous(_phase(az, sign, a0), bounds)
        tau = (ph - ref_fraction) * period_s
        qx, qy, qz = _deskew_cols(X, Y, Z, motion, tau, extra)
        if attitude:
            fit = _fit_attitude(qx, qy, qz, ring, tau, cfg)
            if fit is None:
                info['fit'] = 'too few far points'
            else:
                A, B, rms = fit
                A0, B0 = extra if extra is not None else (np.zeros(2), np.zeros(2))
                cand = (A0 + A, B0 + B)
                tilt = np.degrees(np.max(np.abs(-cand[0] * period_s + cand[1] * period_s ** 2)))
                if tilt > cfg.max_tilt_deg:
                    info['fit_refused_tilt_deg'] = float(tilt)
                else:
                    extra = cand
                    qx, qy, qz = _deskew_cols(X, Y, Z, motion, tau, extra)
                    info['fit_rms_deg'] = rms
                    info['tilt_deg'] = float(tilt)
        az = np.degrees(np.arctan2(qy, qx))
    ring = cut(qx, qy, qz, refine=extra is not None)   # elevations separate lasers only once the cones are flat
    bounds = ring_bounds(ring)
    el = np.degrees(np.arctan2(qz, np.maximum(np.hypot(qx, qy), 1e-6)))
    lev = np.array([np.median(el[a:b]) for a, b in zip(bounds[:-1], bounds[1:])])
    if extra is not None:
        info['A_deg_s'] = np.degrees(extra[0]).tolist()
        info['B_deg_s2'] = np.degrees(extra[1]).tolist()
    info['monotone'] = bool(np.all(np.diff(lev) < 0))
    info['count_ok'] = len(lev) == cfg.n_lasers
    return Result(np.stack([qx, qy, qz], 1), ring, lev, info)
