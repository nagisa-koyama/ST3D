"""Waymo TOP lidar: laser rows from the stored point ORDER, and thinning to another sensor's scan pattern.

Why rows come from order and not from elevation: the TOP points are motion-compensated per pixel, which moves each
point's apparent inclination by up to a few tenths of a degree - more than Waymo's 0.14 deg row spacing near the
horizon - so assigning a point to the nearest declared inclination is right for only ~56% of points
(experiments_md 20260927_05). But the re-extracted files (tools/analysis/waymo_reextract_all.py) store the range
image's valid pixels ROW-MAJOR, TOP first (`num_points_of_each_lidar[0]` points), so within a row the column index
rises and a new row starts where it falls back. Compensation shifts a point by at most a few columns, so the order
survives. The column comes from the azimuth about the sensor in the VEHICLE's axes (the sensor-frame azimuth plus the
extrinsic yaw, ~148 deg; reconstruct() in waymo_reextract_bench.py builds the pixel azimuth that way).

Row ORDER is the truth; the declared inclinations (SOURCE calibration, cached per segment) only map rows to angles.
A monotone match of each recovered row's median elevation to the declared beams absorbs the two ways the order can
mislead: a row with no valid pixel at all (open sky above the top beams) is invisible in the order, and a row whose
points all lie within a few columns of the seam can merge with its neighbour.

`RING_PATTERN` (WaymoDataset, training only) uses these rows to thin the TOP cloud to a target sensor's published
scan pattern: rows at the target's vertical spacing with a random phase, one point per row per target azimuth bin
(`AZ_RES_DEG: null`: every point of the kept rows, the vertical-only ablation; experiments_md 20261005_01).
"""
import numpy as np

W_TOP = 2650          # TOP range-image width (columns)
SEAM_COLS = 30        # columns either side of the range-image seam where compensation can wrap a point


def top_columns_and_elevations(xyz, extrinsic, width=W_TOP):
    """Per TOP point: (fractional range-image column in [0, width), elevation in radians about the sensor).

    `xyz` in the vehicle frame (the processed files' frame, before any SHIFT_COOR), `extrinsic` the TOP
    sensor -> vehicle transform.
    """
    E = np.asarray(extrinsic, dtype=np.float64)
    Einv = np.linalg.inv(E)
    ps = np.asarray(xyz, dtype=np.float64)[:, :3] @ Einv[:3, :3].T + Einv[:3, 3]
    yaw = np.arctan2(E[1, 0], E[0, 0])
    az = np.arctan2(ps[:, 1], ps[:, 0]) + yaw
    # pixel j's centre maps to j + 0.5, so float rounding at a row's first pixel cannot wrap it to the far side
    col = np.mod(width - (az / np.pi + 1.0) * width / 2.0, width)
    el = np.arctan2(ps[:, 2], np.hypot(ps[:, 0], ps[:, 1]))
    return col, el


def rows_from_order(col, width=W_TOP, seam=SEAM_COLS):
    """Row number (0, 1, ... in order of appearance) of each point of a row-major cloud.

    A new row starts where the column falls by more than half the width. Compensation can wrap a point that sits
    within a few columns of the seam to the other side, which looks like a fall followed by a rise; so a fall only
    starts a new row if the current row already holds a point away from the seam (hysteresis). Costs a loop over the
    ~64-130 candidate falls, not over points.
    """
    n = len(col)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cand = np.nonzero(np.diff(col) < -width / 2.0)[0] + 1
    away = (col >= seam) & (col < width - seam)
    c_away = np.concatenate([[0], np.cumsum(away)])
    starts = [0]
    for c in cand:
        if c_away[c] - c_away[starts[-1]] > 0:
            starts.append(int(c))
    # the last row has no later fall to test it: if it holds only seam points, it is the previous row's wrapped tail
    if len(starts) > 1 and c_away[n] - c_away[starts[-1]] == 0:
        starts.pop()
    rid = np.zeros(n, dtype=np.int64)
    rid[np.asarray(starts[1:], dtype=np.int64)] = 1
    return np.cumsum(rid)


def match_rows_to_beams(row_median_el, inclinations_desc):
    """Monotone assignment of recovered rows, top to bottom, to declared beams, top to bottom.

    When the order yields exactly one row per declared beam, the ORDER is the answer (identity): row medians are only
    a check, and a frame whose medians are perturbed (per-pixel compensation over a bump) must not be re-mapped by
    them. Otherwise minimise the summed |median elevation - declared inclination|, strictly increasing when there are
    no more rows than beams (a skipped beam is a row with no valid pixel), non-decreasing when there are more (a
    spurious split maps both halves to one beam). Returns beam index per recovered row (0 = highest beam).
    """
    m = np.asarray(row_median_el, dtype=np.float64)
    d = np.asarray(inclinations_desc, dtype=np.float64)
    R, B = len(m), len(d)
    if R == 0:
        return np.zeros(0, dtype=np.int64)
    if R == B:
        return np.arange(R, dtype=np.int64)
    strict = R < B
    cost = np.abs(m[:, None] - d[None, :])
    acc = np.empty((R, B)); arg = np.empty((R, B), dtype=np.int64)
    acc[0] = cost[0]
    ar = np.arange(B)
    for r in range(1, R):
        best = np.minimum.accumulate(acc[r - 1])
        # index attaining the running minimum over b' <= b (forward-filled where a new minimum is reached)
        bidx = np.maximum.accumulate(np.where(acc[r - 1] <= best, ar, 0))
        if strict:   # predecessor must be b' <= b - 1
            best = np.concatenate([[np.inf], best[:-1]]); bidx = np.concatenate([[0], bidx[:-1]])
        acc[r] = cost[r] + best
        arg[r] = bidx
    out = np.empty(R, dtype=np.int64)
    out[-1] = int(np.argmin(acc[-1]))
    for r in range(R - 1, 0, -1):
        out[r - 1] = arg[r, out[r]]
    return out


def top_beam_ids(xyz, extrinsic, inclinations, width=W_TOP):
    """Beam index (0 = highest declared beam) of every TOP point, plus diagnostics.

    `xyz` must be the TOP block of a processed file in STORED order, before the NLZ filter or any shuffle.
    """
    inc_desc = np.sort(np.asarray(inclinations, dtype=np.float64))[::-1]
    col, el = top_columns_and_elevations(xyz, extrinsic, width)
    rid = rows_from_order(col, width)
    n_rows = int(rid[-1]) + 1 if len(rid) else 0
    order = np.argsort(rid, kind='stable')
    bounds = np.searchsorted(rid[order], np.arange(n_rows + 1))
    med = np.array([np.median(el[order[bounds[k]:bounds[k + 1]]]) for k in range(n_rows)])
    beam_of_row = match_rows_to_beams(med, inc_desc)
    resid = np.abs(med - inc_desc[beam_of_row]) if n_rows else np.zeros(0)
    diag = {'rows': n_rows, 'strict': bool(np.all(np.diff(beam_of_row) > 0)),
            'max_resid_deg': float(np.degrees(resid.max())) if n_rows else 0.0}
    return beam_of_row[rid], col, el, inc_desc, diag


def check_elevation_table(elevations_deg):
    """RING_PATTERN.ELEVATIONS_DEG: a target sensor's line elevations in degrees, as a list of distinct finite numbers
    within [-90, 90] spanning at least 1 deg (a table given in radians by mistake spans under 1)."""
    e = np.asarray(elevations_deg, dtype=np.float64)
    assert e.ndim == 1 and len(e) >= 2, 'ELEVATIONS_DEG needs at least two line elevations, got %r' % (elevations_deg,)
    assert np.isfinite(e).all(), 'ELEVATIONS_DEG holds a non-finite value'
    assert np.all(np.abs(e) <= 90.0), 'ELEVATIONS_DEG holds a value outside [-90, 90] deg'
    assert len(np.unique(e)) == len(e), 'ELEVATIONS_DEG repeats a line'
    assert e.max() - e.min() >= 1.0, 'ELEVATIONS_DEG spans %.4f: degrees expected, not radians' % (e.max() - e.min())
    return e


def row_keep_probability(inc_desc, spacing_deg):
    """Probability with which `ring_pattern_mask`'s uniform lattice of `spacing_deg` keeps each row (descending declared
    inclinations, radians) when its phase is uniform: the row's own angle interval (half way to each neighbour, cut at the
    field of view) over the spacing. The sum is the mean number of kept rows."""
    inc = np.asarray(inc_desc, dtype=np.float64)
    assert len(inc) >= 2 and np.all(np.diff(inc) < 0), 'declared inclinations must fall strictly'
    edges = np.concatenate([[inc[0]], (inc[:-1] + inc[1:]) / 2.0, [inc[-1]]])
    prob = -np.diff(edges) / np.radians(spacing_deg)
    assert prob.max() <= 1.0, 'rows are wider apart (%.2f) than the target spacing: a row would be drawn twice' % prob.max()
    return prob


def random_rows(inc_desc, spacing_deg, phase, rng):
    """RING_PATTERN.ROW_DRAW: random (experiments_md 20261003_05 §5 item 194). Whole rows drawn at random at the lattice's
    density: every row keeps the SAME probability as under the lattice (`row_keep_probability`) and the number of rows per
    draw is the lattice's (the mean rounded down or up), so the expected points per elevation, per range and per object are
    the lattice arm's. What is random is which rows are kept TOGETHER: the gaps between kept lines are irregular and no
    longer the target's. Systematic sampling over the rows in random order, `phase` in [0, 1) the start."""
    prob = row_keep_probability(inc_desc, spacing_deg)
    order = rng.permutation(len(prob))
    cum = np.cumsum(prob[order])
    picks = np.arange(phase, cum[-1], 1.0)
    kept = np.sort(order[np.searchsorted(cum, picks, side='right')])
    assert len(np.unique(kept)) == len(kept), 'a row was drawn twice'
    return kept


def ring_pattern_mask(beam, col, inc_desc, spacing_deg, az_res_deg, phase_v, phase_h, width=W_TOP, elevations_deg=None,
                      kept_beams=None):
    """Keep the rows nearest a vertical lattice of `spacing_deg` (offset `phase_v` in [0, 1) of a spacing) inside
    the source's field of view, and one point per kept row per azimuth bin of `az_res_deg` (offset `phase_h`).
    `az_res_deg` None keeps every point of the kept rows (the vertical lattice alone; `phase_h` unused).

    `elevations_deg` (RING_PATTERN.ELEVATIONS_DEG, opt-in; experiments_md 20261003_05 §5 item 146): a fixed table of the
    target's line elevations replaces the uniform lattice, for a target whose lines are not evenly spaced (rule M5: the
    source line nearest each target elevation). `spacing_deg` must then be None and `phase_v` is unused. Entries outside
    the source's field of view are dropped, as lattice lines are.

    Within a row the stored order is column order, so the point kept per bin is the first one the scan reached.

    `kept_beams` (RING_PATTERN.ROW_DRAW, item 194, or KEPT_ROWS, item 194b): the rows to keep, already drawn by
    `random_rows` or given; the lattice is then not used and only the azimuth binning applies.
    """
    lo, hi = inc_desc.min(), inc_desc.max()
    if kept_beams is not None:
        assert elevations_deg is None, 'kept_beams replaces the lattice and the elevation table'
        return _azimuth_bins(beam, col, np.isin(beam, kept_beams), az_res_deg, phase_h, width), kept_beams
    if elevations_deg is None:
        sp = np.radians(spacing_deg)
        j0 = int(np.floor((lo - phase_v * sp) / sp)) - 1
        j1 = int(np.ceil((hi - phase_v * sp) / sp)) + 1
        targets = (np.arange(j0, j1 + 1) + phase_v) * sp
    else:
        assert spacing_deg is None, 'ELEVATIONS_DEG replaces SPACING_DEG: give one of them'
        targets = np.radians(check_elevation_table(elevations_deg))
    targets = targets[(targets >= lo) & (targets <= hi)]
    if elevations_deg is not None:
        assert len(targets), 'no ELEVATIONS_DEG line lies inside the source field of view [%.3f, %.3f] deg' % (
            np.degrees(lo), np.degrees(hi))
    kept_beams = np.unique(np.argmin(np.abs(inc_desc[None, :] - targets[:, None]), axis=1))
    return _azimuth_bins(beam, col, np.isin(beam, kept_beams), az_res_deg, phase_h, width), kept_beams


def _azimuth_bins(beam, col, keep, az_res_deg, phase_h, width):
    """Of the points in `keep`, the first stored one per row per azimuth bin; all of them where `az_res_deg` is None."""
    if az_res_deg is None:
        return keep
    n_bins = int(round(360.0 / az_res_deg))
    b = np.floor((col / width + phase_h / n_bins) * n_bins).astype(np.int64) % n_bins
    key = beam.astype(np.int64) * n_bins + b
    idx = np.nonzero(keep)[0]
    _, first = np.unique(key[idx], return_index=True)
    out = np.zeros(len(beam), dtype=bool)
    out[idx[first]] = True
    return out


def ring_pattern_points(raw, num_points_of_each_lidar, calib, cfg, rng=None):
    """The training cloud for RING_PATTERN: one stored `.npy` frame -> (N, 5) [x, y, z, tanh(intensity), elongation].

    `raw` is the file as stored (x y z intensity elongation nlz, lidars in name order, TOP first, row-major) and
    `calib` the segment's {'inclinations', 'extrinsic'} for TOP. Rows are recovered on the FULL TOP block, before
    the no-label-zone filter, because the filter removes points from the middle of rows and the order is what
    identifies them; the filter (nlz == -1 kept, as `get_lidar`) is applied to what is kept. Side lidars are dropped
    unless `cfg.TOP_ONLY` is False. `cfg.AZ_RES_DEG` must be present: null switches the azimuth binning off (both
    phases are still drawn, so the vertical phase stream is the same as with binning on).
    """
    rng = np.random if rng is None else rng
    counts = np.asarray(num_points_of_each_lidar).astype(np.int64)
    assert counts.sum() == len(raw), 'per-lidar counts %s do not add up to the %d stored points' % (counts, len(raw))
    top = raw[:counts[0]]
    if len(top):
        beam, col, _, inc_desc, _ = top_beam_ids(top[:, :3], calib['extrinsic'], calib['inclinations'])
        draw = rng.random_sample if hasattr(rng, 'random_sample') else rng.random   # np.random or a Generator
        # SPACING_DEG (a uniform lattice) or ELEVATIONS_DEG (a table, item 146): exactly one. Both phases are drawn either
        # way, so the azimuth phase stream does not depend on which is given.
        elev = cfg.get('ELEVATIONS_DEG', None)
        spacing = cfg.get('SPACING_DEG', None)
        assert (spacing is None) != (elev is None), 'RING_PATTERN: give SPACING_DEG or ELEVATIONS_DEG, exactly one'
        phase_v, phase_h = draw(), draw()
        row_draw = cfg.get('ROW_DRAW', None)   # absent = the rows nearest the lattice; 'random' = item 194's control
        assert row_draw in (None, 'random'), "RING_PATTERN.ROW_DRAW: 'random' or absent, got %r" % (row_draw,)
        kept = None
        if row_draw == 'random':
            assert spacing is not None, 'ROW_DRAW: random takes the density of SPACING_DEG'
            kept = random_rows(inc_desc, spacing, phase_v, rng)
        fixed = cfg.get('KEPT_ROWS', None)   # absent = as above; a list = the same rows for every sample (item 194b); both phases are drawn as ever
        if fixed is not None:
            assert row_draw is None and elev is None, 'KEPT_ROWS fixes the rows: give neither ROW_DRAW nor ELEVATIONS_DEG with it'
            kept = np.asarray(fixed)
            assert kept.dtype.kind == 'i' and len(kept) >= 2 and np.all(np.diff(kept) > 0) and kept[0] >= 0 and kept[-1] < len(inc_desc), 'KEPT_ROWS: rising row numbers from 0 (top) to %d, got %r' % (len(inc_desc) - 1, fixed)
        keep, _ = ring_pattern_mask(beam, col, inc_desc, spacing, cfg['AZ_RES_DEG'], phase_v, phase_h,
                                    elevations_deg=elev, kept_beams=kept)
        pts = top[keep]
    else:
        pts = top
    if not cfg.get('TOP_ONLY', True):
        pts = np.concatenate([pts, raw[counts[0]:]])
    pts = pts[pts[:, 5] == -1]
    out = np.array(pts[:, 0:5], dtype=raw.dtype)
    out[:, 3] = np.tanh(out[:, 3])
    return out


def ring_labelled_points(raw, num_points_of_each_lidar, calib):
    """(points (N, 5) as `get_lidar` returns them, ring label per point) for BEAM_DISTILL / BEAM_DROP on Waymo.

    Labels follow `beam_downsample_utils`' convention - ring index in ASCENDING elevation (0 = lowest TOP beam) - and
    are -1 for the side lidars, which `generate_mask` / `random_ring_subset_mask` drop from the thinned stream. Rows
    come from the stored order on the full TOP block; the no-label-zone filter is applied afterwards, to points and
    labels alike.
    """
    counts = np.asarray(num_points_of_each_lidar).astype(np.int64)
    assert counts.sum() == len(raw), 'per-lidar counts %s do not add up to the %d stored points' % (counts, len(raw))
    label = np.full(len(raw), -1, dtype=np.int64)
    n_top = int(counts[0])
    if n_top:
        beam, _, _, inc_desc, _ = top_beam_ids(raw[:n_top, :3], calib['extrinsic'], calib['inclinations'])
        label[:n_top] = len(inc_desc) - 1 - beam
    keep = raw[:, 5] == -1
    out = np.array(raw[keep, 0:5], dtype=raw.dtype)
    out[:, 3] = np.tanh(out[:, 3])
    return out, label[keep]


def eval_top_thin_points(raw, num_points_of_each_lidar, calib, mode, stride=2, rng=None, az_res_deg=None):
    """ANALYSIS: one stored frame with its TOP block thinned (EVAL_TOP_THIN at evaluation, TRAIN_TOP_THIN in training), returned as `get_lidar` returns it.

    `mode` 'rows' keeps the TOP beams whose index (0 = highest declared beam) is a multiple of `stride`, so every
    object loses whole scan lines (lattice-row coverage falls by about 1 / stride). `mode` 'random' is its
    count-matched control: the SAME NUMBER of TOP points, drawn uniformly over the TOP block, so density falls
    as much while every row keeps some points. Side lidars are untouched in both. Rows are recovered on the full
    TOP block in stored order, before the no-label-zone filter (as `ring_pattern_points`); the filter and
    tanh(intensity) follow `get_lidar`. experiments_md 20261009_02 (go / no-go for a learned re-renderer).
    """
    counts = np.asarray(num_points_of_each_lidar).astype(np.int64)
    assert counts.sum() == len(raw), 'per-lidar counts %s do not add up to the %d stored points' % (counts, len(raw))
    n_top = int(counts[0])
    keep = np.ones(len(raw), dtype=bool)
    if n_top:
        beam, col, _, _, _ = top_beam_ids(raw[:n_top, :3], calib['extrinsic'], calib['inclinations'])
        rows = (beam % stride) == 0
        cols = (np.floor(col).astype(np.int64) % stride) == 0   # every STRIDE-th range-image column (col is fractional)
        if mode in ('azbin', 'random_azbin'):
            # one point per line per AZ_RES_DEG azimuth bin (a non-integer step, e.g. nuScenes' 0.332 deg = 2.44 Waymo
            # columns): the first point of each (beam, bin) in stored order (20261010_01 §3)
            assert az_res_deg, 'azbin needs AZ_RES_DEG'
            key = beam.astype(np.int64) * 100000 + np.floor(col * (360.0 / W_TOP) / az_res_deg).astype(np.int64)
            azbin = np.zeros(n_top, dtype=bool)
            azbin[np.unique(key, return_index=True)[1]] = True
        if mode == 'azbin':
            keep[:n_top] = azbin
        elif mode == 'random_azbin':
            rng = np.random.default_rng(0) if rng is None else rng
            sel = np.zeros(n_top, dtype=bool)
            sel[rng.choice(n_top, int(azbin.sum()), replace=False)] = True
            keep[:n_top] = sel
        elif mode == 'rows':
            keep[:n_top] = rows
        elif mode == 'cols':
            keep[:n_top] = cols
        elif mode in ('random', 'random_cols'):
            # count-matched controls: 'random' matches the rows cut (as since 20261009_02), 'random_cols' the cols cut
            rng = np.random.default_rng(0) if rng is None else rng
            sel = np.zeros(n_top, dtype=bool)
            sel[rng.choice(n_top, int((rows if mode == 'random' else cols).sum()), replace=False)] = True
            keep[:n_top] = sel
        else:
            raise ValueError("MODE must be 'rows', 'cols', 'azbin', 'random', 'random_cols' or 'random_azbin', got %r" % (mode,))
    pts = raw[keep]
    pts = pts[pts[:, 5] == -1]
    out = np.array(pts[:, 0:5], dtype=raw.dtype)
    out[:, 3] = np.tanh(out[:, 3])
    return out


# ---- DTS's per-row beam drop on a Waymo source (TRAIN_BEAM_DOWNSAMPLE; experiments_md T05 §5 item 132 B2) -------------
# Released DTS (WoodwindHu/DTS @ 4aad196, `random_beam_downsample` with BEAM 200 on a Waymo source) labels every point with
# its range-image ROW in its own lidar (waymo_utils.get_beam_labels_from_range_image: TOP rows 0-63, side lidars 0-199,
# row 0 at the top), draws one keep flag per row index per frame, and keeps a point if its row's flag is up. One flag
# therefore drops TOP row i and row i of every side lidar together.

def side_rows(xyz, extrinsic, inc_desc):
    """(range-image row of each point of ONE side lidar, |elevation - row inclination| in rad).

    Side lidars are not motion-compensated, so a stored point's elevation about its sensor is exactly its row's
    inclination (up to float32 rounding). `inc_desc` is the row table with row 0 at the top (waymo_side_calib_cache.py),
    `extrinsic` the sensor -> vehicle transform; `xyz` in the vehicle frame of the processed file.
    """
    inc = np.asarray(inc_desc, dtype=np.float64)
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    E = np.asarray(extrinsic, dtype=np.float64)
    Einv = np.linalg.inv(E)
    ps = np.asarray(xyz, dtype=np.float64)[:, :3] @ Einv[:3, :3].T + Einv[:3, 3]
    el = np.arctan2(ps[:, 2], np.hypot(ps[:, 0], ps[:, 1]))
    asc = inc[::-1]
    assert np.all(np.diff(asc) > 0), 'a side-lidar row table must fall strictly from row 0 down'
    j = np.clip(np.searchsorted(asc, el), 1, len(asc) - 1)
    j = j - ((el - asc[j - 1]) < (asc[j] - el)).astype(np.int64)
    row = len(asc) - 1 - j
    return row, np.abs(el - inc[row])


def lidar_row_labels(raw, num_points_of_each_lidar, top_calib, side_calib, return_diag=False):
    """Range-image row (0 = top) of every STORED point in its own lidar, as released DTS's beam labels.

    raw: a processed file (stored order: TOP, FRONT, SIDE_LEFT, SIDE_RIGHT, REAR, each block row-major, first return);
    TOP rows from the stored order (top_beam_ids; beam 0 = highest declared beam = range-image row 0); side rows from
    elevation (side_rows) against side_calib[k] for stored block k = 1..4. Returns int64 labels (and, with return_diag,
    {'top': top_beam_ids' diagnostics, 'side_max_resid_deg': [...], 'side_rows': [n rows]}).
    """
    counts = np.asarray(num_points_of_each_lidar).astype(np.int64)
    assert len(counts) == 5, 'expected five lidar blocks, got %d' % len(counts)
    assert counts.sum() == len(raw), 'per-lidar counts %s do not add up to the %d stored points' % (counts, len(raw))
    ends = np.cumsum(counts)
    starts = ends - counts
    label = np.empty(len(raw), dtype=np.int64)
    diag = {'top': None, 'side_max_resid_deg': [], 'side_rows': []}
    if counts[0]:
        beam, _, _, _, d = top_beam_ids(raw[:counts[0], :3], top_calib['extrinsic'], top_calib['inclinations'])
        label[:counts[0]] = beam
        diag['top'] = d
    for k in range(1, 5):
        c = side_calib[k]
        row, resid = side_rows(raw[starts[k]:ends[k], :3], c['extrinsic'], c['inc_desc'])
        label[starts[k]:ends[k]] = row
        diag['side_max_resid_deg'].append(float(np.degrees(resid.max())) if len(resid) else 0.0)
        diag['side_rows'].append(int(len(np.unique(row))))
    return (label, diag) if return_diag else label


def beam_drop_keep(label, beam_prob, rng):
    """DTS's draw: one keep flag per row index (`rng.random(n) < beam_prob`, as `np.random.rand(BEAM) < BEAM_PROB`), a
    point kept if its row's flag is up. A label outside [0, len(beam_prob)) raises (no wrap-around indexing)."""
    probs = np.asarray(beam_prob, dtype=np.float64)
    label = np.asarray(label)
    if len(label):
        assert label.min() >= 0 and label.max() < len(probs), \
            'row labels %d..%d outside the %d keep probabilities' % (label.min(), label.max(), len(probs))
    flags = rng.random(len(probs)) < probs
    return flags[label]


def beam_drop_points(raw, num_points_of_each_lidar, top_calib, side_calib, beam_prob, rng):
    """One stored frame after DTS's per-row beam drop, returned as `get_lidar` returns it (no-label-zone filter, then
    tanh(intensity)). Rows are labelled on the full stored blocks, before the filter, as the release labels them."""
    label = lidar_row_labels(raw, num_points_of_each_lidar, top_calib, side_calib)
    keep = beam_drop_keep(label, beam_prob, rng) & (raw[:, 5] == -1)
    out = np.array(raw[keep, 0:5], dtype=raw.dtype)
    out[:, 3] = np.tanh(out[:, 3])
    return out
