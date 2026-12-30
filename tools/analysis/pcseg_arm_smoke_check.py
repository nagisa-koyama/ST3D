"""Check an S3 arm smoke's TARGET DUMP against the arm's declared effect (experiments_md episodes/20261116_01 §8.10;
bug_prevention_checklist rule 4: a smoke checks targets, not just that the run trains).

train_seg.py writes target_dump.json at the start of every run, in the main process, from build_datasets(cfg): per-class
point and voxel counts on 4 frames per split (engine.target_dump). This script rebuilds the same datasets on CPU, with
the arm's block and without it (the oracle's base), and checks:

  A  the job's dump equals the dump recomputed here from the same config (the job ran the declared config): eval rows
     in every field, train rows in their pre-augmentation fields (DETERMINISTIC; the voxel fields follow the random
     training augmentation);
  B  the split the arm does not touch is identical to the base, key for key, on the same fields (no leak: a
     FACTOR_SWAP arm's val is the unperturbed val, an EVAL_PERTURB config's train is the oracle's);
  C  the touched split differs from the base as the arm's operator says, frame by frame:
       DENSITY    fewer points, every class count <= the base's, and every frame thinned;
       CONE       points and class counts equal the base's points inside the evaluation's cone;
       INTENSITY  same points and class counts, same coordinates, intensities changed on most points;
       RENDER     points equal the cache record's, and class counts equal the source labels read at the cached
                  (frame, index) straight from read_frame, independently of RenderCache.load; intensities likewise;
       DENSITY + RENDER (b0d, 20261226_02)  coordinates, labels and intensities equal the cached render thinned here by
                  the rate file and the frame-keyed draw, both recomputed without pcseg.factor_ops; the number of points
                  kept is within 5 SD of the sum of the rates; and, over --identity_frames frames of the touched split,
                  the same block with every rate at 1 gives the render alone, point for point (checklist rule 8);
       RING, DENSITY + RING (n1 / n1d, 20261227_02)  coordinates, labels and intensities equal the recorded frame thinned
                  here from the channel labels by the documented rule (ring_draw, written without pcseg.factor_ops and
                  without detection's pandaset_rings functions), then by density_draw; at most 0.1 % of the kept points may
                  differ (azimuth bins are cut at float32 against float64); identity frames as above for DENSITY.

    python3 analysis/pcseg_arm_smoke_check.py --cfg cfgs/pcseg/spunet-p1-a1-density-smoke.yaml \
        --dump /home/koyama/data/wandb/run-.../files/target_dump.json --out <dir>/arm_smoke_check.json

Run from <worktree>/tools. Exit status 1 if any check fails.
"""
import argparse
import copy
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '../..'))

OPS = ('DENSITY', 'CONE', 'INTENSITY', 'RENDER', 'RING')


def strip_blocks(cfg):
    """The oracle's base: the same config without FACTOR_SWAP / EVAL_PERTURB."""
    base = copy.deepcopy(cfg)
    for k in ('FACTOR_SWAP', 'EVAL_PERTURB'):
        base.DATA.pop(k, None)
    return base


def arm_block(cfg):
    """(split it touches, operator names) of a config holding exactly one of the two blocks."""
    have = [k for k in ('FACTOR_SWAP', 'EVAL_PERTURB') if cfg.DATA.get(k, None) is not None]
    if len(have) != 1:
        raise ValueError('expected exactly one of FACTOR_SWAP / EVAL_PERTURB, got %s' % have)
    ops = sorted(cfg.DATA[have[0]])
    if not ops or set(ops) - set(OPS):
        raise ValueError('unknown or empty operator set %s' % ops)
    return ('train' if have[0] == 'FACTOR_SWAP' else 'val'), ops


# A TRAINING sample is drawn after the random training augmentation (the global numpy RNG, which wandb.init and the
# logging touch between the job's seeding and its dump), so only a train row's pre-augmentation fields are
# deterministic. An eval row is deterministic in full (frame-keyed voxel draw). The job's own target_dump already
# raises if a voxel carries a label its points do not.
DETERMINISTIC = ('frame', 'points', 'ignored_points', 'point_counts')


def dump_diff(a, b, fields=None):
    """Differences between two target dumps (or two row lists), as readable strings; [] if identical. On whole dumps,
    the 'train' split is compared on DETERMINISTIC fields only; `fields` restricts a row-list comparison."""
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append('split %s only in one dump' % k)
            else:
                out += ['%s: %s' % (k, d) for d in dump_diff(a[k], b[k], split_fields(k))]
        return out
    if len(a) != len(b):
        return ['%d rows against %d' % (len(a), len(b))]
    out = []
    for ra, rb in zip(a, b):
        for k in (sorted(set(ra) | set(rb)) if fields is None else fields):
            va, vb = ra.get(k), rb.get(k)
            same = (abs(va - vb) <= 1e-12) if isinstance(va, float) and isinstance(vb, float) else va == vb
            if not same:
                out.append('%s %s: %s against %s' % (ra.get('frame'), k, va, vb))
    return out


def split_fields(split):
    return DETERMINISTIC if split == 'train' else None


def counts(seg, names):
    return {names[c]: int((seg == c).sum()) for c in range(len(names)) if (seg == c).any()}


def check_subset(arm_row, base_row):
    """DENSITY: a keep mask can only remove points, so no class count may grow."""
    errs = []
    if arm_row['points'] >= base_row['points']:
        errs.append('%s: %d points, not fewer than the base %d' % (arm_row['frame'], arm_row['points'],
                                                                   base_row['points']))
    for c, n in arm_row['point_counts'].items():
        if n > base_row['point_counts'].get(c, 0):
            errs.append('%s: class %s %d points, the base has %d' % (arm_row['frame'], c, n,
                                                                    base_row['point_counts'].get(c, 0)))
    return errs


def check_equal_counts(arm_row, expect_points, expect_counts, what):
    errs = []
    if arm_row['points'] != expect_points:
        errs.append('%s: %d points, %s gives %d' % (arm_row['frame'], arm_row['points'], what, expect_points))
    if arm_row['point_counts'] != expect_counts:
        errs.append('%s: class counts %s, %s gives %s' % (arm_row['frame'], arm_row['point_counts'], what,
                                                          expect_counts))
    return errs


def render_points(base_ds, cache_dir, seq, frame):
    """Coordinates (ego frame), classes and intensities of a cached render, read independently of RenderCache.load: the
    cache's (src_off, src_idx) into read_frame's points of the source frames, then the class map."""
    from pcseg.pandaset_seg import read_frame
    with np.load(os.path.join(cache_dir, seq, '%02d.npz' % frame)) as z:
        off, idx, xyz = z['src_off'].astype(int), z['src_idx'].astype(int), z['xyz']
    raw = np.full(len(idx), -999, dtype=np.int64)
    inten = np.full(len(idx), np.nan, dtype=np.float64)
    for o in np.unique(off):
        pts, lab, _ = read_frame(base_ds.root, seq, frame + int(o), base_ds.device, base_ds.pose(seq, frame + int(o)))
        sel = off == o
        raw[sel] = lab[idx[sel]]
        inten[sel] = pts[idx[sel], 3]
    if (raw == -999).any():
        raise ValueError('%s/%02d: points left without a source' % (seq, frame))
    return xyz, base_ds.class_map(raw), inten


def render_expectation(base_ds, cache_dir, seq, frame, names):
    xyz, seg, inten = render_points(base_ds, cache_dir, seq, frame)
    return len(xyz), counts(seg, names), inten


def density_draw(xyz, shift, rates, key, tag=''):
    """(keep mask, rate of each point) of a DENSITY op on ego-frame points, written out from its documentation and not
    through pcseg.factor_ops: planar range about the sensor's origin, uniform bins on [0, max_dist) with the points beyond
    in the last one, and one uniform draw per point from the sha256 of '<frame key>|factor_ops/density'. tag: what a REDRAW
    load appends to that text, '/draw<number>'."""
    shift = np.asarray(shift, dtype=np.float32)
    coord = np.asarray(xyz, dtype=np.float32)[:, :3] + shift                     # the loader's float32 shift
    x, y = coord[:, 0] - shift[0], coord[:, 1] - shift[1]
    r = np.sqrt(x * x + y * y)                                                   # float32, as the loader's planar range
    n = int(rates['num_bins'])
    b = np.minimum((r / float(rates['max_dist']) * n).astype(np.int64), n - 1)
    p = np.asarray(rates['rate'], dtype=np.float64)[b]
    seed = int.from_bytes(hashlib.sha256(('%s|factor_ops/density%s' % (key, tag)).encode()).digest()[:8], 'little') >> 1
    return np.random.default_rng(seed).random(len(coord)) < p, p


def ring_draw(points, spec, key, tag=''):
    """Keep mask of a RING op on read_frame's points (ego frame, no SHIFT_COOR), written out from its documentation:
    channels nearest a vertical lattice of SPACING_DEG inside the target's field of view, and of those the first point per
    channel per azimuth bin; phases from the sha256 of '<frame key>|factor_ops/ring'. fov_cut: the channels within half a
    spacing of the field of view. Only the channel elevations and the sensor origin are read from pandaset_rings."""
    from pcseg.factor_ops import rings_module
    el, origin = rings_module().EL, rings_module().ORIGIN
    seq, frame = key.split('/')
    lab = np.load(os.path.join(spec['LABEL_CACHE'], seq, frame + '.npy')).astype(int)
    if len(lab) != len(points):
        raise ValueError('%s: %d labels for %d points' % (key, len(lab), len(points)))
    lo, hi = [float(v) for v in spec['TARGET_FOV_DEG']]
    step = float(spec['SPACING_DEG'])
    if spec['MODE'] == 'fov_cut':
        ok = {c for c in range(len(el)) if lo - step / 2 <= el[c] <= hi + step / 2}
        return np.array([c in ok for c in lab])
    seed = int.from_bytes(hashlib.sha256(('%s|factor_ops/ring%s' % (key, tag)).encode()).digest()[:8], 'little') >> 1
    pv, ph = np.random.default_rng(seed).random(2)
    lo, hi = max(lo, el.min()), min(hi, el.max())
    ok = {int(np.argmin(np.abs(el - (j + pv) * step))) for j in range(-90, 91) if lo <= (j + pv) * step <= hi}
    # ego (x forward, y left) -> PandaSet ego (x right, y forward), about the fitted sensor origin
    az = np.degrees(np.arctan2(points[:, 0].astype(np.float64) - origin[1], -points[:, 1].astype(np.float64) - origin[0]))
    n = int(round(360.0 / float(spec['AZ_RES_DEG'])))
    b = np.floor(((az + 180.0) / 360.0 + ph / n) * n).astype(int) % n
    keep, seen = np.zeros(len(points), dtype=bool), set()
    for i, (c, k) in enumerate(zip(lab, b)):
        if c in ok and (c, k) not in seen:
            seen.add((c, k))
            keep[i] = True
    return keep


def check_ring(got, points, seg, shift, spec, rates, key, max_diff=1e-3, tag=''):
    """`got` = PandasetSeg.load's output of a RING[ + DENSITY] block against the recorded frame (points, seg) thinned by
    ring_draw and density_draw. Returns (errors, share of kept points that differ)."""
    keep = ring_draw(points, spec, key, tag)
    if rates is not None:
        keep = keep & density_draw(points[:, :3], shift, rates, key, tag)[0]
    want = np.flatnonzero(keep)
    full = points[:, :3] + np.asarray(shift, dtype=np.float32)
    coord, strength, segment, _ = got
    # The loader never reorders, so a point's index is found by walking the recorded frame once.
    idx, j = [], 0
    for c, s in zip(coord, strength[:, 0]):
        while j < len(full) and not (np.array_equal(full[j], c) and points[j, 3] == s):
            j += 1
        if j == len(full):
            return ['%s: a loaded point is not in the recorded frame, or out of order' % key], 1.0
        idx.append(j)
        j += 1
    idx = np.asarray(idx, dtype=int)
    diff = len(np.setxor1d(idx, want)) / max(len(want), 1)
    errs = []
    if diff > max_diff:
        errs.append('%s: %.2f%% of the kept points differ from the documented rule' % (key, 100 * diff))
    if not np.array_equal(segment, seg[idx]):
        errs.append('%s: labels do not follow the kept points' % key)
    return errs, diff


def check_thinned_render(got, xyz, seg, inten, shift, rates, key):
    """`got` = PandasetSeg.load's (coord, strength, segment, key) of a RENDER + DENSITY block, against the cached render
    (xyz, seg, inten) thinned by density_draw: the same points, with their own labels and intensities. The number kept is
    also held against the rates alone (5 SD), which would show a wrong draw that both sides shared."""
    keep, p = density_draw(xyz, shift, rates, key)
    coord, strength, segment, _ = got
    errs = []
    want = np.flatnonzero(keep)
    if len(coord) != len(want):
        errs.append('%s: %d points kept, the rates and the draw give %d' % (key, len(coord), len(want)))
    elif not np.allclose(coord, np.asarray(xyz, dtype=np.float32)[want, :3] + np.asarray(shift, dtype=np.float32),
                         rtol=0, atol=1e-5):
        errs.append('%s: the kept points are not the ones the rates and the draw give' % key)
    elif not np.array_equal(segment, seg[want]) or not np.allclose(strength[:, 0], inten[want], rtol=0, atol=1e-6):
        errs.append('%s: labels or intensities do not follow the kept points' % key)
    sd = float(np.sqrt(np.sum(p * (1 - p))))
    if abs(len(coord) - p.sum()) > 5 * sd + 1:
        errs.append('%s: %d points kept, the rates sum to %.0f +- %.0f' % (key, len(coord), p.sum(), sd))
    return errs


def check_identity(cfg, touched, n_frames, out_dir):
    """The block with every rate at 1 against the block without DENSITY, on n_frames strided frames: point for point."""
    import train_seg
    block = 'FACTOR_SWAP' if touched == 'train' else 'EVAL_PERTURB'
    rates = json.load(open(cfg.DATA[block].DENSITY.RATES))
    rates['rate'] = [1.0] * int(rates['num_bins'])
    path = os.path.join(out_dir, 'identity_rates.json')
    os.makedirs(out_dir, exist_ok=True)
    json.dump(rates, open(path, 'w'))
    ones, plain = copy.deepcopy(cfg), copy.deepcopy(cfg)
    ones.DATA[block].DENSITY.RATES = path
    plain.DATA[block].pop('DENSITY')
    a, b = train_seg.build_datasets(ones)[touched], train_seg.build_datasets(plain)[touched]
    idxs = np.unique(np.linspace(0, len(a) - 1, num=min(n_frames, len(a))).round().astype(int))
    errs = []
    for i in idxs:
        x, y = a.load(int(i)), b.load(int(i))
        if x[3] != y[3] or not all(np.array_equal(p, q) for p, q in zip(x[:3], y[:3])):
            errs.append('%s: rates of 1 do not give the block without DENSITY' % x[3])
    return len(idxs), errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--dump', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--identity_frames', type=int, default=40, help='DENSITY + RENDER only: frames of the identity check')
    args = ap.parse_args()
    import train_seg
    from pcseg import engine
    from pcseg.class_map import build_class_map

    cfg = train_seg.load_cfg(args.cfg)
    touched, ops = arm_block(cfg)
    names = build_class_map(cfg.DATA.CLASS_MAP).names
    arm = train_seg.build_datasets(cfg)
    base = train_seg.build_datasets(strip_blocks(cfg))
    d_job = json.load(open(args.dump))
    d_arm = engine.target_dump(arm, names)
    d_base = engine.target_dump(base, names)
    untouched = 'val' if touched == 'train' else 'train'
    res = {'cfg': args.cfg, 'dump': args.dump, 'touched_split': touched, 'ops': ops, 'checks': {}, 'frames': []}

    res['checks']['A_job_dump_reproduces'] = dump_diff(d_job, d_arm)
    res['checks']['B_untouched_split_is_the_base'] = dump_diff(d_arm[untouched], d_base[untouched],
                                                               split_fields(untouched))
    errs = []
    ds_a, ds_b = arm[touched], base[touched]
    idxs = np.linspace(0, len(ds_a) - 1, num=min(4, len(ds_a))).round().astype(int)
    spec = cfg.DATA['FACTOR_SWAP' if touched == 'train' else 'EVAL_PERTURB']
    for i, ra, rb in zip(idxs, d_arm[touched], d_base[touched]):
        row = {'frame': ra['frame'], 'points_arm': ra['points'], 'points_base': rb['points']}
        if ops == ['RENDER']:
            seq, frame = ds_a.frames[int(i)]                     # PandaSet only (P2's frames are not (seq, frame))
            n, cnt, inten = render_expectation(ds_b, spec.RENDER.CACHE, seq, frame, names)
            errs += check_equal_counts(ra, n, cnt, 'the cache read independently')
            got = ds_a.load(int(i))[1][:, 0]
            if len(got) != len(inten) or not np.allclose(got, inten, rtol=0, atol=1e-6):
                errs.append('%s: intensities differ from the source points at the cached index' % ra['frame'])
        elif ops == ['DENSITY', 'RENDER']:
            seq, frame = ds_a.frames[int(i)]
            xyz, seg, inten = render_points(ds_b, spec.RENDER.CACHE, seq, frame)
            got = ds_a.load(int(i))
            errs += check_thinned_render(got, xyz, seg, inten, ds_b.shift, json.load(open(spec.DENSITY.RATES)), got[3])
            errs += check_equal_counts(ra, len(got[0]), counts(got[2], names), "the loader's own frame")
            row.update({'points_render': len(xyz), 'kept_of_render': len(got[0]) / len(xyz)})
        elif ops in (['RING'], ['DENSITY', 'RING']):
            from pcseg.pandaset_seg import read_frame
            seq, frame = ds_a.frames[int(i)]
            pts, raw, _ = read_frame(ds_b.root, seq, frame, ds_b.device, ds_b.pose(seq, frame))
            got = ds_a.load(int(i))
            rates = json.load(open(spec.DENSITY.RATES)) if 'DENSITY' in ops else None
            bad, diff = check_ring(got, pts, ds_b.class_map(raw), ds_b.shift, spec.RING, rates, got[3])
            errs += bad + check_subset(ra, rb) + check_equal_counts(ra, len(got[0]), counts(got[2], names),
                                                                    "the loader's own frame")
            row['differs_from_rule'] = diff
        elif ops == ['DENSITY']:
            errs += check_subset(ra, rb)
        elif ops == ['CONE']:
            coord, _, seg, _ = ds_b.load(int(i))
            m = engine.cone_mask(coord[:, :2] - ds_b.shift[:2], float(spec.CONE.FOV_DEG),
                                 float(spec.CONE.get('HEADING_DEG', 0.0)))
            errs += check_equal_counts(ra, int(m.sum()), counts(seg[m], names), "the base's in-cone points")
        elif ops == ['INTENSITY']:
            ca, ia, sa, _ = ds_a.load(int(i))
            cb, ib, sb, _ = ds_b.load(int(i))
            if not (np.array_equal(ca, cb) and np.array_equal(sa, sb)):
                errs.append('%s: coordinates or labels changed' % ra['frame'])
            changed = float(np.mean(ia[:, 0] != ib[:, 0]))
            row.update({'intensity_changed': changed, 'median_intensity_arm': float(np.median(ia)),
                        'median_intensity_base': float(np.median(ib))})
            if changed < 0.5:
                errs.append('%s: only %.1f%% of intensities changed' % (ra['frame'], 100 * changed))
        else:
            raise ValueError('no expectation coded for the operator set %s' % ops)
        row['kept'] = ra['points'] / max(rb['points'], 1)
        res['frames'].append(row)
    res['checks']['C_touched_split_as_declared'] = errs
    if ops in (['DENSITY', 'RENDER'], ['DENSITY', 'RING']):
        n, bad = check_identity(cfg, touched, args.identity_frames, os.path.dirname(os.path.abspath(args.out)))
        res['identity_frames'] = n
        res['checks']['D_rates_of_one_are_the_%s_alone' % ops[1].lower()] = bad
    res['pass'] = all(not v for v in res['checks'].values())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ('cfg', 'touched_split', 'ops', 'pass')}, indent=1))
    for k, v in res['checks'].items():
        print('%s: %s' % (k, 'ok' if not v else '%d problems, first: %s' % (len(v), v[0])))
    for r in res['frames']:
        print('  ', r)
    sys.exit(0 if res['pass'] else 1)


if __name__ == '__main__':
    main()
