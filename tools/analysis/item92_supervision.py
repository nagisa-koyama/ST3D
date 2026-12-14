"""Item 92 (experiments_md 20261003_05 §5 item 92; the paper session's referee round 7, M3; design fixed 2026-12-02
21:28 JST, before any number): label supervision in the three thinned runs. ANALYSIS (target TRAIN labels are read); CPU.

    python analysis/item92_supervision.py measure TARGET OUTDIR [--rows O,P,L,C1] [--frames N]
    python analysis/item92_supervision.py table OUTDIR [OUT.json]

measure: per row of TARGET (O; P = h^lat; L = h^eq; C1 = h^den), the training block of the seed-666 run's config built in
training mode at the live checkout. A HIST_DIST_ON_THE_FLY row gets its calibration installed as train.py does
(arm_point_count_bins.measure's path, np.random.seed(666) first). Then augmentation is off and voxelisation skipped; the
loader's thinning and recount, the zero-point filter, the range mask, the processor's thinning and drop_empty_gt_boxes run
as trained. Per frame i (np.random.seed(20261203 + i)): the Car labels of the final gt_boxes, the points of the final cloud
inside each, the horizontal range of its centre from the loader-frame origin, and the points per frame per band inside
the full POINT_CLOUD_RANGE (z included). Beside: frame i again with augmentation on (same seed), pooled.
Writes OUTDIR/<TARGET>__<ROW>.npz with the row's checks 1 (config lines) and 2 (calibration) in its meta.
table: per target, share kept against O, median and quartiles of points per kept Car box, pooled and per 10-m band,
points per frame L / P, and checks 0 (same frames as O) and 3 (a row's Car labels <= O's in every band).
Tests: tests/test_item92_supervision.py.
"""
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (str(TOOLS), str(TOOLS / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SEED = 20261203
CALIB_SEED = 666
EDGES = np.array([0, 10, 20, 30, 40, 50, 60, 70], dtype=float)      # bands 0-10, ..., 60-70, >= 70 m
BANDS = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '>=70']
ROWS = ('O', 'P', 'L', 'C1')
WHAT = {'O': 'oracle', 'P': 'h^lat', 'L': 'h^eq', 'C1': 'h^den'}
D = 'cfgs/da-ieee-access/'
TARGETS = {
    'KITTI': dict(frames=None, rows={
        'O': (26843, D + 'centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml'),
        'P': (32283, 'cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-p-pattern.yaml'),
        'L': (32289, 'cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-l-latcount.yaml'),
        'C1': (31414, 'cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-r3-density.yaml')}),
    'Waymo': dict(frames=1000, rows={
        'O': (31624, D + 'centerpoint-sourceonly-waymo2waymo.yaml'),
        'P': (27807, D + 'centerpoint-ringpattern-waymo2nuscenes.yaml'),
        'L': (31823, D + 'centerpoint-global-toponly-recount-latcount-waymo2nuscenes.yaml'),
        'C1': (27850, D + 'centerpoint-global-toponly-recount-waymo2nuscenes.yaml')}),
    'Pandar64': dict(frames=None, rows={
        'O': (26389, D + 'centerpoint-pandaset-spin2flash.yaml'),
        'P': (28034, D + 'centerpoint-ringpattern-pandaset2nuscenes.yaml'),
        'L': (31539, D + 'centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml'),
        'C1': (28041, D + 'centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml')}),
    'Lyft-40': dict(frames=1000, rows={
        'O': (31978, 'cfgs/da-ieee-access-analysis/factorswap-lyft40/centerpoint-factorswap-lyft40-oracle.yaml'),
        'P': (30312, D + 'centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml'),
        'L': (32273, D + 'centerpoint-global-recount-latcount-lyft40-lyft2nuscenes.yaml'),
        'C1': (30313, D + 'centerpoint-global-recount-lyft40-lyft2nuscenes.yaml')}),
    # T05 item 128 (2026-12-14): Lyft-64 with item 121's lattice rows, settings as Lyft-40's (1,000 strided TRAIN frames).
    'Lyft-64': dict(frames=1000, rows={
        'O': (31976, 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-oracle.yaml'),
        'P': (39935, 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-p-ringpattern.yaml'),
        'L': (39937, 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-l-latcount.yaml'),
        'C1': (31977, 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-d-density.yaml')}),
    'PandarGT': dict(frames=None, rows={
        'O': (29328, 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml'),
        'P': (37743, 'cfgs/da-ieee-access-analysis/item73/centerpoint-item73-p-lattice.yaml'),
        'L': (37748, 'cfgs/da-ieee-access-analysis/item73/centerpoint-item73-l-latcount.yaml'),
        'C1': (37723, 'cfgs/da-ieee-access-analysis/item73/centerpoint-item73-c1-density.yaml')}),
}
CFG_PREFIX = ('cfg.DATA_CONFIG.', 'cfg.DATA_CONFIGS.', 'cfg.CLASS_NAMES:')
PTS_TOL, RATE_TOL, BINS_TOL = 0.01, 0.02, 1


# ---------------------------------------------------------------------------------------------------------------------
# Pure parts (tested)
# ---------------------------------------------------------------------------------------------------------------------
def band_index(r):
    """0 for [0, 10), ..., 6 for [60, 70), 7 for >= 70."""
    return np.digitize(np.asarray(r, dtype=float), EDGES[1:])


def frames_of(n, k):
    """Every frame when k is None or k >= n, else k frames strided with np.linspace."""
    if k is None or k >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, k).astype(int))


def frame_stats(gt_boxes, points, car_id, count_in_boxes, pc_range=None):
    """(points per Car box, horizontal range of each Car box centre, points per band of the frame).
    `count_in_boxes(points_xyz, boxes7)` -> (n_boxes, n_points) membership; `pc_range` restricts the per-band point count
    to the full POINT_CLOUD_RANGE (z included), as arm_point_count_bins.in_voxel_range."""
    b = np.asarray(gt_boxes)
    b = b[b[:, 7] == car_id] if len(b) else np.zeros((0, 8))
    pts = np.asarray(points)[:, :3]
    if len(b) and len(pts):
        counts = np.asarray(count_in_boxes(np.ascontiguousarray(pts, dtype=np.float32),
                                           np.ascontiguousarray(b[:, :7], dtype=np.float32))).sum(axis=1).astype(int)
    else:
        counts = np.zeros(len(b), dtype=int)
    rng = np.hypot(b[:, 0], b[:, 1]) if len(b) else np.zeros(0)
    p = pts
    if pc_range is not None and len(p):
        lo, hi = np.asarray(pc_range[:3]), np.asarray(pc_range[3:6])
        p = p[np.all((p >= lo) & (p < hi), axis=1)]
    per_band = np.bincount(band_index(np.hypot(p[:, 0], p[:, 1])), minlength=len(BANDS)) if len(p) else \
        np.zeros(len(BANDS), dtype=int)
    return counts, rng, per_band


def summarise(counts, rng):
    """Per band and pooled: n labels, labels with 0 points, median and quartiles of points per label."""
    counts, rng = np.asarray(counts), np.asarray(rng)
    bi = band_index(rng) if len(rng) else np.zeros(0, dtype=int)

    def one(c):
        if not len(c):
            return dict(n=0, zero=0, median=None, q25=None, q75=None)
        q25, med, q75 = np.percentile(c, [25, 50, 75])
        return dict(n=int(len(c)), zero=int((c == 0).sum()), median=float(med), q25=float(q25), q75=float(q75))
    return dict(pooled=one(counts), bands={BANDS[k]: one(counts[bi == k]) for k in range(len(BANDS))})


def share(row, o):
    """Share kept against O per band and pooled (None where O has no label)."""
    f = lambda a, b: (a / b) if b else None  # noqa: E731
    return dict(pooled=f(row['pooled']['n'], o['pooled']['n']),
                bands={k: f(row['bands'][k]['n'], o['bands'][k]['n']) for k in BANDS})


def labels_within_o(row, o):
    """Check 3: a run's Car labels <= O's in every band."""
    return ['%s: %d labels > O %d' % (k, row['bands'][k]['n'], o['bands'][k]['n'])
            for k in BANDS if row['bands'][k]['n'] > o['bands'][k]['n']]


def cfg_key(line):
    return line.split(': ', 1)[0]


def cfg_problems(resolved, logged):
    """Check 1: training-block lines resolved now against the run's logged lines. A line the run logged and the live
    resolution lacks or changes is a problem; a key absent from the run's log is listed but accepted."""
    keep = lambda L: [x for x in L if x.startswith(CFG_PREFIX)]  # noqa: E731
    r, g = set(keep(resolved)), set(keep(logged))
    logged_keys = {cfg_key(x) for x in g}
    problems = ['logged, differs or missing now: %s' % x[:200] for x in sorted(g - r)]
    accepted = []
    for x in sorted(r - g):
        if cfg_key(x) in logged_keys:
            problems.append('now, differs: %s' % x[:200])
        else:
            accepted.append('now, key not in the run log: %s' % x[:200])
    return problems, accepted, len(g)


CAL_MEASURED = re.compile(r'point calibration: measured (\S+) over (\d+) frames, (\d+) pts/frame')
CAL_RATE = re.compile(r'point calibration: sample rate ([\d.]+)\.\.([\d.]+), below 1 in (\d+) of (\d+) bins')


def calib_values(text):
    return dict(measured=[(m.group(1), int(m.group(2)), int(m.group(3))) for m in CAL_MEASURED.finditer(text)],
                rate=[(float(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)))
                      for m in CAL_RATE.finditer(text)])


def calib_problems(now, run):
    """Check 2: the calibration repeated now against the run's logged lines (tolerances of the design)."""
    p = []
    if len(now['measured']) != len(run['measured']) or len(now['rate']) != len(run['rate']) or not run['rate']:
        return ['calibration lines: %d measured / %d rate now, %d / %d in the run log' % (
            len(now['measured']), len(now['rate']), len(run['measured']), len(run['rate']))]
    for (an, af, ap), (bn, bf, bp) in zip(now['measured'], run['measured']):
        if an != bn or af != bf or abs(ap - bp) > PTS_TOL * bp:
            p.append('measured %s %d frames %d pts/frame now, run %s %d frames %d' % (an, af, ap, bn, bf, bp))
    for (a0, a1, ak, an), (b0, b1, bk, bn) in zip(now['rate'], run['rate']):
        if abs(a0 - b0) > RATE_TOL + 1e-9 or abs(a1 - b1) > RATE_TOL + 1e-9 or abs(ak - bk) > BINS_TOL or an != bn:
            p.append('rate %.2f..%.2f below 1 in %d of %d now, run %.2f..%.2f %d of %d' % (a0, a1, ak, an, b0, b1, bk,
                                                                                          bn))
    return p


# ---------------------------------------------------------------------------------------------------------------------
# Measurement (Slurm CPU job, in the container)
# ---------------------------------------------------------------------------------------------------------------------
class Grab(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _step_name(f):
    return getattr(getattr(f, 'func', f), '__name__', '')


def measure_row(target, row, outdir, n_frames=None):
    import contextlib
    import io
    import os
    os.chdir(TOOLS)
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.datasets.point_calibration import (calibration_reference, calibration_target_config,
                                                  link_point_calibration, source_data_config)
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    from pcdet.utils import common_utils
    import item91_checks as i91
    import item91_read as r91

    job, cfg_path = TARGETS[target]['rows'][row]
    k = TARGETS[target]['frames'] if n_frames is None else n_frames
    logger = common_utils.create_logger()
    grab = Grab()
    logger.addHandler(grab)
    cfg = EasyDict()
    with contextlib.redirect_stdout(io.StringIO()):
        cfg_from_yaml_file(cfg_path, cfg)
    run_text = r91.text_of(r91.job_logs(job))
    meta = dict(target=target, row=row, what=WHAT[row], job=job, cfg=cfg_path, seed=SEED, calib_seed=CALIB_SEED,
                problems=[], accepted=[])
    p1, acc, n_logged = cfg_problems(i91.resolved(cfg_path), i91.logged(job))
    meta['problems'] += ['check 1: ' + x for x in p1]
    meta['accepted'] = acc
    meta['cfg_lines_logged'] = n_logged

    dc = source_data_config(cfg)
    ds, _, _ = build_dataloader(dataset_cfg=dc, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
    meta['calibrated'] = bool(dc.get('HIST_DIST_ON_THE_FLY', False))
    if meta['calibrated']:
        np.random.seed(CALIB_SEED)
        tcfg, _ = calibration_target_config(cfg.DATA_CONFIG_TAR)
        tgt, _, _ = build_dataloader(dataset_cfg=tcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                     logger=logger, training=False, model_ontology=cfg.get('ONTOLOGY'))
        reference, pc_range = calibration_reference(dc, ds, tgt, logger=logger)    # as train.py
        link_point_calibration(ds, reference, num_frames=dc.get('HIST_DIST_FRAMES', 1000),
                               num_bins=dc.get('HIST_DIST_BINS', 50), max_dist=dc.get('HIST_DIST_MAX_DIST', 75.0),
                               logger=logger, fov_degree=dc.get('HIST_DIST_FOV_DEGREE', None),
                               fov_heading=dc.get('HIST_DIST_FOV_HEADING', 0.0),
                               skip_point_budget=dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
        now = calib_values('\n'.join(grab.lines))
        run = calib_values(run_text)
        meta['calibration_now'], meta['calibration_run'] = now, run
        meta['problems'] += ['check 2: ' + x for x in calib_problems(now, run)]
    assert ds.data_processor.hist_dist_src is not None or not meta['calibrated'], 'calibration not installed'

    aug = list(ds.data_augmentor.data_augmentor_queue)
    ds.data_processor.data_processor_queue = [f for f in ds.data_processor.data_processor_queue
                                              if _step_name(f) != 'transform_points_to_voxels']
    meta['steps'] = [_step_name(f) for f in ds.data_processor.data_processor_queue]
    meta['augmentations'] = [_step_name(f) for f in aug]
    car_id = list(cfg.CLASS_NAMES).index('Car') + 1
    pc_range = np.asarray(ds.point_cloud_range)
    count = roiaware_pool3d_utils.points_in_boxes_cpu
    idx = frames_of(len(ds), k)
    meta['n_dataset'], meta['n_frames'] = int(len(ds)), int(len(idx))
    out = {s: dict(counts=[], rng=[], frame=[]) for s in ('main', 'aug')}
    per_band, frame_ids = [], []
    for j, i in enumerate(idx):
        for side, q in (('main', []), ('aug', aug)):
            ds.data_augmentor.data_augmentor_queue = q
            np.random.seed(SEED + int(i))
            d = ds[int(i)]
            c, r, pb = frame_stats(d['gt_boxes'], d['points'], car_id, count, pc_range)
            out[side]['counts'].append(c); out[side]['rng'].append(r)
            out[side]['frame'].append(np.full(len(c), int(i)))
            if side == 'main':
                per_band.append(pb)
                frame_ids.append(str(d.get('frame_id', i)))
        if j % 100 == 0:
            logger.info('item 92 %s %s frame %d / %d' % (target, row, j, len(idx)))
    cat = lambda L, t: np.concatenate(L).astype(t) if L else np.zeros(0, t)  # noqa: E731
    f = Path(outdir) / ('%s__%s.npz' % (target, row))
    np.savez(f, counts=cat(out['main']['counts'], int), rng=cat(out['main']['rng'], float),
             frame=cat(out['main']['frame'], int), aug_counts=cat(out['aug']['counts'], int),
             aug_rng=cat(out['aug']['rng'], float), per_band=np.stack(per_band), frames=idx,
             frame_ids=np.array(frame_ids), meta=json.dumps(meta))
    logger.info('item 92 %s %s: %d frames, %d Car labels, problems %d -> %s' % (
        target, row, len(idx), len(cat(out['main']['counts'], int)), len(meta['problems']), f))
    return 0 if not meta['problems'] else 1


# ---------------------------------------------------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------------------------------------------------
def load(outdir, target, row):
    f = Path(outdir) / ('%s__%s.npz' % (target, row))
    if not f.exists():
        return None
    z = np.load(f)
    return dict(meta=json.loads(str(z['meta'])), counts=z['counts'], rng=z['rng'], aug_counts=z['aug_counts'],
                aug_rng=z['aug_rng'], per_band=z['per_band'], frames=z['frames'], frame_ids=list(z['frame_ids']))


def target_table(outdir, target):
    rows = {r: load(outdir, target, r) for r in ROWS}
    res = dict(target=target, rows={})
    o = rows['O']
    so = summarise(o['counts'], o['rng']) if o else None
    so_aug = summarise(o['aug_counts'], o['aug_rng']) if o else None
    for r, z in rows.items():
        if z is None:
            res['rows'][r] = dict(missing=True)
            continue
        s = summarise(z['counts'], z['rng'])
        s_aug = summarise(z['aug_counts'], z['aug_rng'])
        problems = list(z['meta']['problems'])
        if o is not None and r != 'O':
            if list(z['frame_ids']) != list(o['frame_ids']):
                problems.append('check 0: frames differ from O\'s')
            problems += ['check 3: ' + x for x in labels_within_o(s, so)]
        e = dict(job=z['meta']['job'], what=WHAT[r], cfg=z['meta']['cfg'], n_frames=z['meta']['n_frames'],
                 n_dataset=z['meta']['n_dataset'], calibrated=z['meta']['calibrated'], summary=s,
                 aug_pooled=s_aug['pooled'], points_per_frame=dict(zip(BANDS, z['per_band'].mean(axis=0).tolist())),
                 problems=problems, accepted=z['meta']['accepted'], steps=z['meta']['steps'])
        if so is not None:
            e['share'] = share(s, so)
            e['aug_share_pooled'] = (s_aug['pooled']['n'] / so_aug['pooled']['n']) if so_aug['pooled']['n'] else None
        res['rows'][r] = e
    p, lrow = res['rows'].get('P', {}), res['rows'].get('L', {})
    if 'points_per_frame' in p and 'points_per_frame' in lrow:
        res['L_over_P_points'] = {k: (lrow['points_per_frame'][k] / p['points_per_frame'][k])
                                  if p['points_per_frame'][k] else None for k in BANDS}
    return res


def report(tables):
    f1 = lambda v: '-' if v is None else '%.2f' % v  # noqa: E731
    f0 = lambda v: '-' if v is None else '%g' % v  # noqa: E731
    L = ['item 92: Car labels kept and points per kept Car box in the training loaders (augmentation off; seed 20261203 + '
         'frame); share = labels / O\'s on the same frames; bands of horizontal range of the box centre (m)']
    for t in tables:
        L.append('')
        L.append('== %s' % t['target'])
        for r, e in t['rows'].items():
            if e.get('missing'):
                L.append('  %-3s missing' % r)
                continue
            s = e['summary']
            L.append('  %-3s %-6s %-6s frames %d of %d%s; labels %d (0-point %d); share %s (aug on %s); median %s [%s, %s]%s' % (
                r, e['what'], e['job'], e['n_frames'], e['n_dataset'], ', calibrated' if e['calibrated'] else '',
                s['pooled']['n'], s['pooled']['zero'], f1(e.get('share', {}).get('pooled')), f1(e.get('aug_share_pooled')),
                f0(s['pooled']['median']), f0(s['pooled']['q25']), f0(s['pooled']['q75']),
                ('  NOT READ: ' + '; '.join(e['problems'])) if e['problems'] else ''))
            L.append('        share  ' + ' '.join('%s %s' % (k, f1(e.get('share', {}).get('bands', {}).get(k)))
                                               for k in BANDS))
            L.append('        median ' + ' '.join('%s %s' % (k, f0(s['bands'][k]['median'])) for k in BANDS))
            L.append('        n      ' + ' '.join('%s %d' % (k, s['bands'][k]['n']) for k in BANDS))
            L.append('        pts/fr ' + ' '.join('%s %.0f' % (k, e['points_per_frame'][k]) for k in BANDS))
            for a in e['accepted']:
                L.append('        accepted (check 1): ' + a)
        if t.get('L_over_P_points'):
            L.append('  points per frame L / P: ' + ' '.join('%s %s' % (k, f1(v)) for k, v in t['L_over_P_points'].items()))
    return '\n'.join(L)


def main(argv):
    if len(argv) >= 4 and argv[1] == 'measure':
        target, outdir = argv[2], argv[3]
        Path(outdir).mkdir(parents=True, exist_ok=True)
        rows = argv[argv.index('--rows') + 1].split(',') if '--rows' in argv else list(ROWS)
        n = int(argv[argv.index('--frames') + 1]) if '--frames' in argv else None
        return max(measure_row(target, r, outdir, n) for r in rows)
    if len(argv) in (3, 4) and argv[1] == 'table':
        tables = [target_table(argv[2], t) for t in TARGETS if any(load(argv[2], t, r) for r in ROWS)]
        print(report(tables))
        if len(argv) == 4:
            Path(argv[3]).write_text(json.dumps(tables, indent=1, default=str))
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
