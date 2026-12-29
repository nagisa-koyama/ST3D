"""Item 98's x4 Lyft rows (phase 3, first priority): config checks (experiments_md 20261003_05 §5 item 98; ANALYSIS). CPU,
seconds; from ST3D/tools inside the container:  python analysis/item98_lyft_rows_checks.py [--census_dir DIR]

Rows (this session's user, 2026-12-06 ~11:50 JST: a target's P / L / C1 go in once its oracle passes its gate, seed 666,
1 GPU x 6):
  Lyft-64 C1  item98/iassd-x4-global-recount-pb-lyft64.yaml                CenterPoint D 31977 (on O_L64 31976); x4 O 38490
  Lyft-40 P   item98/iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes.yaml     CenterPoint P 30312; rule PB P 30433
  Lyft-40 L   item98/iassd-x4-latcount-pb-lyft40-lyft2nuscenes.yaml        CenterPoint L 32273 (on C1 30313)
  Lyft-40 C1  item98/iassd-x4-global-recount-pb-lyft40-lyft2nuscenes.yaml  CenterPoint C1 30313; rule PB C1 30435
  scoring     item98/iassd-x4-pb-evalonly-on-lyft40.yaml                   the Lyft-40 rows on Lyft-40 val; x4 O 38489

Lyft-64 C1:
  Y1. = the x4 Lyft-64 oracle except DATA_CONFIG.{POINT_CALIB_TAR, HIST_DIST_LYFT_PATH, HIST_DIST_NUSCENES_PATH,
      DATA_PROCESSOR}; CenterPoint D = CenterPoint O_L64 except exactly the same keys, and the three keys hold the same
      values (the same fixed histogram files, unchanged since before 31977 started; 31977's log names them).
  Y2. Processor mask -> sample_points_hist_based (CenterPoint D's MIN_HIST_BIN_FRACTION) -> sample_points ->
      drop_empty_gt_boxes (MIN_POINTS 1) -> shuffle_points, mask and shuffle as the oracle's; no on-the-fly calibration.
  Y3. DATA_CONFIG_TAR, MODEL, OPTIMIZATION, CLASS_NAMES and ONTOLOGY are the oracle's (eval budget 110,592).
Lyft-40 P / L / C1:
  R1. P and C1 = rule PB's x1 row except NPOINT_LIST and mean_size (and the training budget if the census moved it); L = the
      x4 C1 except exactly CenterPoint's L keys (32273 against 30313: HIST_DIST_REFERENCE_CFG, HIST_DIST_IN_GRID) and the
      training budget.
  R2. MODEL, OPTIMIZATION, CLASS_NAMES, ONTOLOGY = the x4 Lyft-40 oracle's (38489), so O - row changes the data only.
  R3. Training block = the CenterPoint cell's resolved block except DATA_PROCESSOR, the IA-SSD-only
      HIST_DIST_BEFORE_POINT_BUDGET (C1, L) and, for L, the reference (IA-SSD's lattice row, see R5).
  R4. Training block = the oracle's except the factor's keys: P RING_PATTERN; C1 the HIST_DIST_* calibration keys; L those
      plus the two L keys. Processors: P mask -> sample_points -> drop_empty_gt_boxes -> shuffle; C1 / L mask ->
      sample_points_hist_based -> sample_points -> drop_empty_gt_boxes -> shuffle; mask / shuffle / MIN_HIST_BIN_FRACTION as
      the CenterPoint cell's and the oracle's.
  R5. L's reference (rule PB's P, 30433's config): its source block = CenterPoint's reference (30312's) block except
      DATA_PROCESSOR, = the x4 P row's training block except the budget; with the budget removed its processor drops no
      point after the range mask; the same POINT_CLOUD_RANGE as L.
  R6. DATA_CONFIG_TAR = nuScenes (the calibration target of C1, as 30313 / 30435), the x1 rows' block, budget 28,672.
  R7. The scoring config = the x4 Lyft-40 oracle's config, resolved key for key: Lyft-40 val (LyftDataset, LIDAR_CONFIG
      40, test split val), budget 69,632, and the rows' MODEL.
All rows:
  B.  Every training budget = rule PB's value from the census JSON of THAT file and block (TRAIN split, training mode), the
      nuScenes eval block's = its census; no sample_points_by_voxels step; no file says BUDGET PENDING; epochs 30.
Exit 1 on any failure.
"""
import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item97_checks as c  # noqa: E402  (load / plain / diff_keys / budget / check / FAILS)
from item98_phase2_checks import check_budget, steps, step, no_budget  # noqa: E402

P = 'cfgs/da-ieee-access-pointrcnn/'
D = 'cfgs/da-ieee-access/'
A = 'cfgs/da-ieee-access-analysis/'
I98 = A + 'item98/'
NP = 'MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST'
MS = 'MODEL.POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG.mean_size'
CENSUS_DIR = '/home/koyama/data/item98/phase2_cpu_lyft/census'
EPOCHS = 30

O64, R64 = I98 + 'iassd-x4-oracle-pb-lyft64.yaml', I98 + 'iassd-x4-global-recount-pb-lyft64.yaml'
CP_O64, CP_D64 = A + 'factorswap-lyft64/centerpoint-factorswap-lyft64-oracle.yaml', \
    A + 'factorswap-lyft64/centerpoint-factorswap-lyft64-d-density.yaml'
Y_KEYS = ['DATA_CONFIG.DATA_PROCESSOR', 'DATA_CONFIG.HIST_DIST_LYFT_PATH', 'DATA_CONFIG.HIST_DIST_NUSCENES_PATH',
          'DATA_CONFIG.POINT_CALIB_TAR']
HIST_FILES = {'HIST_DIST_LYFT_PATH': 'f64257c486ff75777d17732e1574d63c', 'HIST_DIST_NUSCENES_PATH': '92b553096576486deaec1e2b902819d2'}
D64_JOB_START = 1793944202   # 31977's first log line, 2026-11-06 14:50:02 JST

O40, E40 = I98 + 'iassd-x4-oracle-pb-lyft40.yaml', I98 + 'iassd-x4-pb-evalonly-on-lyft40.yaml'
BLK = 'LYFT_40BEAM'
P40 = I98 + 'iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes.yaml'
C140 = I98 + 'iassd-x4-global-recount-pb-lyft40-lyft2nuscenes.yaml'
L40 = I98 + 'iassd-x4-latcount-pb-lyft40-lyft2nuscenes.yaml'
P_PB, C1_PB = P + 'iassd-ringpattern-pb-lyft40-lyft2nuscenes.yaml', P + 'iassd-global-recount-pb-lyft40-lyft2nuscenes.yaml'
CP_P, CP_C1 = D + 'centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml', D + 'centerpoint-global-recount-lyft40-lyft2nuscenes.yaml'
CP_L = D + 'centerpoint-global-recount-latcount-lyft40-lyft2nuscenes.yaml'
L_KEYS = ['HIST_DIST_IN_GRID', 'HIST_DIST_REFERENCE_CFG']
CAL_KEYS = ['HIST_DIST_BEFORE_POINT_BUDGET', 'HIST_DIST_BINS', 'HIST_DIST_FRAMES', 'HIST_DIST_MAX_DIST', 'HIST_DIST_ON_THE_FLY']
TRAIN_P = ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']
TRAIN_C = ['mask_points_and_boxes_outside_range', 'sample_points_hist_based', 'sample_points', 'drop_empty_gt_boxes',
           'shuffle_points']


def strip(block):
    """A data block without the bookkeeping _BASE_CONFIG_ (kept on DATA_CONFIGS entries by the resolver)."""
    b = dict(block)
    b.pop('_BASE_CONFIG_', None)
    return b


def keys_but(a, b, ignore):
    return [k for k in c.diff_keys(strip(a), strip(b)) if k not in ignore]


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def logged_hist_paths(job):
    """{key: path} of the HIST_DIST_*_PATH lines in a training job's log (None if the log is absent)."""
    logs = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % job))
    if not logs:
        return None
    out = {}
    with open(logs[0], errors='replace') as f:
        for i, line in enumerate(f):
            m = re.search(r'cfg\.DATA_CONFIG\.(HIST_DIST_\w+_PATH|POINT_CALIB_TAR): (\S+)', line)
            if m:
                out[m.group(1)] = m.group(2)
            if i > 2000:
                break
    return out


def check_lyft64(cdir):
    print('\n== Lyft-64 C1', flush=True)
    row, o, cpo, cpd = (c.plain(c.load(f)) for f in (R64, O64, CP_O64, CP_D64))
    k = c.diff_keys(row, o)
    c.check(k == Y_KEYS, 'Y1: x4 C1 = x4 Lyft-64 oracle (38490) except %s' % ', '.join(k))
    k = c.diff_keys(cpd, cpo)
    c.check(k == Y_KEYS, 'Y1: CenterPoint D 31977 = its O_L64 31976 except %s' % ', '.join(k))
    for key in Y_KEYS[1:]:
        kk = key.split('.')[-1]
        c.check(row.DATA_CONFIG[kk] == cpd.DATA_CONFIG[kk], 'Y1: %s %s as CenterPoint D' % (kk, row.DATA_CONFIG[kk]))
    logged = logged_hist_paths(31977)
    c.check(logged is None or all(logged.get(kk) == str(row.DATA_CONFIG[kk]) for kk in
                                  ('HIST_DIST_LYFT_PATH', 'HIST_DIST_NUSCENES_PATH', 'POINT_CALIB_TAR')),
            'Y1: 31977\'s log names the same files and target (%s)' % ('log absent' if logged is None else logged))
    for kk, want in HIST_FILES.items():
        path = row.DATA_CONFIG[kk]
        ok = os.path.exists(path)
        got = md5(path) if ok else None
        c.check(ok and got == want and os.path.getmtime(path) < D64_JOB_START,
                'Y1: %s md5 %s (want %s), written before 31977 started' % (Path(path).name, got, want))
    blk = row.DATA_CONFIG
    c.check(steps(blk) == TRAIN_C, 'Y2: training steps %s' % steps(blk))
    for s in ('mask_points_and_boxes_outside_range', 'shuffle_points'):
        c.check(step(blk, s) == step(o.DATA_CONFIG, s), 'Y2: %s as the oracle\'s' % s)
    c.check(step(blk, 'sample_points_hist_based') == step(cpd.DATA_CONFIG, 'sample_points_hist_based'),
            'Y2: thinning %s as CenterPoint D\'s' % step(blk, 'sample_points_hist_based'))
    c.check(step(blk, 'drop_empty_gt_boxes') == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}, 'Y2: recount MIN_POINTS 1')
    c.check(not blk.get('HIST_DIST_ON_THE_FLY', False) and not cpd.DATA_CONFIG.get('HIST_DIST_ON_THE_FLY', False),
            'Y2: fixed files on both detectors, no on-the-fly calibration')
    for key in ('DATA_CONFIG_TAR', 'MODEL', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY'):
        c.check(row.get(key) == o.get(key), 'Y3: %s = the x4 Lyft-64 oracle\'s' % key)
    c.check(c.budget(row.DATA_CONFIG_TAR) == {'train': 110592, 'test': 110592} and row.DATA_CONFIG_TAR.DATA_SPLIT['test'] == 'val',
            'Y3: eval block Lyft-64 val at %s' % c.budget(row.DATA_CONFIG_TAR))
    check_budget(cdir, 'Lyft-64 C1', R64, R64, 'DATA_CONFIG', blk, True)
    c.check(row.OPTIMIZATION.NUM_EPOCHS == cpd.OPTIMIZATION.NUM_EPOCHS == EPOCHS, 'B: epochs %d' % row.OPTIMIZATION.NUM_EPOCHS)


def check_lyft40(cdir):
    rows = {n: c.plain(c.load(f)) for n, f in (('P', P40), ('C1', C140), ('L', L40))}
    pb = {'P': c.plain(c.load(P_PB)), 'C1': c.plain(c.load(C1_PB))}
    cp = {n: c.plain(c.load(f)) for n, f in (('P', CP_P), ('C1', CP_C1), ('L', CP_L))}
    o, ev = c.plain(c.load(O40)), c.plain(c.load(E40))
    files = {'P': P40, 'C1': C140, 'L': L40}
    for n in ('P', 'C1', 'L'):
        print('\n== Lyft-40 %s' % n, flush=True)
        r = rows[n]
        tb = r.DATA_CONFIGS[BLK]
        # R1
        if n in pb:
            k = c.diff_keys(r, pb[n])
            moved = c.budget(tb) != c.budget(pb[n].DATA_CONFIGS[BLK])
            want = sorted([NP, MS] + (['DATA_CONFIGS.%s.DATA_PROCESSOR' % BLK] if moved else []))
            c.check(k == want and no_budget(tb) == no_budget(pb[n].DATA_CONFIGS[BLK]),
                    'R1: x4 %s = rule PB %s except %s (budget %s -> %s)' % (
                        n, Path(P_PB if n == 'P' else C1_PB).stem, ', '.join(k), c.budget(pb[n].DATA_CONFIGS[BLK]), c.budget(tb)))
        else:
            k = c.diff_keys(r, rows['C1'])
            want = sorted(['DATA_CONFIGS.%s.%s' % (BLK, x) for x in L_KEYS + ['DATA_PROCESSOR']])
            c.check(k == want and no_budget(tb) == no_budget(rows['C1'].DATA_CONFIGS[BLK]),
                    'R1: x4 L = x4 C1 except %s' % ', '.join(k))
            kc = [x for x in c.diff_keys(cp['L'], cp['C1']) if not x.endswith('._BASE_CONFIG_')]   # bookkeeping only
            c.check(kc == ['DATA_CONFIGS.%s.%s' % (BLK, x) for x in L_KEYS], 'R1: CenterPoint L 32273 = its C1 30313 + %s' %
                    ', '.join(kc))
            c.check(tb.HIST_DIST_IN_GRID is True and cp['L'].DATA_CONFIGS[BLK].HIST_DIST_IN_GRID is True,
                    'R1: HIST_DIST_IN_GRID True on both detectors')
        # R2
        for key in ('MODEL', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY'):
            c.check(r.get(key) == o.get(key), 'R2: %s = the x4 Lyft-40 oracle\'s (38489)' % key)
        c.check(list(r.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == [[16384], [4096], [2048], [1024], [-1], [1024]],
                'R2: NPOINT_LIST x4 %s' % list(r.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST))
        # R3
        ign = ['DATA_PROCESSOR', 'HIST_DIST_BEFORE_POINT_BUDGET'] + (['HIST_DIST_REFERENCE_CFG'] if n == 'L' else [])
        k = keys_but(tb, cp[n].DATA_CONFIGS[BLK], ign)
        c.check(not k and sorted(r.DATA_CONFIGS) == sorted(cp[n].DATA_CONFIGS) == [BLK],
                'R3: training block = CenterPoint %s\'s except %s (other differences: %s)' % (n, ', '.join(ign), ', '.join(k)))
        if n != 'P':
            c.check(tb.HIST_DIST_BEFORE_POINT_BUDGET is True, 'R3: HIST_DIST_BEFORE_POINT_BUDGET True (budget after thinning)')
        # R4
        fac = {'P': ['RING_PATTERN'], 'C1': CAL_KEYS, 'L': sorted(CAL_KEYS + L_KEYS)}[n]
        k = keys_but(tb, o.DATA_CONFIGS[BLK], ['DATA_PROCESSOR'])
        c.check(sorted(k) == sorted(fac), 'R4: training block = the oracle\'s + %s' % ', '.join(k))
        want_steps = TRAIN_P if n == 'P' else TRAIN_C
        c.check(steps(tb) == want_steps, 'R4: steps %s' % steps(tb))
        for s in ('mask_points_and_boxes_outside_range', 'shuffle_points'):
            c.check(step(tb, s) == step(o.DATA_CONFIGS[BLK], s) == step(cp[n].DATA_CONFIGS[BLK], s),
                    'R4: %s as the oracle\'s and CenterPoint\'s' % s)
        c.check(step(tb, 'drop_empty_gt_boxes') == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}, 'R4: recount MIN_POINTS 1')
        if n != 'P':
            c.check(step(tb, 'sample_points_hist_based') == step(cp[n].DATA_CONFIGS[BLK], 'sample_points_hist_based'),
                    'R4: thinning %s as CenterPoint\'s' % step(tb, 'sample_points_hist_based'))
        # R5
        if n == 'L':
            ref = c.plain(c.load(tb.HIST_DIST_REFERENCE_CFG))
            cref = c.plain(c.load(cp['L'].DATA_CONFIGS[BLK].HIST_DIST_REFERENCE_CFG))
            c.check(tb.HIST_DIST_REFERENCE_CFG == P_PB and cp['L'].DATA_CONFIGS[BLK].HIST_DIST_REFERENCE_CFG == CP_P,
                    'R5: references %s (IA-SSD) / %s (CenterPoint)' % (tb.HIST_DIST_REFERENCE_CFG,
                                                                     cp['L'].DATA_CONFIGS[BLK].HIST_DIST_REFERENCE_CFG))
            rb = ref.DATA_CONFIGS[BLK]
            k = keys_but(rb, cref.DATA_CONFIGS[BLK], ['DATA_PROCESSOR'])
            c.check(not k, 'R5: reference block = CenterPoint\'s reference block except DATA_PROCESSOR (other: %s)' % ', '.join(k))
            k = keys_but(rb, rows['P'].DATA_CONFIGS[BLK], [])
            c.check(k in ([], ['DATA_PROCESSOR']) and no_budget(rb) == no_budget(rows['P'].DATA_CONFIGS[BLK]),
                    'R5: reference block = the x4 P row\'s training block except the budget (%s vs %s)' % (
                        c.budget(rb), c.budget(rows['P'].DATA_CONFIGS[BLK])))
            kept = [s for s in steps(rb) if s != 'sample_points']
            c.check(kept == ['mask_points_and_boxes_outside_range', 'drop_empty_gt_boxes', 'shuffle_points'] and
                    [s for s in steps(cref.DATA_CONFIGS[BLK]) if s != 'transform_points_to_voxels'] ==
                    ['mask_points_and_boxes_outside_range', 'shuffle_points'],
                    'R5: budget removed, the reference drops no point after the mask (IA-SSD %s; CenterPoint %s)' % (
                        kept, steps(cref.DATA_CONFIGS[BLK])))
            c.check(list(rb.POINT_CLOUD_RANGE) == list(tb.POINT_CLOUD_RANGE) == list(cref.DATA_CONFIGS[BLK].POINT_CLOUD_RANGE),
                    'R5: POINT_CLOUD_RANGE %s on all three' % list(tb.POINT_CLOUD_RANGE))
        # R6
        tar = r.DATA_CONFIG_TAR
        x1 = pb['C1'] if n != 'P' else pb['P']
        k = keys_but(tar, cp[n].DATA_CONFIG_TAR, ['DATA_PROCESSOR'])
        c.check(tar.DATASET == 'NuScenesDataset' and tar == x1.DATA_CONFIG_TAR and not k and
                c.budget(tar) == {'train': 28672, 'test': 28672} and not tar.get('HIST_DIST_TARGET_SPLIT', None),
                'R6: DATA_CONFIG_TAR nuScenes (%s) = the x1 row\'s = CenterPoint %s\'s but the processor (other: %s), '
                'budget %s, calibration split default (train)' % (tar.DATASET, n, ', '.join(k), c.budget(tar)))
        # B
        check_budget(cdir, 'Lyft-40 %s' % n, files[n], files[n], BLK, tb, True)
        c.check(r.OPTIMIZATION.NUM_EPOCHS == cp[n].OPTIMIZATION.NUM_EPOCHS == EPOCHS, 'B: epochs %d' % r.OPTIMIZATION.NUM_EPOCHS)
    print('\n== Lyft-40 nuScenes eval block and the scoring config', flush=True)
    check_budget(cdir, 'Lyft-40 P', P40, P40, 'DATA_CONFIG_TAR', rows['P'].DATA_CONFIG_TAR, False)
    k = c.diff_keys(ev, o)
    c.check(k == [], 'R7: scoring config = the x4 Lyft-40 oracle\'s config (differences: %s)' % ', '.join(k))
    t = ev.DATA_CONFIG_TAR
    c.check((t.DATASET, t.LIDAR_CONFIG, t.DATA_SPLIT['test']) == ('LyftDataset', 40, 'val')
            and c.budget(t) == {'train': 69632, 'test': 69632},
            'R7: scoring block %s LIDAR_CONFIG %s, %s split, budget %s' % (t.DATASET, t.LIDAR_CONFIG, t.DATA_SPLIT['test'],
                                                                          c.budget(t)))
    c.check(all(rows[n].MODEL == ev.MODEL for n in rows), 'R7: every row\'s MODEL = the scoring config\'s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--census_dir', default=CENSUS_DIR)
    a = ap.parse_args()
    os.chdir(TOOLS)
    for f in (R64, P40, C140, L40, E40):
        text = Path(f).read_text()
        c.check('BUDGET PENDING' not in text, 'B: %s has no PENDING marker' % Path(f).name)
    check_lyft64(a.census_dir)
    check_lyft40(a.census_dir)
    print('\n%d check(s) failed' % len(c.FAILS) if c.FAILS else '\nall item-98 Lyft row config checks passed')
    return 1 if c.FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
