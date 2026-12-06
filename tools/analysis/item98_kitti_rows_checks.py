"""Item 98's x4 KITTI rows (phase 3, first priority): config checks (experiments_md 20261003_05 §5 item 98; ANALYSIS). CPU,
seconds; from ST3D/tools inside the container:  python analysis/item98_kitti_rows_checks.py [--census_dir DIR]

Rows (this session's user, 2026-12-06 ~11:50 JST: a target's P / L / C1 go in once its oracle passes its gate, seed 666,
1 GPU x 6; KITTI's oracle 38484 passed 2026-12-07 04:07 JST):
  P   item98/iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml   CenterPoint P 32283 (factorswap-s2 p-pattern)
  L   item98/iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml      CenterPoint L 32289 (factorswap-s2 l-latcount)
  C1  item98/iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml       CenterPoint C1 = R3 31414 (factorswap-s2 r3-density)
  O   item98/iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml (38484); CenterPoint O 26843

K1. Row = the x4 KITTI oracle O except DATA_CONFIG.TRAIN_FACTOR_SWAP and (the budget) DATA_CONFIG.DATA_PROCESSOR, whose steps
    equal O's but for sample_points' NUM_POINTS.
K2. The CenterPoint cell = CenterPoint O 26843 except exactly DATA_CONFIG.TRAIN_FACTOR_SWAP; the row's TRAIN_FACTOR_SWAP equals
    the cell's, and equals the values the cell's training log printed (error_<job>_*.txt: train.py on the cell's config,
    seed 666, every cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP line).
K3. Training block = the cell's except exactly the keys by which O's training block differs from CenterPoint O's (the crop:
    ALLOW_FOV_POINTS_ONLY, FOV_POINTS_ONLY; and DATA_PROCESSOR).
K4. Processor mask -> sample_points -> drop_empty_gt_boxes (MIN_POINTS 1) -> shuffle_points; mask and shuffle as O's and the
    cell's; no sample_points_by_voxels step.
K5. DATA_CONFIG_TAR, MODEL, OPTIMIZATION, CLASS_NAMES and ONTOLOGY are O's: KITTI val cropped to the camera FOV with the
    FOV prediction filter at O's eval budget 20,480 (rule PB's census of that block on KITTI TRAIN); the x4 NPOINT_LIST; KITTI
    TRAIN label means as mean_size; epochs 152 = the cell's.
K6. The swap values against their derivation files: P's RING_THIN is (pattern, 1.33, 0.332); L's RANGE_KEEP is
    kitti_pattern_rates.json's EDGES / RATE; C1's is stats.json's range_keep EDGES / RATE (rounded to 4 decimals).
B.  The training budget is rule PB's value from the census JSON of THAT file (DATA_CONFIG, TRAIN split, training mode); the
    file holds no PENDING marker.
Exit 1 on any failure.
"""
import argparse
import ast
import functools
import json
import os
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item97_checks as c  # noqa: E402  (load / plain / diff_keys / budget)
from item98_phase2_checks import steps, step, no_budget  # noqa: E402

D = 'cfgs/da-ieee-access/'
F = 'cfgs/da-ieee-access-analysis/factorswap-s2/'
I98 = 'cfgs/da-ieee-access-analysis/item98/'
O = I98 + 'iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml'
CP_O = D + 'centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml'
ROWS = {  # row: (config, CenterPoint cell config, CenterPoint cell job)
    'P': (I98 + 'iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml', F + 'centerpoint-factorswap-s2-p-pattern.yaml', 32283),
    'L': (I98 + 'iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml', F + 'centerpoint-factorswap-s2-l-latcount.yaml', 32289),
    'C1': (I98 + 'iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml', F + 'centerpoint-factorswap-s2-r3-density.yaml', 31414),
}
SWAP = 'DATA_CONFIG.TRAIN_FACTOR_SWAP'
CROP_KEYS = ['ALLOW_FOV_POINTS_ONLY', 'DATA_PROCESSOR', 'FOV_POINTS_ONLY']
NP = [[16384], [4096], [2048], [1024], [-1], [1024]]
KITTI_MEANS = [[3.89, 1.62, 1.53], [0.82, 0.63, 1.77], [1.77, 0.57, 1.72]]
TRAIN_STEPS = ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']
EPOCHS = 152
CENSUS_DIR = '/home/koyama/data/item98/phase3_cpu_kitti/census'
O_EVAL_CENSUS = 'logs/iassd_pb_20261024/census/iassd-sourceonly-kitti2kitti-fovcrop-noros-zshift__DATA_CONFIG_TAR__train.json'
PATTERN_JSON = '/home/koyama/data/factorswap_s2/kitti_pattern_rates.json'
STATS_JSON = '/home/koyama/data/factorswap_s2/stats.json'
P_RING_THIN = {'MODE': 'pattern', 'SPACING_DEG': 1.33, 'AZ_RES_DEG': 0.332}


class Checks:
    def __init__(self):
        self.fails = []

    def __call__(self, ok, msg):
        print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
        if not ok:
            self.fails.append(msg)


def flat(d, pre=''):
    """{'A.B': leaf} of a nested dict."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + '.'))
        else:
            out[pre + k] = v
    return out


def same_values(a, b):
    """Equal as flattened dicts of numbers / strings / number lists (1 == 1.0)."""
    fa, fb = flat(a), flat(b)
    if sorted(fa) != sorted(fb):
        return False
    for k in fa:
        x, y = fa[k], fb[k]
        if isinstance(x, (list, tuple)) or isinstance(y, (list, tuple)):
            if not (isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)) and len(x) == len(y)
                    and all(float(p) == float(q) for p, q in zip(x, y))):
                return False
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if float(x) != float(y):
                return False
        elif x != y:
            return False
    return True


def logged_swap(lines):
    """(train.py cfg_file, seed, {'RANGE_KEEP': {...}} or {'RING_THIN': {...}}) from a training log's argument / cfg dump."""
    cfg_file = seed = None
    swap = {}
    for line in lines[:3000]:
        m = re.search(r'train\.py \d+ +INFO\] +cfg_file +(\S+)', line)
        if m and cfg_file is None:
            cfg_file = m.group(1)
        m = re.search(r'train\.py \d+ +INFO\] +seed +(\S+)', line)
        if m and seed is None:
            seed = m.group(1)
        m = re.search(r'INFO\]\s+cfg\.DATA_CONFIG\.TRAIN_FACTOR_SWAP\.(\S+): (.+?)\s*$', line)
        if m:
            path, raw = m.group(1).split('.'), m.group(2)
            try:
                val = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                val = raw
            d = swap
            for p in path[:-1]:
                d = d.setdefault(p, {})
            d[path[-1]] = val
    return cfg_file, seed, swap


@functools.lru_cache(maxsize=None)
def log_lines(job):
    """The first 4 MB of the job's error log as lines (the argument and cfg dump come first; the logs are ~36 MB)."""
    logs = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % job))
    if len(logs) != 1:
        return None
    with open(logs[0], errors='replace') as f:
        return tuple(f.read(4 << 20).replace('\r', '\n').split('\n'))


def census_value(cdir, row_file):
    path = os.path.join(cdir, '%s__DATA_CONFIG__train.json' % Path(row_file).stem)
    if not os.path.exists(path):
        return None, path
    return json.load(open(path)), path


def check_row(name, row_file, cdir=CENSUS_DIR, census_cfg=None, chk=None, logs=True):
    """Every check of one row; returns the failures. `census_cfg` names the file whose census sets the budget (default the
    row file itself); `logs` False skips the CenterPoint log lookup (tests on synthetic configs)."""
    chk = chk or Checks()
    cfg_file, cp_file, job = ROWS[name]
    census_cfg = census_cfg or cfg_file
    print('\n== KITTI %s (%s; CenterPoint cell %d)' % (name, row_file, job), flush=True)
    row, o, cp, cpo = (c.plain(c.load(f)) for f in (row_file, O, cp_file, CP_O))
    tb = row.DATA_CONFIG
    # K1
    k = c.diff_keys(row, o)
    chk(SWAP in k and set(k) <= {SWAP, 'DATA_CONFIG.DATA_PROCESSOR'} and no_budget(tb) == no_budget(o.DATA_CONFIG),
        'K1: row = x4 KITTI O (38484) except %s, processor equal but for the budget (%s -> %s)' % (
            ', '.join(k), c.budget(o.DATA_CONFIG), c.budget(tb)))
    # K2
    k = c.diff_keys(cp, cpo)
    chk(k == [SWAP], 'K2: CenterPoint %s %d = CenterPoint O 26843 + %s' % (name, job, ', '.join(k)))
    sw = tb.get('TRAIN_FACTOR_SWAP', {})
    chk(same_values(sw, cp.DATA_CONFIG.get('TRAIN_FACTOR_SWAP', {})), 'K2: TRAIN_FACTOR_SWAP = CenterPoint %s\'s (%s)' % (
        name, list(flat(sw))))
    if logs:
        lines = log_lines(job)
        if lines is None:
            chk(False, 'K2: the log of %d is not in tools/logs' % job)
        else:
            lc, seed, lsw = logged_swap(lines)
            chk(lc == cp_file and seed == '666' and same_values(sw, lsw),
                'K2: %d\'s log: train.py on %s, seed %s, TRAIN_FACTOR_SWAP %s as the row\'s' % (
                    job, lc, seed, 'equal' if same_values(sw, lsw) else 'DIFFERENT (%s)' % lsw))
    # K3
    want = c.diff_keys(o.DATA_CONFIG, cpo.DATA_CONFIG)
    k = c.diff_keys(tb, cp.DATA_CONFIG)
    chk(want == CROP_KEYS and k == want, 'K3: training block = CenterPoint %s\'s except %s (O vs CenterPoint O: %s)' % (
        name, ', '.join(k), ', '.join(want)))
    # K4
    chk(steps(tb) == TRAIN_STEPS, 'K4: steps %s' % steps(tb))
    for s in ('mask_points_and_boxes_outside_range', 'shuffle_points'):
        chk(step(tb, s) == step(o.DATA_CONFIG, s) == step(cp.DATA_CONFIG, s), 'K4: %s as O\'s and CenterPoint\'s' % s)
    chk(step(tb, 'drop_empty_gt_boxes') == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}, 'K4: recount MIN_POINTS 1')
    # K5
    for key in ('DATA_CONFIG_TAR', 'MODEL', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY'):
        chk(row.get(key) == o.get(key), 'K5: %s = the x4 KITTI oracle\'s' % key)
    t = row.DATA_CONFIG_TAR
    ocen = json.load(open(TOOLS / O_EVAL_CENSUS))
    chk((t.DATASET, t.DATA_SPLIT['test'], t.FOV_POINTS_ONLY, t.TEST.BOX_FILTER.FOV_FILTER, tb.FOV_POINTS_ONLY) ==
        ('KittiDataset', 'val', True, True, True) and c.budget(t) == {'train': 20480, 'test': 20480} ==
        {'train': ocen['summary']['pb_budget'], 'test': ocen['summary']['pb_budget']} and ocen['split'] == 'train',
        'K5: eval block %s %s, crop %s, FOV filter %s, budget %s (rule PB census of O\'s eval block: %s)' % (
            t.DATASET, t.DATA_SPLIT['test'], t.FOV_POINTS_ONLY, t.TEST.BOX_FILTER.FOV_FILTER, c.budget(t),
            ocen['summary']['pb_budget']))
    chk(list(row.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == NP and
        [list(map(float, r)) for r in row.MODEL.POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG.mean_size] == KITTI_MEANS,
        'K5: NPOINT_LIST x4, mean_size KITTI TRAIN\'s')
    chk(row.OPTIMIZATION.NUM_EPOCHS == cp.OPTIMIZATION.NUM_EPOCHS == EPOCHS and row.OPTIMIZATION.BATCH_SIZE_PER_GPU ==
        o.OPTIMIZATION.BATCH_SIZE_PER_GPU, 'K5: epochs %d (CenterPoint %d)' % (row.OPTIMIZATION.NUM_EPOCHS,
                                                                            cp.OPTIMIZATION.NUM_EPOCHS))
    # K6
    if name == 'P':
        chk(list(sw) == ['RING_THIN'] and same_values(sw['RING_THIN'], P_RING_THIN), 'K6: RING_THIN %s' % sw.get('RING_THIN'))
    else:
        if name == 'L':
            ref = json.load(open(PATTERN_JSON))
            edges, rate = ref['EDGES'], ref['RATE']
        else:
            ref = json.load(open(STATS_JSON))['range_keep']
            edges, rate = ref['edges'], [round(float(x), 4) for x in ref['rate']]
        rk = sw.get('RANGE_KEEP', {})
        chk(list(sw) == ['RANGE_KEEP'] and same_values(rk, {'EDGES': edges, 'RATE': rate}),
            'K6: RANGE_KEEP = %s\'s (%d edges, %d rates)' % (Path(PATTERN_JSON if name == 'L' else STATS_JSON).name,
                                                             len(edges), len(rate)))
    # B
    js, path = census_value(cdir, census_cfg)
    if js is None:
        chk(False, 'B: census %s missing' % path)
    else:
        pb = js['summary']['pb_budget']
        chk(js['cfg_file'] == census_cfg and js['block'] == 'DATA_CONFIG' and js['split'] == 'train' and js['pb_value']
            and js['built'].startswith('training mode') and c.budget(tb) == {'train': pb, 'test': pb}
            and 'sample_points_by_voxels' not in steps(tb),
            'B: budget %s = rule PB %d (P99 %.0f, median %.0f of %d frames, %s)' % (
                c.budget(tb), pb, js['summary']['n_in']['p99'], js['summary']['n_in']['median'], js['summary']['frames'],
                Path(path).name))
    chk('PENDING' not in Path(TOOLS / row_file if not os.path.isabs(row_file) else row_file).read_text(),
        'B: %s has no PENDING marker' % Path(row_file).name)
    return chk.fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--census_dir', default=CENSUS_DIR)
    ap.add_argument('--override', nargs='*', default=[], help='ROW=PATH: check that file as the row, its budget against the '
                    'real row\'s census (wrong-input runs only: the run must then fail)')
    a = ap.parse_args(argv)
    over = dict(o.split('=', 1) for o in a.override)
    assert set(over) <= set(ROWS), over
    os.chdir(TOOLS)
    chk = Checks()
    for name, (f, _, _) in ROWS.items():
        check_row(name, over.get(name, f), a.census_dir, census_cfg=f, chk=chk)
    print('\n%d check(s) failed' % len(chk.fails) if chk.fails else '\nall item-98 KITTI row config checks passed')
    return 1 if chk.fails else 0


if __name__ == '__main__':
    sys.exit(main())
