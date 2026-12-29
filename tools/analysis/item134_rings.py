"""Item 134 (experiments_md 20261003_05 §5 item 134; design fixed 2026-12-19 00:27 JST at experiments_md f9acff6, before any band
was computed): AP by range band for (A) item 133 M's 48 evaluations on S'' and (B) the sparser-source rows of N->K and N->W
(the source-only control as trained and under AdaBN, the accumulation teacher, ten stacked sweeps, the oracle, LN). ANALYSIS:
saved predictions are rescored and nothing trains; target labels score the rows and choose nothing.

    python3 analysis/item134_rings.py manifest_a OUT.json      # item 133 M's rows from its logs and rule_a.json (stdlib only)
    python3 analysis/item134_rings.py manifest_b SRC.json OUT.json   # part B's hand-built list, checked (stdlib only)
    python3 analysis/item134_rings.py score MANIFEST.json OUT.json --target kitti|waymo|pandaset [--workers N] [--real-kernel]
    python3 analysis/item134_rings.py read SCORE.json [SCORE.json ...] [--txt OUT.txt] [--json OUT.json]

Scoring, the code of the earlier by-range items unchanged:
- kitti, waymo: analysis/item110_iassd_rings.py's score_one. KITTI: kitti_eval_cpu.evaluate_rings (items 38 / 48), moderate,
  n_gt = moderate-valid Car GT in the band. Waymo: item 50's band view, all objects, every 5th val frame. --real-kernel keeps
  the CUDA kernel (GPU node).
- pandaset: rule A as pandaset_eval_protocols.score applies it (GT removed beyond 75 m or holding no point of the target sensor,
  detections removed beyond 75 m, 360 deg), plus the band: a kept GT whose centre lies outside [lo, hi) is ignored (occlusion
  3, the evaluator's ignore path), a detection outside it is dropped. Always the CPU IoU op, the op item 133's 40969 used.
Bands [lo, hi) of the box centre's x-y range: 0-10 / 10-20 / 20-30 / 30-40 m and 40 m and beyond (KITTI to 70.4 m).
Gate: each row's band (0, inf) reproduces its recorded pooled BEV within 0.02 (item 38's rule), else the row is not read.

Readings (verbatim rule of T05 item 134), Car BEV AP_R40 at IoU 0.7, a band read only with >= 100 GT:
A, per target, seed k, band b: m = L - P (`none`), mA = L - P (`target`), share s = 1 - mA / m. Word per seed and band: m < 2
  "no cost"; mA <= m/2 "mostly statistics"; mA >= 2m/3 and mA >= 2 "mostly weights"; otherwise "partly". "far is weights": at
  both seeds 20-30 and 30-40 m "mostly weights", 0-10 m "partly" or "mostly statistics", and s(0-10) above s(20-30) and
  s(30-40). "not testable": 0-10, 20-30 or 30-40 m under 100 GT, a needed row fails the gate, or 0-10 m "no cost" at a seed.
  Otherwise "not by range". Group: two of three targets "far is weights" -> the manuscript may say that what AdaBN leaves at
  the training density lies at 20-40 m; otherwise only the pooled 20-33 % is written.
B, per pair, seed k (666, 667), band b: d = ACC - S_A. near+: d(0-10) >= 2 at both seeds; far+: d(20-30) >= 2 and d(30-40) >= 2
  at both seeds. "near": near+ and neither far band >= 2 at both seeds; "far": far+ without near+; "both": near+ and far+;
  "neither" otherwise; "not testable": a needed band under 100 GT or a needed row fails the gate.
Tests: tests/test_item134_rings.py.
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))

INF = float('inf')
TOL = 0.02
MIN_GT = 100
FLOOR = 2.0
SEEDS = (666, 667)
BANDS = {'kitti': [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, 70.4)],
         'waymo': [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, INF)],
         'pandaset': [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, INF)]}   # rule A bounds it at 75 m
LABELS = ('0-10', '10-20', '20-30', '30-40', '40+')
NEAR, FAR1, FAR2 = 0, 2, 3           # band indices the readings use
M_JOBS = (40941, 40965, 40968)       # item 133 M's evaluation jobs (KITTI, Waymo, PandaSet-64)
M_TARGET = {'K': 'kitti', 'W': 'waymo', 'P': 'pandaset'}
WORDS = ('no cost', 'mostly statistics', 'mostly weights', 'partly')


# ---------------------------------------------------------------- manifest (A)

def manifest_a():
    import make_item133_configs as m133
    import item133_collect as c133
    res = c133.collect(list(M_JOBS), ('K', 'W', 'P'))
    out = []
    for part, row, seed, job, epoch, stats, cfg, _ in m133.M_ROWS:
        r = res[m133.m_tag(part, row, seed, job, stats)]
        pkl = m133.m_result_pkl(part, row, seed, job, epoch, stats, cfg)
        val = r['val'] or {}
        ok = pkl.exists() and val.get('bev07') is not None
        out.append(dict(part='A', target=M_TARGET[part], det='A', row=row, seed=seed, stats=stats, scoring=stats, job=job,
                        epoch=epoch, cfg=cfg, result=str(pkl), logged_bev=val.get('bev07'), logged_3d=val.get('d307'),
                        wandb=r['wandb'], status='ok' if ok else ('no result.pkl' if not pkl.exists() else 'no logged value')))
    return out


# ---------------------------------------------------------------- manifest (B)

B_ROWS = ('S', 'S_A', 'ACC', 'STACK', 'O', 'LN', 'EQ')   # EQ: item 143 analysis 2's equal-count control, as trained (R6)
B_TARGET = {'NK': 'kitti', 'NW': 'waymo'}


def manifest_b(path):
    """Part B's rows from the hand-built list (/home/koyama/data/item134/B_manifest.json: one dict per scoring with pair, row,
    seed, train_job, score_job, wandb, result, logged_bev, logged_3d, cfg, epoch, log), checked and put in the scorer's form."""
    out = []
    for r in json.load(open(path)):
        assert r['pair'] in B_TARGET and r['row'] in B_ROWS, r
        ok = os.path.exists(r['result']) and r.get('logged_bev') is not None
        out.append(dict(part='B', target=B_TARGET[r['pair']], det='B', pair=r['pair'], row=r['row'], seed=int(r['seed']),
                        scoring=r['pair'], job=int(r['score_job']), train_job=int(r['train_job']), epoch=r.get('epoch'),
                        cfg=r.get('cfg'), result=r['result'], logged_bev=r['logged_bev'], logged_3d=r.get('logged_3d'),
                        wandb=r.get('wandb'), log=r.get('log'),
                        status='ok' if ok else ('no result.pkl' if not os.path.exists(r['result']) else 'no logged value')))
    keys = [(x['pair'], x['row'], x['seed']) for x in out]
    assert len(keys) == len(set(keys)), 'a (pair, row, seed) appears twice'
    return out


# ---------------------------------------------------------------- PandaSet-64 rule A with a band

def pandaset_band_annos(gt, dets, lo, hi):
    """pandaset_eval_protocols.score's rule-A inputs (cone off), with GT outside [lo, hi) ignored and detections outside it
    dropped. At (0, inf) the result equals that function's own inputs (tests/test_item134_rings.py)."""
    import copy
    import numpy as np
    import pandaset_eval_protocols as pep
    from pcdet.datasets.kitti import kitti_utils
    g_annos, d_annos = [], []
    for f, d in zip(gt, dets):
        assert d['frame_id'] == f['frame_idx'], 'prediction and GT lists are not in the same order'
        g = {'gt_boxes': f['gt_boxes'].copy(), 'gt_names': f['gt_names'].copy()}
        d = {k: copy.deepcopy(d[k]) for k in ('boxes_lidar', 'name', 'score')}
        keep = (np.hypot(g['gt_boxes'][:, 0], g['gt_boxes'][:, 1]) <= pep.RADIUS) & (f['n_pts'] >= 1)
        g = {k: v[keep] for k, v in g.items()}
        dk = np.hypot(d['boxes_lidar'][:, 0], d['boxes_lidar'][:, 1]) <= pep.RADIUS
        d = {k: v[dk] for k, v in d.items()}
        rg = np.hypot(g['gt_boxes'][:, 0], g['gt_boxes'][:, 1])
        rd = np.hypot(d['boxes_lidar'][:, 0], d['boxes_lidar'][:, 1])
        inb = (rd >= lo) & (rd < hi)
        d = {k: v[inb] for k, v in d.items()}
        g['ignore'] = ~((rg >= lo) & (rg < hi))
        g_annos.append(g)
        d_annos.append(d)
    kitti_utils.transform_annotations_to_kitti_format(d_annos, map_name_to_kitti=pep.MAP)
    kitti_utils.transform_annotations_to_kitti_format(g_annos, map_name_to_kitti=pep.MAP, info_with_fakelidar=False)
    for g in g_annos:
        g['occluded'] = np.where(g.pop('ignore'), 3, 0)
    return g_annos, d_annos


_P = {}


def _init_p():
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    import _init_path  # noqa: F401
    import pandaset_eval_protocols as pep
    from kitti_eval_cpu import load_official_eval
    os.chdir(TOOLS)
    _P['official'] = load_official_eval()          # the CPU IoU op, as 40969
    _P['gt'] = pep.gt_with_counts(0)


def score_one_p(task):
    official, gt = _P['official'], _P['gt']
    dets = pickle.load(open(task['result'], 'rb'))
    out = []
    for lo, hi in [(0.0, INF)] + [tuple(b) for b in task['bands']]:
        g, d = pandaset_band_annos(gt, dets, lo, hi)
        n_gt = int(sum(official.clean_data(a, b, 0, 1)[0] for a, b in zip(g, d)))
        if n_gt == 0:
            out.append(dict(lo=lo, hi=hi, n_gt=0, bev=None, **{'3d': None}))
            continue
        _, ap = official.get_official_eval_result(g, d, ['Car'])
        out.append(dict(lo=lo, hi=hi, n_gt=n_gt, bev=float(ap['Car_bev/moderate_R40']),
                        **{'3d': float(ap['Car_3d/moderate_R40'])}))
    diff = out[0]['bev'] - task['logged_bev']
    print('%s %s %s %s %d pooled %.4f logged %.4f diff %+.4f' % (task['target'], task['row'], task['scoring'], task['seed'],
                                                                task['job'], out[0]['bev'], task['logged_bev'], diff), flush=True)
    return dict(task, pooled=out[0], bands_ap=out[1:], diff=diff, reproduced=bool(abs(diff) <= TOL))


# ---------------------------------------------------------------- scoring

def cmd_score(args):
    import multiprocessing as mp
    rows = [r for r in json.load(open(args.manifest)) if r['target'] == args.target]
    bands = BANDS[args.target]
    missing = [r for r in rows if r['status'] != 'ok']
    for r in missing:
        print('not scored: %s %s %s s%s (%s)' % (r['target'], r['row'], r['scoring'], r['seed'], r['status']), flush=True)
    tasks = [dict(r, bands=bands) for r in rows if r['status'] == 'ok']
    for t in tasks:
        t.setdefault('det', t['part'])
    if args.target == 'pandaset':
        init, initargs, fn = _init_p, (), score_one_p
    else:
        import item110_iassd_rings as I
        gt_path = None
        if args.target == 'waymo':
            gt_path = str(Path(args.out).with_suffix('.gt.pkl'))
            I.build_gt('waymo', gt_path)
        init, initargs, fn = I._init, (args.target, args.real_kernel, gt_path), I.score_one
    with mp.get_context('spawn').Pool(args.workers, initializer=init, initargs=initargs) as pool:
        scored = pool.map(fn, tasks, chunksize=1)
    for s in scored:
        s.pop('bands', None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(target=args.target, bands=bands, real_kernel=bool(args.real_kernel) and args.target != 'pandaset',
                   rows=scored, missing=missing), open(args.out, 'w'), indent=1)
    bad = [s for s in scored if not s['reproduced']]
    print('%s: %d scored, %d reproduce within %.2f, %d not scored -> %s' % (args.target, len(scored), len(scored) - len(bad),
                                                                          TOL, len(missing), args.out), flush=True)


# ---------------------------------------------------------------- readings (pure functions; tested)

def seed_word(m, ma):
    """M's categories applied to one seed and band."""
    if m is None or ma is None:
        return None
    if m < FLOOR:
        return 'no cost'
    if ma <= m / 2:
        return 'mostly statistics'
    if ma >= 2 * m / 3 and ma >= FLOOR:
        return 'mostly weights'
    return 'partly'


def share(m, ma):
    return None if m is None or ma is None or m == 0 else 1 - ma / m


def reading_a(m, ma, n_gt):
    """m[k][b], ma[k][b] for k in SEEDS (None where a row failed the gate); n_gt[b]."""
    need = (NEAR, FAR1, FAR2)
    if any(n_gt[b] is None or n_gt[b] < MIN_GT for b in need):
        return 'not testable'
    w = {k: [seed_word(m[k][b], ma[k][b]) for b in range(len(n_gt))] for k in SEEDS}
    s = {k: [share(m[k][b], ma[k][b]) for b in range(len(n_gt))] for k in SEEDS}
    if any(w[k][b] is None for k in SEEDS for b in need) or any(w[k][NEAR] == 'no cost' for k in SEEDS):
        return 'not testable'
    far = all(w[k][b] == 'mostly weights' for k in SEEDS for b in (FAR1, FAR2))
    near = all(w[k][NEAR] in ('partly', 'mostly statistics') for k in SEEDS)
    order = all(s[k][NEAR] > max(s[k][FAR1], s[k][FAR2]) for k in SEEDS)
    return 'far is weights' if far and near and order else 'not by range'


def group_a(readings):
    n = sum(1 for r in readings.values() if r == 'far is weights')
    return n, ('the manuscript may say that what AdaBN leaves at the training density lies at 20-40 m' if n >= 2 else
               'only the pooled 20-33 % is written')


def reading_b(d, n_gt):
    """d[k][b] = ACC - S_A for k in SEEDS (None where a row failed the gate); n_gt[b]."""
    need = (NEAR, FAR1, FAR2)
    if any(n_gt[b] is None or n_gt[b] < MIN_GT for b in need) or any(d[k][b] is None for k in SEEDS for b in need):
        return 'not testable'
    near = all(d[k][NEAR] >= FLOOR for k in SEEDS)
    farb = [all(d[k][b] >= FLOOR for k in SEEDS) for b in (FAR1, FAR2)]
    if near and all(farb):
        return 'both'
    if all(farb):
        return 'far'
    if near and not any(farb):
        return 'near'
    return 'neither'


def location48(ma, l_target):
    """Item 48's location rule on mA (descriptive only): r = mA / L(`target`), near = bands 0-10, 10-20, far = 30-40, 40+."""
    out = {}
    for k in SEEDS:
        r = [None if ma[k][b] is None or not l_target[k][b] else ma[k][b] / l_target[k][b] for b in range(5)]
        if any(r[b] is None for b in (0, 1, 3, 4)):
            return 'n.d. (missing band)'
        out[k] = ((r[0] + r[1]) / 2, (r[3] + r[4]) / 2, (ma[k][3] + ma[k][4]) / 2, (ma[k][0] + ma[k][1]) / 2)
    if all(f >= 2 * max(n, 0) for n, f, _, _ in out.values()) and sum(o[2] for o in out.values()) / len(out) >= FLOOR:
        return 'residual far'
    if all(n >= 2 * max(f, 0) for n, f, _, _ in out.values()) and sum(o[3] for o in out.values()) / len(out) >= FLOOR:
        return 'residual near'
    return 'over the whole range'


# ---------------------------------------------------------------- read

def load_scores(paths):
    rows, bands = [], {}
    for p in paths:
        j = json.load(open(p))
        bands[j['target']] = j['bands']
        for r in j['rows']:
            rows.append(r)
        for r in j['missing']:
            rows.append(dict(r, reproduced=False, pooled=None, bands_ap=None))
    return rows, bands


def band_values(r, key='bev'):
    if not r or not r.get('reproduced') or not r.get('bands_ap'):
        return None
    return [b[key] for b in r['bands_ap']]


def n_gt_of(rows):
    """One n_gt list per target (every row of a target sees the same GT); raises if rows disagree."""
    got = [tuple(b['n_gt'] for b in r['bands_ap']) for r in rows if r.get('bands_ap')]
    if not got:
        return [None] * 5
    assert len(set(got)) == 1, 'rows of one target disagree on n_gt: %s' % sorted(set(got))
    return list(got[0])


def diff(a, b):
    return None if a is None or b is None else [None if x is None or y is None else x - y for x, y in zip(a, b)]


def fmt(v, w=7):
    return ('%*s' % (w, '-')) if v is None else ('%*.2f' % (w, v))


def fmt_list(vs):
    return '  '.join(fmt(v) for v in vs) if vs is not None else '(not read)'


def read_a(rows, lines, key='bev'):
    from item42_collect import verdict
    res = {}
    for target in ('kitti', 'waymo', 'pandaset'):
        tr = [r for r in rows if r.get('part') == 'A' and r['target'] == target]
        if not tr:
            continue
        idx = {(r['row'], r['seed'], r['stats']): r for r in tr}
        v = {k: band_values(idx.get(k), key) for k in idx}
        n_gt = n_gt_of(tr)
        m = {s: diff(v.get(('L', s, 'none')), v.get(('P', s, 'none'))) or [None] * 5 for s in SEEDS}
        ma = {s: diff(v.get(('L', s, 'target')), v.get(('P', s, 'target'))) or [None] * 5 for s in SEEDS}
        rd = reading_a(m, ma, n_gt) if key == 'bev' else None
        lines.append('\n== A %s (%s) -- n_gt per band %s' % (target, key, n_gt))
        bad = [r for r in tr if not r.get('reproduced')]
        lines.append('   gate: ' + (', '.join('%s %s s%d FAIL/missing' % (r['row'], r['stats'], r['seed']) for r in bad) if bad
                                    else 'all %d rows reproduce within %.2f' % (len(tr), TOL)))
        lines.append('   %-26s %s' % ('band', '  '.join('%7s' % b for b in LABELS)))
        for stats in ('none', 'target'):
            for row in ('O', 'P', 'L', 'C1'):
                for s in SEEDS:
                    lines.append('   %-26s %s' % ('%s %s s%d' % (row, stats, s), fmt_list(v.get((row, s, stats)))))
        for s in SEEDS:
            lines.append('   %-26s %s' % ('m = L-P none s%d' % s, fmt_list(m[s])))
            lines.append('   %-26s %s' % ('mA = L-P target s%d' % s, fmt_list(ma[s])))
            lines.append('   %-26s %s' % ('share removed s%d' % s, fmt_list([share(a, b) for a, b in zip(m[s], ma[s])])))
            lines.append('   %-26s %s' % ('word s%d' % s, '  '.join('%7s' % ({'no cost': 'none', 'mostly statistics': 'stat',
                                                                             'mostly weights': 'weights', 'partly': 'partly'}
                                                                            .get(seed_word(a, b), '-'))
                                                                 for a, b in zip(m[s], ma[s]))))
        vm = [verdict([m[s][b] for s in SEEDS]) for b in range(5)]
        vma = [verdict([ma[s][b] for s in SEEDS]) for b in range(5)]
        lines.append('   %-26s %s' % ('m two-seed (paper rule)', '; '.join('%s %s' % (LABELS[b], vm[b][0]) for b in range(5))))
        lines.append('   %-26s %s' % ('mA two-seed (paper rule)', '; '.join('%s %s' % (LABELS[b], vma[b][0]) for b in range(5))))
        beside = {}
        for name, a, b in (('P-O', 'P', 'O'), ('L-O', 'L', 'O'), ('C1-P', 'C1', 'P')):
            for stats in ('none', 'target'):
                for s in SEEDS:
                    beside['%s %s s%d' % (name, stats, s)] = diff(v.get((a, s, stats)), v.get((b, s, stats)))
                    lines.append('   %-26s %s' % ('%s %s s%d' % (name, stats, s), fmt_list(beside['%s %s s%d' % (name, stats, s)])))
        loc = None
        if key == 'bev':
            lt = {s: v.get(('L', s, 'target')) or [None] * 5 for s in SEEDS}
            loc = location48(ma, lt)
            lines.append('   item 48 location rule on mA (descriptive): %s' % loc)
            lines.append('   READING (%s): %s' % (target, rd))
        res[target] = dict(n_gt=n_gt, values={'%s %s s%d' % (k[0], k[2], k[1]): v[k] for k in v}, m=m, mA=ma,
                           share={s: [share(a, b) for a, b in zip(m[s], ma[s])] for s in SEEDS},
                           words={s: [seed_word(a, b) for a, b in zip(m[s], ma[s])] for s in SEEDS},
                           two_seed_m=[x[0] for x in vm], two_seed_mA=[x[0] for x in vma], beside=beside,
                           location48=loc, reading=rd,
                           gate={'%s %s s%d' % (r['row'], r['stats'], r['seed']): (r.get('reproduced'), r.get('diff'))
                                 for r in tr})
    return res


def read_b(rows, lines, key='bev'):
    res = {}
    for pair, target in (('NK', 'kitti'), ('NW', 'waymo')):
        tr = [r for r in rows if r.get('part') == 'B' and r.get('pair') == pair]
        if not tr:
            continue
        idx = {(r['row'], r['seed']): r for r in tr}
        v = {k: band_values(idx[k], key) for k in idx}
        n_gt = n_gt_of(tr)
        d = {s: diff(v.get(('ACC', s)), v.get(('S_A', s))) or [None] * 5 for s in SEEDS}
        rd = reading_b(d, n_gt) if key == 'bev' else None
        lines.append('\n== B %s (%s) -- n_gt per band %s' % (pair, key, n_gt))
        bad = [r for r in tr if not r.get('reproduced')]
        lines.append('   gate: ' + (', '.join('%s s%d FAIL/missing' % (r['row'], r['seed']) for r in bad) if bad else
                                    'all %d rows reproduce within %.2f' % (len(tr), TOL)))
        lines.append('   %-26s %s' % ('band', '  '.join('%7s' % b for b in LABELS)))
        for k in sorted(v, key=lambda k: (B_ROWS.index(k[0]), k[1])):
            lines.append('   %-26s %s' % ('%s s%d' % k, fmt_list(v[k])))
        for s in SEEDS:
            lines.append('   %-26s %s' % ('d = ACC - S_A s%d' % s, fmt_list(d[s])))
        beside = {}
        seeds_all = sorted({k[1] for k in v})
        for name, a, b in (('S_A-S', 'S_A', 'S'), ('STACK-S_A', 'STACK', 'S_A'), ('ACC-STACK', 'ACC', 'STACK'),
                           ('O-ACC', 'O', 'ACC'), ('LN-S_A', 'LN', 'S_A')):
            for s in seeds_all:
                x = diff(v.get((a, s)), v.get((b, s)))
                if x is not None:
                    beside['%s s%d' % (name, s)] = x
                    lines.append('   %-26s %s' % ('%s s%d' % (name, s), fmt_list(x)))
        if key == 'bev':
            lines.append('   READING (%s): %s' % (pair, rd))
        res[pair] = dict(n_gt=n_gt, values={'%s s%d' % k: v[k] for k in v}, d=d, beside=beside, reading=rd,
                         gate={'%s s%d' % (r['row'], r['seed']): (r.get('reproduced'), r.get('diff')) for r in tr})
        if any(k[0] == 'EQ' for k in v):
            # Item 143 analysis 2, R6 (T05, fixed before any EQ number): B's words on d = EQ - S_A; EQ - ACC beside, no word.
            d_eq = {s: diff(v.get(('EQ', s)), v.get(('S_A', s))) or [None] * 5 for s in SEEDS}
            eq_acc = {s: diff(v.get(('EQ', s)), v.get(('ACC', s))) for s in SEEDS}
            for s in SEEDS:
                lines.append('   %-26s %s' % ('d = EQ - S_A s%d' % s, fmt_list(d_eq[s])))
            for s in SEEDS:
                if eq_acc[s] is not None:
                    lines.append('   %-26s %s' % ('EQ-ACC s%d' % s, fmt_list(eq_acc[s])))
            rd_eq = reading_b(d_eq, n_gt) if key == 'bev' else None
            if key == 'bev':
                lines.append('   READING EQ (%s, d = EQ - S_A): %s' % (pair, rd_eq))
            res[pair].update(d_eq=d_eq, eq_acc=eq_acc, reading_eq=rd_eq)
    return res


def cmd_read(args):
    rows, _ = load_scores(args.scores)
    lines = ['item 134 readings (T05 §5 item 134, fixed 2026-12-19 00:27 JST, experiments_md f9acff6); Car BEV AP_R40 IoU 0.7']
    out = dict(A=read_a(rows, lines), B=read_b(rows, lines))
    if out['A']:
        n, word = group_a({t: x['reading'] for t, x in out['A'].items()})
        out['A_group'] = dict(far_is_weights=n, word=word)
        lines.append('\nA GROUP: %d of %d targets read "far is weights" -> %s' % (n, len(out['A']), word))
    lines.append('\n---- beside: Car 3D AP_R40 IoU 0.7 (no reading)')
    out['A_3d'], out['B_3d'] = read_a(rows, lines, key='3d'), read_b(rows, lines, key='3d')
    text = '\n'.join(lines)
    print(text)
    if args.txt:
        Path(args.txt).write_text(text + '\n')
    if args.json:
        json.dump(out, open(args.json, 'w'), indent=1, default=str)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('manifest_a')
    a.add_argument('out')
    b = sub.add_parser('manifest_b')
    b.add_argument('src')
    b.add_argument('out')
    s = sub.add_parser('score')
    s.add_argument('manifest')
    s.add_argument('out')
    s.add_argument('--target', required=True, choices=sorted(BANDS))
    s.add_argument('--workers', type=int, default=4)
    s.add_argument('--real-kernel', action='store_true')
    r = sub.add_parser('read')
    r.add_argument('scores', nargs='+')
    r.add_argument('--txt')
    r.add_argument('--json')
    args = p.parse_args()
    if args.cmd in ('manifest_a', 'manifest_b'):
        m = manifest_a() if args.cmd == 'manifest_a' else manifest_b(args.src)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(m, open(args.out, 'w'), indent=1)
        bad = [x for x in m if x['status'] != 'ok']
        print('%d rows, %d ok -> %s' % (len(m), len(m) - len(bad), args.out))
        for x in bad:
            print('  %s %s %s s%d: %s' % (x['target'], x['row'], x['scoring'], x['seed'], x['status']))
        sys.exit(1 if bad else 0)
    if args.cmd == 'score':
        cmd_score(args)
    else:
        cmd_read(args)


if __name__ == '__main__':
    main()
