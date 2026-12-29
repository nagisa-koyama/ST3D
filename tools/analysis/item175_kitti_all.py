"""Item 175c (experiments_md 20261003_05 §5 item 175): the paper's KITTI rows scored on every labelled car instead of moderate.
ANALYSIS: KITTI val labels score, nothing trains and nothing feeds a method.

    python3 analysis/item175_kitti_all.py score REPORTED_RUNS.csv OUT.json [--workers N]
    python3 analysis/item175_kitti_all.py read  OUT.json

REPORTED_RUNS.csv is the manuscript's registry (group, pair_or_target, detector, scoring, seed, training_job, scoring_job, value).
Taken: its KITTI and N->K rows as trained whose value is one logged scoring. The predictions are the ones whose save line follows
that value in the scoring job's log (either IoU block order), or, for the fixed-draw scorings of adabn_eval.py, the result.pkl beside
the log that prints it. A row whose predictions are not found, or whose moderate value is not reproduced within 0.1, is listed and
not read. `all` = item175_car_selection.selection 'all': every labelled Car whatever its image height, occlusion and truncation.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item175_car_selection as S  # noqa: E402

HDR, SAVE = 'Car AP_R40@0.70, 0.70, 0.70:', 'Result is save to '
HOST = ('/storage/', '/home/koyama/data/')


def match(lines, value, tol=6e-3):
    """Result directories whose scoring logged `value` (moderate Car BEV): the first save line after each such block."""
    out = []
    for i, ln in enumerate(lines):
        if HDR not in ln:
            continue
        bev = [x for x in lines[i + 1:i + 5] if 'bev' in x and 'AP:' in x]
        if not bev or abs(float(bev[0].split('AP:')[1].split(',')[1]) - value) > tol:
            continue
        for x in lines[i:i + 400]:
            if SAVE in x:
                out.append(x.split(SAVE, 1)[1].strip().replace(*HOST)); break
    return sorted(set(out))


def last_epoch(d):
    """Epoch number in a result directory's path; two epochs of one run can log the same value, the last one is the row's."""
    return max([int(x[6:]) for x in Path(d).parts if x.startswith('epoch_') and x[6:].isdigit()] or [-1])


def rows(path):
    out = []
    for r in csv.DictReader(open(path)):
        if r['pair_or_target'] not in ('KITTI', 'N->K') or r['scoring'] != 'as trained' or r['source_of_value'] != 'logged':
            continue
        if r['group'] == 'source-only detectors' or not r['car_bev_ap_r40_iou07']:
            continue
        r = dict(r, value=float(r['car_bev_ap_r40_iou07']))
        r['results'] = []
        for f in sorted((TOOLS / 'logs').glob('*_%s_*.txt' % r['scoring_job'])):
            r['results'] += match(f.read_bytes().decode('utf-8', 'replace').replace('\r', '\n').split('\n'), r['value'])
        if not r['results']:                                   # item 145's fixed draws of IA-SSD print no save line
            tag = 'i145_K_*_none_s%s_%s' % (r['seed'], r['training_job'])
            r['results'] = [str(x.parent) for x in (S.OUT / 'da-ieee-access-analysis/item98').glob('*/%s/eval/epoch_*/%s/result.pkl' % (tag, tag))]
        r['results'] = sorted(set(r['results']), key=last_epoch)
        out.append(r)
    return out


def _score(r):
    import pickle
    if not r['results']:
        return dict(r, status='no predictions found')
    ids, annos, gboxes, _ = S._G['gt']
    by = {d['frame_id']: d for d in pickle.load(open(Path(r['results'][-1]) / 'result.pkl', 'rb'))}
    if set(by) != set(ids):
        return dict(r, status='frames differ from KITTI val')
    ap = {}
    for name in ('metric', 'all'):
        gts, dts = zip(*[S.selection('kitti', name, (g, by[i], gb, S.det_boxes(by[i]), None, None, None))
                         for i, g, gb in zip(ids, annos, gboxes)])
        ap[name] = S.ap_of(gts, dts)
    ok = abs(ap['metric']['bev07'] - r['value']) <= 0.1
    print(r['group'], r['detector'], r['seed'], ap, 'ok' if ok else 'NOT REPRODUCED (%.4f)' % r['value'], flush=True)
    return dict(r, status='ok' if ok else 'not reproduced', ap=ap)


def _init(out_dir):
    import _init_path  # noqa: F401
    import kitti_eval_cpu
    S._G['official'] = kitti_eval_cpu.load_official_eval()
    S._G['gt'] = S.load_gt('kitti', out_dir)


def cmd_score(a):
    import multiprocessing as mp
    seen, todo = set(), []
    for r in rows(a.csv):
        k = (r['scoring_job'], r['value'])
        if k not in seen:
            seen.add(k); todo.append(r)
    with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(str(Path(a.out).parent),)) as pool:
        out = pool.map(_score, todo, chunksize=1)
    json.dump(out, open(a.out, 'w'), indent=1)


def cmd_read(a):
    d = json.load(open(a.out))
    for r in d:
        if r['status'] != 'ok':
            print('not read: %s | %s | %s | %s (%s)' % (r['group'], r['detector'], r['seed'], r['scoring_job'], r['status']))
    v = {}
    for r in d:
        if r['status'] == 'ok':
            v.setdefault((r['group'], r['detector']), {})[r['seed']] = r['ap']
    print('\nCar BEV / 3D AP_R40 at IoU 0.7, mean over the seeds read (spread of BEV)\n%-32s %-48s %-5s %-24s %-24s' % ('', '', 'seeds', 'moderate', 'every labelled car'))
    for (g, det), s in v.items():
        c = []
        for sel in ('metric', 'all'):
            b, t = [[s[k][sel][m] for k in sorted(s)] for m in ('bev07', '3d07')]
            c.append('%6.2f / %6.2f (%.1f)' % (np.mean(b), np.mean(t), max(b) - min(b)))
        print('%-32s %-48s %-5d %-24s %-24s' % (g[:32], det[:48], len(s), *c))

    def term(name, g1, a1, g2, b1):
        x, y = v.get((g1, a1), {}), v.get((g2, b1), {})
        ks = sorted(set(x) & set(y))
        if not ks:
            return
        c = []
        for sel in ('metric', 'all'):
            for m in ('bev07', '3d07'):
                t = [x[k][sel][m] - y[k][sel][m] for k in ks]
                c.append('%+6.2f (%s)' % (np.mean(t), ' / '.join('%+.2f' % q for q in t)))
        print('%-40s BEV %-36s -> %-36s | 3D %-36s -> %s' % (name, c[0], c[2], c[1], c[3]))
    print('\nTerms, moderate -> every labelled car, mean (seeds)')
    F, P = 'factor swaps', 'pairs'
    for net in ('CenterPoint', 'IA-SSD'):
        term(net + ' scan-pattern cost', F, net + ', random-downsampling', F, net + ', scan-pattern')
        term(net + ' density cost', F, net + ', oracle', F, net + ', density')
    for x in ('box scale', 'pitch', 'labeled range', 'missing returns'):
        term('CenterPoint ' + x, F, 'CenterPoint, oracle', F, 'CenterPoint, ' + x)
    term('CenterPoint intensity', F, 'CenterPoint, intensity oracle', F, 'CenterPoint, intensity swap')
    so, eq, ac, st, o = 'source-only (2 GPUs)', 'control, single-frame-density', 'adapted, accumulation', 'student, pseudo-labeling', 'oracle'
    for n, x, y in (('scan-pattern gain', eq, so), ('density gain', ac, eq), ('total gain', ac, so), ('student - teacher', st, ac), ('oracle - student', o, st)):
        term('N->K ' + n, P, x, P, y)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    q = s.add_parser('score'); q.add_argument('csv'); q.add_argument('out'); q.add_argument('--workers', type=int, default=6)
    s.add_parser('read').add_argument('out')
    s.add_parser('dry').add_argument('csv')
    a = p.parse_args()
    if a.cmd == 'dry':
        for r in rows(a.csv):
            print('%-30s %-50s %s %-7s %8.4f %d %s' % (r['group'][:30], r['detector'][:50], r['seed'], r['scoring_job'], r['value'], len(r['results']),
                                                      ' '.join(x[-70:] for x in r['results'])))
        return
    dict(score=cmd_score, read=cmd_read)[a.cmd](a)


if __name__ == '__main__':
    main()
