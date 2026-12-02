"""Item 72's KITTI third seed (experiments_md 20261003_05 §5 item 72, "Extension: KITTI's third seed, 668"; reading fixed
2026-12-01 23:48 JST, before the rows): the intensity term O^i - swap at seeds 666 / 667 / 668.

    python3 analysis/item72_seed668_read.py [READINGS.json]

Rows (in-run evaluation at epoch 152, KITTI val moderate with the camera-FOV filter; item 77's parser):
  O^i  37530 / 37541 / 37959     swap (IM)  37532 / 37662 / 37960
Car BEV @0.7 (3D beside): three seeds, "detected" if the mean is >= 2 with one sign at all three, "detected, sign only"
when the terms also differ by more than 3, else "not detected" (item91_read.car_word, the same words). Pedestrian BEV
@0.5 beside: item 77's words at three seeds, floor = range of the three O^i Pedestrian values.
Procedure checks (else no word): the four seed-666 / 667 rows reproduce their recorded Car BEV within 0.01; each seed-668
row's log shows its seed-667 twin's cfg.* lines, 1 GPU x 6, 152 epochs, seed 668 and FOV_FILTER True.
Tests: tests/test_item72_seed668_read.py.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item91_read as r91  # noqa: E402

SEEDS = (666, 667, 668)
JOBS = {'Oi': {666: 37530, 667: 37541, 668: 37959}, 'IM': {666: 37532, 667: 37662, 668: 37960}}
RECORDED = {('Oi', 666): 81.10, ('Oi', 667): 80.15, ('IM', 666): 74.38, ('IM', 667): 61.11}


def seed668_problems(key, text, twin_text, twin):
    p = []
    if r91.cfg_lines(text) != r91.cfg_lines(twin_text):
        p.append('%s s668: cfg lines differ from %d' % (key, twin))
    for pat, msg in ((r'global batch size: 6 \(6 per GPU x 1 GPU\)', 'not 1 GPU x 6'),
                     (r'INFO\]\s+epochs\s+152\b', 'not 152 epochs'), (r'INFO\]\s+seed\s+668\b', 'seed is not 668'),
                     (r'FOV_FILTER: True', 'FOV_FILTER True not logged')):
        if not re.search(pat, text):
            p.append('%s s668: %s' % (key, msg))
    return p


def read(logdir=None, jobs=JOBS):
    out = dict(problems=[], rows={}, terms={})
    rows = {}
    for k, per in jobs.items():
        for s in SEEDS:
            paths = r91.job_logs(per[s], logdir)
            e = r91.epoch_eval(paths)
            if e is None:
                out['problems'].append('%s s%d (%d): no epoch-152 evaluation' % (k, s, per[s]))
                continue
            rows[(k, s)] = e
            out['rows']['%s_s%d' % (k, s)] = dict(job=per[s], car=e['car'], ped=e['ped'])
            rec = RECORDED.get((k, s))
            if rec is not None and abs(e['car'][0] - rec) > r91.GATE:
                out['problems'].append('%s s%d: Car BEV %.4f against recorded %.2f' % (k, s, e['car'][0], rec))
            if s == 668:
                out['problems'] += seed668_problems(k, r91.text_of(paths), r91.text_of(r91.job_logs(per[667], logdir)),
                                                    per[667])
    floor = None
    if all(('Oi', s) in rows and rows[('Oi', s)]['ped'] for s in SEEDS):
        o = [rows[('Oi', s)]['ped'][0] for s in SEEDS]
        floor = max(o) - min(o)
    out['ped_floor'] = floor
    for cls, idx, metric in (('car', 0, 'Car BEV'), ('car', 1, 'Car 3D'), ('ped', 0, 'Ped BEV'), ('ped', 1, 'Ped 3D')):
        per = {s: rows[('Oi', s)][cls][idx] - rows[('IM', s)][cls][idx] for s in SEEDS
               if ('Oi', s) in rows and ('IM', s) in rows and rows[('Oi', s)][cls] and rows[('IM', s)][cls]}
        if not per:
            continue
        if out['problems']:
            w = 'not read'
        elif metric == 'Car BEV':
            w = r91.car_word(per)
        elif metric == 'Ped BEV':
            w = r91.ped_word(per, floor if floor is not None else 0.0)
        else:
            w = 'beside'
        v = list(per.values())
        out['terms']['O^i - IM %s' % metric] = dict(metric=metric, per=per, mean=sum(v) / len(v), range=max(v) - min(v),
                                                    word=w)
    return out


def report(r):
    L = ['item 72, KITTI third seed: intensity term O^i - IM at seeds 666 / 667 / 668; KITTI val moderate, camera-FOV '
         'filter, epoch 152; Car @0.7, Pedestrian @0.5']
    if r['problems']:
        L.append('NOT READ: ' + '; '.join(r['problems']))
    f = lambda v: '%.2f / %.2f' % tuple(v) if v else 'NA'  # noqa: E731
    for k, v in r['rows'].items():
        L.append('  %-7s %-6s Car %s   Ped %s' % (k, v['job'], f(v['car']), f(v['ped'])))
    if r.get('ped_floor') is not None:
        L.append('  Pedestrian floor (range of the three O^i values): %.2f' % r['ped_floor'])
    for e in r['terms'].values():
        L.append('  %-8s %s  mean %+.2f, range %.2f -> %s' % (
            e['metric'], '  '.join('s%d %+.2f' % (s, x) for s, x in e['per'].items()), e['mean'], e['range'], e['word']))
    return '\n'.join(L)


def main(argv):
    r = read()
    print(report(r))
    if len(argv) == 2:
        Path(argv[1]).write_text(json.dumps(r, indent=1, default=str))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
