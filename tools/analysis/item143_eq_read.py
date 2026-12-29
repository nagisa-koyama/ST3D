"""Item 143, analysis 2: the readings R1-R4 of the equal-count control EQ (experiments_md T05 §5 item 143; readings fixed
there at 15:23 JST 2026-12-21, before any EQ row trained). No GPU; target labels only score. Run on the master after the
scorings (a log reader).

AP = Car BEV AP_R40 at IoU 0.7, the middle column of the adabn_eval log (KITTI moderate in the camera field of view; Waymo
all objects at rule G). Seed-paired: EQ 666 with ACC 29354 and S 25743, EQ 667 with ACC 38469 and S 31818. ACC's and S's
values are their logged scorings (item 134's B manifest; items 101 / 105 / 39 / 84), fixed below.

Word for a difference d_k at seeds 666 and 667 with mean m (the manuscript's III-C rule): "level" if |m| < 2; "below" if
d_k <= -2 at both seeds; "above" if d_k >= +2 at both seeds; otherwise "unresolved".
  R1 (main), per target, EQ - ACC as trained: level "count not needed", below "count needed", above "fewer points help".
  R2, EQ - ACC under AdaBN: the same words.
  R3, EQ as trained - S under AdaBN: above "the margin survives", level "the margin is lost", below "reversed".
  R4 (beside): EQ - S as trained; EQ under AdaBN - S under AdaBN (the four plain words).
Procedure checks per EQ log: the declared stats, mix 1.0 and no layer filter for `target`, the checkpoint from the training
job's own W&B run at epoch 20; and the check row (seed 666): `none` on Waymo through EQ's training config within 0.05 of
the row's in-run epoch-20 value (the last Car BEV block of the training log). A failed check leaves the pair not read.

    python analysis/item143_eq_read.py <job 666> <job 667> [--out /home/koyama/data/item143/eq]
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import item119_bn_mismatch as B  # noqa: E402

SEEDS = (666, 667)
BAR = 2.0
CHECK_TOL = 0.05
# Logged values (Car BEV R40 0.7) of the paired rows, as trained ('none') and under full AdaBN ('target').
REF = {
    ('ACC', 'kitti', 'none'): {666: 73.1383, 667: 72.8628},     # item 105, 38531 / 38533
    ('ACC', 'kitti', 'target'): {666: 70.0808, 667: 70.7474},   # i105a_T29354_target / i105a_T38469_target
    ('ACC', 'waymo', 'none'): {666: 49.2636, 667: 49.4961},     # rule G, 29375 / 38471
    ('ACC', 'waymo', 'target'): {666: 50.5496, 667: 50.5355},   # i101_T_s666_29354_target / i101_T_s667_38469_target
    ('S', 'kitti', 'none'): {666: 41.5709, 667: 31.7571},       # item 33f, 32206
    ('S', 'kitti', 'target'): {666: 65.2630, 667: 66.7623},     # i39_adabn_s666 / s667
    ('S', 'waymo', 'none'): {666: 2.2001, 667: 1.3297},         # 27178 / 32330 (shift 0.0)
    ('S', 'waymo', 'target'): {666: 45.2996, 667: 44.6854},     # i84_n2w_ada_25743 / 31818 (shift 0.0)
}
WORDS = {
    'R1': {'level': 'count not needed', 'below': 'count needed', 'above': 'fewer points help', 'unresolved': 'unresolved'},
    'R3': {'level': 'the margin is lost', 'below': 'reversed', 'above': 'the margin survives', 'unresolved': 'unresolved'},
}
WORDS['R2'] = WORDS['R1']
TAGS = {'kitti': 'i143_k_eq_{stats}_s{seed}_{job}', 'waymo': 'i143_w_eq_{stats}_s{seed}_{job}'}
CHECK_TAG = 'i143_w_eq_check_s666_{job}'
BEV = re.compile(r'Car AP_R40@0\.70, 0\.70, 0\.70:\n(?:.*\n)?bev\s+AP:([\d.]+), ([\d.]+), ([\d.]+)')


def word(d):
    """The plain word of a seed-paired difference {666: d, 667: d}."""
    if set(d) != set(SEEDS):
        return 'not read'
    m = sum(d.values()) / len(d)
    if abs(m) < BAR:
        return 'level'
    if all(v <= -BAR for v in d.values()):
        return 'below'
    if all(v >= BAR for v in d.values()):
        return 'above'
    return 'unresolved'


def last_bev(text):
    hits = BEV.findall(text.replace('\r', '\n'))
    return float(hits[-1][1]) if hits else None


def eq_log(tag, root):
    hits = sorted(glob.glob(os.path.join(root, '**', tag, 'eval', 'epoch_*', tag, 'log_adabn_*.txt'), recursive=True))
    return hits


def read_eq(tag, stats, job, root, logs):
    """(AP, problems) of one EQ scoring."""
    hits = eq_log(tag, root)
    if len(hits) != 1:
        return None, [f'{len(hits)} logs for {tag}']
    text = open(hits[0], errors='replace').read()
    f = B.parse_adabn_log(text)
    bad = []
    if f.get('stats') != stats:
        bad.append(f'stats {f.get("stats")}, expected {stats}')
    if stats == 'target' and (f.get('mix') not in ('1.0', '1') or f.get('layers') not in ('None', None)):
        bad.append(f'mix {f.get("mix")} / layers {f.get("layers")}')
    rd = B.run_dir_of_job(job, logs)
    if rd is None or not f.get('ckpt') or f'/{rd}/' not in f['ckpt']:
        bad.append(f'checkpoint {f.get("ckpt")} is not from {rd}')
    if not (f.get('ckpt') or '').endswith('checkpoint_epoch_20.pth'):
        bad.append(f'checkpoint {f.get("ckpt")} is not epoch 20')
    ap = last_bev(text)
    if ap is None:
        bad.append('no Car BEV line')
    return ap, bad


def inrun_value(job, logs):
    """The last Car BEV block of the training job's logs (the epoch-20 evaluation, or the launcher's recovery)."""
    vals = []
    for p in sorted(glob.glob(os.path.join(logs, f'*_{job}_*.txt'))):
        v = last_bev(open(p, errors='replace').read())
        if v is not None:
            vals.append((os.path.getmtime(p), v, p))
    return (sorted(vals)[-1][1], sorted(vals)[-1][2]) if vals else (None, None)


def readings(eq):
    """eq[(target, stats)] = {seed: AP}; returns the R1-R4 differences and words per target."""
    out = {}
    for t in ('kitti', 'waymo'):
        r = {}
        for key, a, b in (('R1', ('none',), ('ACC', t, 'none')), ('R2', ('target',), ('ACC', t, 'target')),
                          ('R3', ('none',), ('S', t, 'target')), ('R4a', ('none',), ('S', t, 'none')),
                          ('R4b', ('target',), ('S', t, 'target'))):
            e = eq.get((t, a[0]), {})
            d = {k: e[k] - REF[b][k] for k in SEEDS if k in e}
            w = word(d)
            r[key] = dict(d=d, mean=(sum(d.values()) / len(d)) if d else None, plain=w,
                          word=WORDS[key][w] if key in WORDS and w in WORDS[key] else w)
        out[t] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('job666', type=int)
    ap.add_argument('job667', type=int)
    ap.add_argument('--out', default='/home/koyama/data/item143/eq')
    ap.add_argument('--root', default=B.OUTPUT_ROOT)
    ap.add_argument('--logs', default=os.path.join(B.ST3D_TOOLS, 'logs'))
    a = ap.parse_args(argv)
    jobs = {666: a.job666, 667: a.job667}
    eq, problems = {}, {}
    for t in ('kitti', 'waymo'):
        for stats in ('none', 'target'):
            for seed in SEEDS:
                tag = TAGS[t].format(stats=stats, seed=seed, job=jobs[seed])
                v, bad = read_eq(tag, stats, jobs[seed], a.root, a.logs)
                if bad:
                    problems[tag] = bad
                else:
                    eq.setdefault((t, stats), {})[seed] = v
    ctag = CHECK_TAG.format(job=jobs[666])
    cval, cbad = read_eq(ctag, 'none', jobs[666], a.root, a.logs)
    inrun, inrun_log = inrun_value(jobs[666], a.logs)
    check = dict(tag=ctag, value=cval, inrun=inrun, inrun_log=inrun_log, problems=cbad,
                 passed=bool(not cbad and cval is not None and inrun is not None and abs(cval - inrun) <= CHECK_TOL))
    rd = readings(eq) if check['passed'] else {}
    lines = [f'item 143 analysis 2, EQ {jobs[666]} / {jobs[667]}: Car BEV R40 0.7; check {ctag} {cval} against in-run '
             f'{inrun} -> {"PASS" if check["passed"] else "FAIL"}']
    for tag, bad in problems.items():
        lines.append(f'NOT READ {tag}: ' + '; '.join(bad))
    for (t, stats), v in sorted(eq.items()):
        lines.append(f'EQ {t} {stats}: ' + ', '.join(f's{k} {x:.4f}' for k, x in sorted(v.items())))
    for t, r in rd.items():
        for key, x in r.items():
            ds = ', '.join(f's{k} {v:+.2f}' for k, v in sorted(x['d'].items()))
            mean = f'{x["mean"]:+.2f}' if x['mean'] is not None else '-'
            lines.append(f'{t} {key}: [{ds}] mean {mean} -> {x["plain"]} ({x["word"]})')
    text = '\n'.join(lines)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'eq_read.txt'), 'w').write(text + '\n')
    json.dump(dict(jobs=jobs, check=check, problems=problems,
                   eq={f'{t}|{s}': {str(k): v for k, v in x.items()} for (t, s), x in eq.items()},
                   readings={t: {k: dict(v, d={str(s): x for s, x in v['d'].items()}) for k, v in r.items()}
                             for t, r in rd.items()}),
              open(os.path.join(a.out, 'eq_read.json'), 'w'), indent=1)
    return 0 if check['passed'] and not problems else 1


if __name__ == '__main__':
    sys.exit(main())
