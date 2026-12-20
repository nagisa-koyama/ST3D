"""Collect item 133 FRV (experiments_md 20261003_05 §5 item 133 FR, procedure fixed 2026-12-20 13:12 JST, before any number)
and apply its fixed readings. Reads only logs (seconds; fine on the master node).

    python3 analysis/item133_frv_collect.py --jobs 41393 41394 41395 41396 [--json out.json]

A, full AdaBN of the BatchNorm FR rows: cost_A = O_A - X_A per seed against F's cropped O under AdaBN, intensity O^i_A - I_A,
by the paper's rule (mean >= 2 with one sign at both seeds -> read; spread > 3 -> sign only; else n.d.); each printed beside
its as-trained reading (F's cropped O as trained minus the row's in-run epoch-152 value). Every A row must log 1,000
statistics frames.

D, the drop check (Appendix A) for R8 and R9: the procedure check (F's O seed 666 `none` on F's config) must lie within 0.05
of its logged value, or nothing in D is read. Then per seed R_cut - O_cut >= 2 drops the row at that seed (R9 on the
background cut, R8 on the in-box cut); a row stands only if kept at both seeds. Pedestrian BEV at IoU 0.5 is printed beside.

P (item 133 FRP), IV-D's pitch reliance of the cropped oracle: F's cropped O seed 666 unperturbed (the procedure check, within
0.05 of its logged value, or nothing in P is read) and at OSENS-2's pitches -2 / -1 / +1 / +2 deg. d = pitched - unperturbed;
"sensitive" if d <= -2 (OSENS-2's rule, one seed as the column it replaces). 3D printed beside.

Car AP_R40 at IoU 0.7, BEV moderate, KITTI val with the camera-FOV filter, on cropped val. ANALYSIS: target labels score only.
"""
import argparse
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import make_item133_configs as m133  # noqa: E402
from item42_collect import STATS, ap_block, read_log, verdict  # noqa: E402

REPO = TOOLS.parent
F_O = {666: 84.3041, 667: 84.4366}  # F's cropped O as trained, epoch 152 (40943 b6sji31y / 40947 7tx695jz)
F_O_A_DIR = REPO / 'output/da-ieee-access-analysis/item133/centerpoint-item133-f-kitti-fovcrop-o'
CHECK_TOL = 0.05
DROP = 2.0
HPED = 'Pedestrian AP_R40@0.50, 0.50, 0.50:'


def result_dir(tag, cfg):
    group, stem = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem
    return REPO / 'output' / group / stem / tag / 'eval' / 'epoch_152' / tag


def read_eval(d):
    """Car BEV / 3D IoU 0.7 moderate, Pedestrian BEV IoU 0.5 moderate and the statistics frames of an adabn_eval log."""
    got = read_log((d, 'log_adabn_*.txt', None))
    if got is None:
        return None
    lines = Path(got['log']).read_text(errors='replace').replace('\r', '\n').splitlines()
    ped, _ = ap_block(lines, HPED)
    st = [STATS.search(line) for line in lines]
    st = [m for m in st if m]
    got['ped05'] = ped[1] if ped else None
    got['stats_frames'] = int(st[0].group(1)) if st else 0
    return got


def wandb_ids(jobs):
    out = {}
    pat = re.compile(r'View run (i133FR\w+) at: https://wandb\.ai/nagisa/st3d/runs/([a-z0-9]+)')
    for j in jobs:
        for log in (TOOLS / 'logs').glob('output_%s_*.txt' % j):
            text = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text(errors='replace').replace('\r', '\n'))
            for m in pat.finditer(text):
                out[m.group(1)] = m.group(2)
    return out


def in_run(job):
    """The row's in-run epoch-152 evaluation, from its training log."""
    return read_log((TOOLS / 'logs', 'error_%d_*.txt' % job, 152))


def f_o_adabn():
    out = {}
    for seed in (666, 667):
        got = read_log((F_O_A_DIR / ('i133F_O_s%d_adabn' % seed), '**/log_adabn_*.txt', None))
        out[seed] = got['bev07'] if got else None
    return out


def collect(jobs):
    ids, foa = wandb_ids(jobs), f_o_adabn()
    a, d, problems = {}, {}, []
    for tag, cfg, job, _, _ in m133.frv_rows('A'):
        row, seed = tag.split('_')[1], int(tag.split('_')[3][1:])
        ev, tr = read_eval(result_dir(tag, cfg)), in_run(job)
        if ev is not None and ev['stats_frames'] != 1000:
            problems.append('%s: %d statistics frames, not 1000' % (tag, ev['stats_frames']))
        a[(row, seed)] = dict(tag=tag, job=job, wandb=ids.get(tag), adabn=ev and ev['bev07'], adabn_3d=ev and ev['d307'],
                              trained=tr and tr['bev07'])
    for tag, cfg, job, _, _ in m133.frv_rows('D'):
        kind, row, seed = tag.split('_')[0][len('i133FRD'):], tag.split('_')[1], int(tag.split('_')[3][1:])
        ev = read_eval(result_dir(tag, cfg))
        d[(kind, row, seed)] = dict(tag=tag, job=job, wandb=ids.get(tag), bev07=ev and ev['bev07'], ped05=ev and ev['ped05'])
    return a, d, foa, problems


def fmt(v, sign=False):
    return 'pending' if v is None else (('%+.2f' if sign else '%.2f') % v)


def report(a, d, foa):
    out = {'A': [], 'D': {}}
    print('F cropped O under AdaBN: %s / %s' % (fmt(foa[666]), fmt(foa[667])))
    print('\nA, full AdaBN (cost_A = O_A - X_A; as trained beside)')
    for row in [r for r in m133.FR_BN_ROWS if r not in ('OI', 'I')] + ['intensity']:
        if row == 'intensity':
            ca = [None if a[('OI', s)]['adabn'] is None or a[('I', s)]['adabn'] is None
                  else a[('OI', s)]['adabn'] - a[('I', s)]['adabn'] for s in (666, 667)]
            ct = [None if a[('OI', s)]['trained'] is None or a[('I', s)]['trained'] is None
                  else a[('OI', s)]['trained'] - a[('I', s)]['trained'] for s in (666, 667)]
        else:
            ca = [None if a[(row, s)]['adabn'] is None or foa[s] is None else foa[s] - a[(row, s)]['adabn'] for s in (666, 667)]
            ct = [None if a[(row, s)]['trained'] is None else F_O[s] - a[(row, s)]['trained'] for s in (666, 667)]
        va, ma, sa = verdict(ca)
        vt, mt, st = verdict(ct)
        print('%-9s AdaBN %s / %s -> %s (mean %s, spread %s) | as trained %s / %s -> %s (mean %s)' % (
            row, fmt(ca[0], 1), fmt(ca[1], 1), va, fmt(ma, 1), fmt(sa), fmt(ct[0], 1), fmt(ct[1], 1), vt, fmt(mt, 1)))
        out['A'].append(dict(row=row, cost_adabn=ca, verdict_adabn=va, mean_adabn=ma, spread_adabn=sa,
                             cost_trained=ct, verdict_trained=vt, mean_trained=mt))
    for key in sorted(a):
        r = a[key]
        print('  %-30s %s AdaBN %s (3D %s), in-run %s' % (r['tag'], r['wandb'], fmt(r['adabn']), fmt(r['adabn_3d']),
                                                          fmt(r['trained'])))
    chk = d[('chk', 'O', 666)]['bev07']
    ok = chk is not None and abs(chk - F_O[666]) <= CHECK_TOL
    print('\nD, procedure check: %s against %.4f -> %s' % (fmt(chk), F_O[666], 'passes' if ok else 'FAILS: nothing in D is read'))
    out['D']['check'] = dict(value=chk, logged=F_O[666], passes=ok)
    for kind, row in (('bg', m133.FRCUT['bg']), ('fg', m133.FRCUT['fg'])):
        diffs, kept = [], []
        for s in (666, 667):
            o, r = d[(kind, 'O', s)], d[(kind, row, s)]
            diff = None if o['bev07'] is None or r['bev07'] is None else r['bev07'] - o['bev07']
            diffs.append(diff)
            kept.append(None if diff is None else diff < DROP)
            print('  %s seed %d: O_cut %s (%s), %s_cut %s (%s), d %s -> %s; Pedestrian BEV 0.5 O %s, %s %s' % (
                kind, s, fmt(o['bev07']), o['wandb'], row, fmt(r['bev07']), r['wandb'], fmt(diff, 1),
                'pending' if diff is None else ('kept' if diff < DROP else 'dropped'), fmt(o['ped05']), row, fmt(r['ped05'])))
        word = ('pending' if None in kept or not ok else
                'stands (kept at both seeds)' if all(kept) else 'dropped by the matched cut')
        print('  %s: %s' % (row, word))
        out['D'][row] = dict(diffs=diffs, kept=kept, word=word)
    return out


SENSITIVE = -2.0


def collect_p(jobs):
    ids, out = wandb_ids(jobs), {}
    for tag, cfg, job, _, _ in m133.frv_rows('P'):
        ev = read_eval(result_dir(tag, cfg))
        out[tag[len('i133FRP'):].split('_')[0]] = dict(tag=tag, job=job, wandb=ids.get(tag), bev07=ev and ev['bev07'],
                                                       d307=ev and ev['d307'])
    return out


def report_p(p):
    chk = p['chk']['bev07']
    ok = chk is not None and abs(chk - F_O[666]) <= CHECK_TOL
    print('\nP, pitch reliance of cropped O seed 666: unperturbed %s (3D %s, %s) against logged %.4f -> %s'
          % (fmt(chk), fmt(p['chk']['d307']), p['chk']['wandb'], F_O[666], 'pending' if chk is None else 'passes' if ok else 'FAILS: nothing in P is read'))
    out = dict(check=dict(value=chk, logged=F_O[666], passes=ok), pitches={})
    for k in m133.FRPITCH:
        r = p[k]
        d = None if r['bev07'] is None or chk is None else r['bev07'] - chk
        word = 'pending' if d is None or not ok else ('sensitive' if d <= SENSITIVE else 'not sensitive')
        print('  pitch %s: BEV %s (3D %s, %s), d %s -> %s' % (k, fmt(r['bev07']), fmt(r['d307']), r['wandb'], fmt(d, 1), word))
        out['pitches'][k] = dict(r, d=d, word=word)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', nargs='+', required=True)
    ap.add_argument('--json')
    args = ap.parse_args()
    a, d, foa, problems = collect(args.jobs)
    out = report(a, d, foa)
    out['P'] = report_p(collect_p(args.jobs))
    for p in problems:
        print('PROBLEM:', p)
    if args.json:
        out['rows_A'] = {'%s_%d' % k: v for k, v in a.items()}
        out['rows_D'] = {'%s_%s_%d' % k: v for k, v in d.items()}
        out['F_O_adabn'] = foa
        out['problems'] = problems
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
