"""Item 129 (b) (experiments_md 20261003_05 §5 item 129; design fixed there 2026-12-14 21:45 JST, before any by-range number at
seed 667): the lattice term L - P by range band at the SECOND training seed, IA-SSD (item 118's seed-667 x4 rows) and CenterPoint
(item 42a's seed-667 no-AdaBN scorings) on Waymo, KITTI and Lyft-40, read together with item 110's seed-666 bands. ANALYSIS:
target labels train the rows and target val labels score them; nothing trains here and nothing feeds a method.

    python3 analysis/item129_byrange_s667.py manifest OUT.json                 # stdlib only; exit 1 unless every row is ok
    python3 analysis/item110_iassd_rings.py score OUT.json T SCORE667.json     # item 110's scoring, unchanged
    python3 analysis/item129_byrange_s667.py read2 SCORE666.json SCORE667.json --txt OUT.txt

The manifest has item 110's format (each scoring's result.pkl and the Car BEV / 3D logged just before its save line, found by
item 110's own `find_scoring`), so item 110's `gate` / `score` read it as they stand. Its logged values must match the records:
IA-SSD against item 118's read (/home/koyama/data/item118/item118_read.json: per scoring on KITTI and Lyft-40, mean and spread
of the two on Waymo; 1e-4), CenterPoint against item 42a's banked no-AdaBN values (two decimals; 0.005).

`read2` (fixed with the design): per target and detector, s_k(b) = L_k(b) - P_k(b) at k = 666, 667 from item 110's row values
(each row the mean of its scorings, a row the gate fails is not read). It prints both seeds, the two-seed mean per band and the
spread |s_666(b) - s_667(b)|; item 110's word per seed, and as the two-seed word the common word when both seeds give it, else
"differs between seeds"; H1's near half (IA-SSD's term under 3 AP in each band below 30 m) per seed, "holds at both seeds"
only if it holds at each; item 110's H1 verdict per seed; pooled terms beside the recorded ones; item 110's identity checks
of the seed-667 file (CenterPoint's KITTI rows against item 48's seed-667 bands). Tests: tests/test_item129_byrange_s667.py.
"""
import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item110_iassd_rings as I  # noqa: E402  (stdlib only at import; pcdet is imported inside its scoring functions)

SEED = 667
INRUN = I.INRUN
R118 = Path('/home/koyama/data/item118/item118_read.json')

# (target, detector, row, training job, scoring, job whose error log holds it, end of its "Result is save to" path)
ROWS = []
for _row, _job in (('P', 39299), ('L', 39300)):                     # item 118, Waymo val every 5th frame, epoch 7
    for _r in (1, 2):
        ROWS.append(('waymo', 'iassd', _row, _job, 'r%d' % _r, _job, '/i98_W_%s_x4_s667_%d_r%d' % (_row, _job, _r)))
for _row, _job in (('P', 39306), ('L', 39307)):                     # item 118, cropped KITTI val, epoch 152
    ROWS.append(('kitti', 'iassd', _row, _job, INRUN, _job, '/eval_with_train/epoch_152/val'))
    ROWS.append(('kitti', 'iassd', _row, _job, 'r2', _job, '/i98_K_%s_x4_s667_%d_r2' % (_row, _job)))
for _row, _job in (('P', 39302), ('L', 39303)):                     # item 118, Lyft-40 val, epoch 30
    for _r in (1, 2):
        ROWS.append(('lyft40', 'iassd', _row, _job, 'r%d' % _r, _job, '/i98_L40_%s_x4_s667_%d_r%d' % (_row, _job, _r)))
ROWS += [   # CenterPoint, seed 667, the no-AdaBN scorings item 42a banked (episodes/20261108_05 §3.2)
    ('waymo', 'centerpoint', 'P', 27840, 'item26', 31623, '/item26_P_27840'),
    ('waymo', 'centerpoint', 'L', 31824, 'item37a', 32266, '/item37a_LW_31824'),
    ('kitti', 'centerpoint', 'P', 32284, INRUN, 32284, '/eval_with_train/epoch_152/val'),
    ('kitti', 'centerpoint', 'L', 32290, INRUN, 32290, '/eval_with_train/epoch_152/val'),
    ('lyft40', 'centerpoint', 'P', 30363, 'fs34', 31985, '/fs34_P_30363'),
    ('lyft40', 'centerpoint', 'L', 32274, 'fs37', 32276, '/fs37_LL40_s667'),
]
R118_KEY = {'waymo': 'W', 'kitti': 'K', 'lyft40': 'L40'}
CP_RECORDED = {('waymo', 'P'): 10.28, ('waymo', 'L'): 54.31, ('kitti', 'P'): 22.73, ('kitti', 'L'): 51.86,
               ('lyft40', 'P'): 37.94, ('lyft40', 'L'): 66.06}       # item 42a, no AdaBN, seed 667
POOLED_RECORDED = {('iassd', 'waymo'): 11.91, ('iassd', 'kitti'): 1.08, ('iassd', 'lyft40'): 2.99,   # item 118, seed 667
                   ('centerpoint', 'waymo'): 44.03, ('centerpoint', 'kitti'): 29.13, ('centerpoint', 'lyft40'): 28.12}


def build_manifest(rows=ROWS):
    """Item 110's manifest entries for `rows` (its log reader and scoring finder, unchanged)."""
    out = []
    for target, det, row, job, scoring, log_job, suffix in rows:
        r = dict(target=target, det=det, row=row, job=job, scoring=scoring, log_job=log_job, suffix=suffix, seed=SEED)
        lines = I.log_lines(log_job)
        if lines is None:
            out.append(dict(r, status='no unique log for job %d' % log_job))
            continue
        try:
            res, bev, d3 = I.find_scoring(lines, suffix)
        except LookupError as e:
            out.append(dict(r, status=str(e)))
            continue
        pkl = Path(res) / 'result.pkl'
        out.append(dict(r, status='ok' if pkl.exists() else 'result.pkl missing', result=str(pkl), logged_bev=bev,
                        logged_3d=d3))
    return out


def check_recorded(manifest, r118, cp=CP_RECORDED):
    """Problems: logged values that do not match item 118's read (IA-SSD) or item 42a's values (CenterPoint)."""
    probs = []
    for target, key in R118_KEY.items():
        for row in ('P', 'L'):
            got = [m['logged_bev'] for m in manifest
                   if (m['target'], m['det'], m['row']) == (target, 'iassd', row) and 'logged_bev' in m]
            rec = r118['rows']['%s_%s' % (key, row)]
            per = [s['car'][0] for s in rec['scorings'] if 'car' in s]
            if len(got) != 2:
                probs.append('iassd %s %s: %d logged scorings' % (target, row, len(got)))
            elif per:
                if len(per) != 2 or any(abs(a - b) > 1e-4 for a, b in zip(sorted(got), sorted(per))):
                    probs.append('iassd %s %s: logged %s, item 118 %s' % (target, row, sorted(got), sorted(per)))
            elif abs(sum(got) / 2 - rec['car'][0]) > 1e-4 or abs(abs(got[0] - got[1]) - rec['spread']) > 1e-4:
                probs.append('iassd %s %s: logged %s, item 118 mean %s spread %s' % (target, row, got, rec['car'][0],
                                                                                     rec['spread']))
    for (target, row), v in cp.items():
        got = [m['logged_bev'] for m in manifest
               if (m['target'], m['det'], m['row']) == (target, 'centerpoint', row) and 'logged_bev' in m]
        if len(got) != 1 or abs(got[0] - v) > 0.005:
            probs.append('centerpoint %s %s: logged %s, item 42a %.2f' % (target, row, got, v))
    return probs


def cmd_manifest(args):
    m = build_manifest()
    json.dump(m, open(args.out, 'w'), indent=1)
    for r in m:
        print('%-6s %-11s %-2s %d %-7s %-24s %s' % (r['target'], r['det'], r['row'], r['job'], r['scoring'], r['status'],
                                                    r.get('logged_bev')))
    probs = check_recorded(m, json.load(open(args.r118)))
    print('recorded values: %s' % ('all match' if not probs else 'MISMATCH\n  ' + '\n  '.join(probs)))
    return 1 if probs or any(r['status'] != 'ok' for r in m) else 0


# ---------------------------------------------------------------- reading of the two seeds
def near_half(s):
    """H1's near half: the term under 3 AP in each band below 30 m."""
    return all(s[i] < I.BAND_PRESENT for i in I.NEAR)


def seed_term(d, det):
    """The lattice term of one seed's score file for one detector, or None if a row is not read."""
    vals = {row: I.row_values(d['rows'], det, row, d['gate']) for row in ('P', 'L')}
    if vals['P'] is None or vals['L'] is None:
        return None
    s, r = I.term(vals['L']['bev'], vals['P']['bev'])
    s3 = [a - b for a, b in zip(vals['L']['d3'], vals['P']['d3'])]
    return dict(s=s, r=r, s3=s3, word=I.classify(s, r), h1=I.h1_verdict(s, r), near_half=near_half(s),
                pooled=vals['L']['pooled'] - vals['P']['pooled'], n_gt=vals['L']['n_gt'],
                gate='%s / %s' % (vals['P']['gate'], vals['L']['gate']))


def two_seed(t666, t667):
    """Both seeds' terms -> the two-seed entry of the design."""
    if t666 is None or t667 is None:
        return dict(read=False)
    s = [(a + b) / 2 for a, b in zip(t666['s'], t667['s'])]
    spread = [abs(a - b) for a, b in zip(t666['s'], t667['s'])]
    word = t666['word'] if t666['word'] == t667['word'] else 'differs between seeds (%s / %s)' % (t666['word'], t667['word'])
    return dict(read=True, mean=s, spread=spread, word=word,
                near_half='holds at both seeds' if t666['near_half'] and t667['near_half'] else
                'does not hold at both seeds (666 %s, 667 %s)' % (t666['near_half'], t667['near_half']))


def cmd_read2(args):
    d6, d7 = json.load(open(args.score666)), json.load(open(args.score667))
    if d6['target'] != d7['target'] or d6['bands'] != d7['bands']:
        raise SystemExit('the two score files differ in target or bands')
    target, bands = d7['target'], d7['bands']
    names = ['%g-%g' % (lo, hi) if hi not in (I.INF, 'inf', 'Infinity') else '%g+' % lo for lo, hi in bands]
    L = ['item 129 (b), %s: lattice term L - P, Car BEV AP_R40 at IoU 0.7 by band of the box centre (%s), seeds 666 and 667, '
         'ANALYSIS' % (target, ' / '.join(names))]
    L += ['identity (seed-667 file): ' + x for x in I.identity_checks(d7)]
    L.append('gate 666: ' + '; '.join('%s %s' % (k, v['verdict']) for k, v in sorted(d6['gate'].items())))
    L.append('gate 667: ' + '; '.join('%s %s' % (k, v['verdict']) for k, v in sorted(d7['gate'].items())))
    res = {'target': target, 'bands': names, 'detectors': {}}
    for det in ('iassd', 'centerpoint'):
        t6, t7 = seed_term(d6, det), seed_term(d7, det)
        both = two_seed(t6, t7)
        res['detectors'][det] = {'666': t6, '667': t7, 'two_seed': both}
        L.append('\n%s' % ('IA-SSD x4 (item 98 / 118)' if det == 'iassd' else 'CenterPoint (item 42a rows)'))
        for k, t in (('666', t6), ('667', t7)):
            if t is None:
                L.append('  s_%s: not read (a row is not read)' % k)
                continue
            L.append('  s_%s %s | pooled %+.2f | 3D %s | n_gt %s | gate %s | word %s%s' % (
                k, ' '.join('%+6.2f' % x for x in t['s']), t['pooled'], ' '.join('%+.2f' % x for x in t['s3']),
                '/'.join(map(str, t['n_gt'])), t['gate'], t['word'], ('; ' + t['h1']) if det == 'iassd' else ''))
        if t7 is not None:
            L.append('  pooled s_667 %+.2f against the recorded %+.2f' % (t7['pooled'], POOLED_RECORDED[(det, target)]))
        if both['read']:
            L.append('  mean  %s' % ' '.join('%+6.2f' % x for x in both['mean']))
            L.append('  spread %s' % ' '.join('%6.2f' % x for x in both['spread']))
            L.append('  two-seed word: %s' % both['word'])
            if det == 'iassd':
                L.append('  H1 near half (under 3 AP in each band below 30 m): %s' % both['near_half'])
        else:
            L.append('  two seeds: not read')
    text = '\n'.join(L) + '\n'
    print(text, end='')
    if args.txt:
        Path(args.txt).write_text(text)
        Path(args.txt).with_suffix('.json').write_text(json.dumps(res, indent=1, default=str))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('manifest'); s.add_argument('out'); s.add_argument('--r118', default=str(R118))
    s = sub.add_parser('read2'); s.add_argument('score666'); s.add_argument('score667'); s.add_argument('--txt', default=None)
    args = p.parse_args()
    return {'manifest': cmd_manifest, 'read2': cmd_read2}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
