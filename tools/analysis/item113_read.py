"""Item 113's reader (experiments_md 20261003_05 §5 item 113; rows in analysis/item113_rows.py). Standard library only.

    python3 analysis/item113_read.py --out /home/koyama/data/item113 [--json PATH]

Reads $OUT/status.txt ("tag exit ckpt"), each row's $OUT/logs/<tag>.log and the rule-A files $OUT/rulea_{Car,Pedestrian}_*.txt,
checks every row, then gives the pre-declared readings of every part found on disk. A part, or a target of parts C / S / N,
or a detector of part T, is read only if all its rows pass and its procedure checks reproduce the record within 0.05.
Exit 1 if any part found on disk is not read. Values: Car BEV / 3D AP_R40 at IoU 0.7 (KITTI: moderate), Car BEV at IoU 0.5,
Pedestrian BEV / 3D at IoU 0.5; PandaSet rows under rule A (Pandar64 360 deg, PandarGT in the cone).
Tests: tests/test_item113.py.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item113_rows as R  # noqa: E402

RULE = 2.0          # Table S1: |mean| >= 2 with one sign
SPREAD = 3.0        # seeds more than 3 apart: sign only
N_SWAPPED = 34      # item 68's LN rows replace every one of CenterPoint's 34 BatchNorm layers
STATS_FRAMES = 1000

# As trained (records): intensity terms, Car BEV @0.7 and Pedestrian BEV @0.5, per seed: (O^i, IM).
AS_TRAINED_CAR = {'K': {666: (81.1045, 74.3794), 667: (80.1530, 61.1094), 668: (80.8311, 58.1012)},
                  'W': {666: (66.5484, 66.0439), 667: (66.5541, 65.9974)},
                  'P': {666: (83.64, 81.62), 667: (83.72, 81.66)},
                  'G': {666: (81.98, 80.47), 667: (81.49, 80.37)}}
AS_TRAINED_PED = {'K': {666: (51.9265, 4.3226), 667: (50.4121, 2.6505), 668: (45.2116, 1.8626)},
                  'W': {666: (64.6137, 60.3189), 667: (64.6148, 59.4480)},
                  'P': {666: (51.27, 47.26), 667: (51.25, 48.77)},
                  'G': None}   # PandarGT's intensity rows have no Pedestrian score on record
# The gap row (item 89 / Table S1): oracle per seed (Car BEV, Ped BEV), the control as scored and (KITTI, Waymo) under AdaBN.
ORACLE = {'kitti': [(80.3301, 43.5586), (78.7865, 45.5754), (80.6828, 46.2868)],
          'waymo': [(65.6287, 60.6834), (65.6243, 61.2291)],
          'p64': [(81.6711, 46.5860), (81.8492, 48.3212)],
          'l64': [(62.3439, 35.2797), (62.5442, 33.1893)],
          'l40': [(76.6002, 46.7296), (76.6579, 44.9155)],
          'pgt': [(81.7482, 46.2503), (81.5036, 45.3051)]}
PRINTED_GAP = {'kitti': 44.3, 'waymo': 64.2, 'p64': 74.5, 'l64': 53.6, 'l40': 64.4, 'pgt': 81.6}
CONTROL = {'kitti': {666: (41.5709, 2.3879), 667: (31.7571, 0.5406), 668: (33.6051, 1.8682)},
           'waymo': {666: (2.2001, 0.1201), 667: (1.3296, 0.0333), 668: (0.8583, 0.2082)},
           'p64': {666: (7.2801, 0.1695)}, 'l64': {666: (8.8222, 0.0309)}, 'l40': {666: (12.2349, 0.0872)},
           'pgt': {666: (0.0356, 0.1300)}}
CONTROL_ADA_RECORD = {  # KITTI: item 39 B1 (32329, nuscenes2kitti.yaml); Waymo: item 84 (38003, nuscenes2waymo.yaml)
    'kitti': {666: (65.2630, 18.5532), 667: (66.7623, 16.4796), 668: (65.2996, 21.3274)},
    'waymo': {666: (45.2996, 7.2651), 667: (44.6854, 7.4287), 668: (45.3625, 6.6588)}}
FULL_VAL = {'P': {666: 19.7653, 667: 22.7305, 668: 46.0494}, 'L': {666: 68.0926, 667: 51.8571, 668: 55.5881}}
CTL_ON_P_PATTERN = {666: 45.0664, 667: 43.5558, 668: 45.6415}   # item 39 B2 (c), the control on the same lattice val

_HDR = {'car': 'Car AP_R40@0.70, 0.70, 0.70:', 'car05': 'Car AP_R40@0.70, 0.50, 0.50:',
        'ped': 'Pedestrian AP_R40@0.50, 0.50, 0.50:'}
_LINE = re.compile(r'^(bbox|bev|3d|aos)\s+AP:\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)')


def mean(v):
    return sum(v) / len(v)


def parse_log(text):
    """Values and checks of one evaluation's log (the last block of each kind; column 1 = moderate)."""
    lines = text.replace('\r', '\n').splitlines()
    out = {}
    for key, hdr in _HDR.items():
        idx = [i for i, ln in enumerate(lines) if ln.rstrip().endswith(hdr)]
        if not idx:
            continue
        vals = {}
        for ln in lines[idx[-1] + 1:idx[-1] + 5]:
            m = _LINE.match(ln.strip())
            if m:
                vals[m.group(1)] = tuple(float(x) for x in m.group(2, 3, 4))
        if 'bev' in vals and '3d' in vals:
            out[key] = (vals['bev'][1], vals['3d'][1])
            out[key + '_cols'] = vals['bev']
            if 'bbox' in vals:
                out[key + '_bbox'] = vals['bbox'][1]
    m = re.findall(r'==> Done \(loaded (\d+)/(\d+)\)', text)
    out['loaded'] = tuple(int(x) for x in m[-1]) if m else None
    out['not_updated'] = len(re.findall(r'Not updated weight', text))
    m = re.findall(r'\[adabn\] statistics from (\d+) of (\d+) (\w+) frames', text)
    out['stats'] = (int(m[-1][0]), int(m[-1][1]), m[-1][2]) if m else None
    m = re.findall(r'(\d+) BatchNorm layers replaced', text)
    out['swapped'] = int(m[-1]) if m else None
    out['fov_filter'] = bool(re.search(r'DATA_CONFIG_TAR\.TEST\.BOX_FILTER\.FOV_FILTER: True', text))
    m = re.findall(r'Run data is saved locally in \S*run-[0-9_]+-([a-z0-9]+)', text)
    out['wandb'] = m[0] if m else None
    return out


def parse_rule_a(text, cls, prefix='i113_'):
    """{tag: {'car': (bev, 3d), 'car05': (bev, 3d)}} or {tag: {'ped': (bev, 3d)}} from pandaset_eval_protocols.py output
    (protocols as_scored rule_A, in that order; --iou05 adds the IoU 0.5 cells). `prefix`: the item's tag prefix (item 122
    reuses this parser with 'i122_')."""
    out = {}
    for ln in text.splitlines():
        f = ln.split(None, 1)
        if not f or not f[0].startswith(prefix) or len(f) < 2 or 'no predictions' in f[1]:
            continue
        strict, _, loose = f[1].partition('IoU 0.5:')
        nums = [float(x) for x in re.findall(r'-?\d+\.\d+', strict)]
        nl = [float(x) for x in re.findall(r'-?\d+\.\d+', loose)]
        if len(nums) != 4 or (loose and len(nl) != 4):
            continue
        if cls == 'Car':
            out[f[0]] = {'car': (nums[2], nums[3])}
            if nl:
                out[f[0]]['car05'] = (nl[2], nl[3])
        elif cls == 'Pedestrian':
            out[f[0]] = {'ped': (nums[2], nums[3])}
    return out


def load(out_dir):
    out_dir = Path(out_dir)
    status = {}
    if (out_dir / 'status.txt').exists():
        for ln in (out_dir / 'status.txt').read_text().splitlines():
            f = ln.split()
            if len(f) >= 2 and f[0].startswith('i113_'):
                status[f[0]] = int(f[1]) if f[1].lstrip('-').isdigit() else 99   # the last line of a tag wins
    logs = {}
    for t in status:
        p = out_dir / 'logs' / (t + '.log')
        if p.exists():
            logs[t] = parse_log(p.read_text(errors='replace'))
    rule_a = {}
    for cls in ('Car', 'Pedestrian'):
        for p in sorted(out_dir.glob('rulea_%s_*.txt' % cls), key=lambda q: q.stat().st_mtime):
            for t, v in parse_rule_a(p.read_text(errors='replace'), cls).items():
                rule_a.setdefault(t, {}).update(v)
    return status, logs, rule_a


def row_values(r, logs, rule_a):
    """(values, problems) of one row of R.ROWS."""
    part, row, seed, job, epoch, cfg, _, stats = r
    t = R.tag(part, row, seed, job, stats)
    lg = logs.get(t)
    if lg is None:
        return None, ['%s: no log' % t]
    bad = []
    if lg['loaded'] is None or lg['loaded'][0] != lg['loaded'][1] or lg['not_updated']:
        bad.append('%s: checkpoint not fully loaded (%s, %d not updated)' % (t, lg['loaded'], lg['not_updated']))
    if stats == 'target' and (lg['stats'] is None or lg['stats'][0] != STATS_FRAMES or lg['stats'][2] != 'train'):
        bad.append('%s: AdaBN statistics %s, not %d TRAIN frames' % (t, lg['stats'], STATS_FRAMES))
    if part == 'N' and lg['swapped'] != N_SWAPPED:
        bad.append('%s: %s BatchNorm layers replaced, not %d' % (t, lg['swapped'], N_SWAPPED))
    if part in ('K', 'T') and not lg['fov_filter']:
        bad.append('%s: no DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: True in the log' % t)
    if R.pandaset_target(part, row) is not None:
        ra = rule_a.get(t, {})
        if 'car' not in ra or 'ped' not in ra:
            bad.append('%s: rule A not scored (%s)' % (t, sorted(ra)))
            return None, bad
        vals = dict(ra)
        vals.setdefault('car05', None)
        vals['as_scored_bbox'] = lg.get('car_bbox')
    else:
        if 'car' not in lg or 'ped' not in lg:
            return None, bad + ['%s: no Car / Pedestrian block in the log' % t]
        vals = {'car': lg['car'], 'car05': lg.get('car05'), 'ped': lg['ped']}
        if part in ('K', 'T') and len(set(lg['car_cols'])) == 1:
            bad.append('%s: three equal difficulty columns on a KITTI target' % t)
    vals['wandb'] = lg['wandb']
    key = (part, row, seed, stats)
    if key in R.RECORDED:
        want = R.RECORDED[key][0]
        if abs(vals['car'][0] - want) > R.TOL:
            bad.append('%s: procedure check %.4f against %.4f on record (%s)' % (t, vals['car'][0], want,
                                                                              R.RECORDED[key][2]))
    if key in R.RECORDED_BBOX:
        want = R.RECORDED_BBOX[key]
        if vals.get('as_scored_bbox') is None or abs(vals['as_scored_bbox'] - want) > R.TOL:
            bad.append('%s: as-scored Car bbox AP %s against %.4f on record' % (t, vals.get('as_scored_bbox'), want))
    return vals, bad


def word_term(ts):
    """Table S1's rule at n seeds: |mean| >= 2 with one sign -> detected; seeds > 3 apart -> sign only."""
    m = mean(ts)
    sign = '+' if m > 0 else '-'
    if abs(m) >= RULE and (all(x > 0 for x in ts) or all(x < 0 for x in ts)):
        return 'detected, sign only (%s)' % sign if max(ts) - min(ts) > SPREAD else 'detected (%s)' % sign
    return 'not detected'


def word_ped(ts, floor):
    """Item 77's Pedestrian words at n seeds: |mean| >= max(2, floor) with one sign at every seed."""
    m = mean(ts)
    one = all(x > 0 for x in ts) or all(x < 0 for x in ts)
    return ('detected (%s)' % ('+' if m > 0 else '-')) if abs(m) >= max(RULE, floor) and one else 'not detected'


def share_class(r):
    if r < 0:
        return 'the term reverses under AdaBN'
    if r > 1:
        return 'the term grows under AdaBN'
    if r <= 1 / 3:
        return 'most of the term goes under AdaBN'
    if r >= 2 / 3:
        return 'most of the term stays under AdaBN'
    return 'AdaBN removes part of the term'


def share_word(ta, t):
    """r = mean(t_A) / mean(t) in thirds; per-seed r beside, 'seeds disagree' if they fall in different classes."""
    r = mean(ta) / mean(t)
    per = [a / b for a, b in zip(ta, t)]
    w = share_class(r)
    if len({share_class(x) for x in per}) > 1:
        w += ', seeds disagree'
    return r, per, w


def read_intensity(part, vals):
    seeds = sorted(R.INTENSITY_JOBS[part][1])
    get = lambda row, s, k, i: vals[(part, row, s, 'target')][k][i]  # noqa: E731
    o_car = [get('Oi', s, 'car', 0) for s in seeds]
    i_car = [get('IM', s, 'car', 0) for s in seeds]
    ta = [a - b for a, b in zip(o_car, i_car)]
    t = [AS_TRAINED_CAR[part][s][0] - AS_TRAINED_CAR[part][s][1] for s in seeds]
    res = dict(seeds=seeds, car=dict(oi_ada=o_car, im_ada=i_car, term_ada=ta, mean_ada=mean(ta),
                                     spread_ada=max(ta) - min(ta), word_ada=word_term(ta), term=t, mean=mean(t),
                                     word_as_trained=word_term(t)))
    if word_term(t) != 'not detected':
        r, per, w = share_word(ta, t)
        res['car'].update(r=r, r_per_seed=per, share_word=w, removed=1 - r)
    else:
        res['car']['share_word'] = 'not formed: the as-trained term is not detected'
    res['car']['oracle_change'] = [o - AS_TRAINED_CAR[part][s][0] for o, s in zip(o_car, seeds)]
    res['car']['oracle_flag'] = [abs(x) > 1 for x in res['car']['oracle_change']]
    o05 = [vals[(part, 'Oi', s, 'target')]['car05'] for s in seeds]
    i05 = [vals[(part, 'IM', s, 'target')]['car05'] for s in seeds]
    if all(o05) and all(i05):
        res['car']['term_ada_iou05'] = [a[0] - b[0] for a, b in zip(o05, i05)]
    res['car']['term_ada_3d'] = [get('Oi', s, 'car', 1) - get('IM', s, 'car', 1) for s in seeds]
    o_ped = [get('Oi', s, 'ped', 0) for s in seeds]
    i_ped = [get('IM', s, 'ped', 0) for s in seeds]
    tp = [a - b for a, b in zip(o_ped, i_ped)]
    floor = max(o_ped) - min(o_ped)
    res['ped'] = dict(oi_ada=o_ped, im_ada=i_ped, term_ada=tp, mean_ada=mean(tp), floor=floor, word_ada=word_ped(tp, floor))
    if AS_TRAINED_PED[part]:
        tpt = [AS_TRAINED_PED[part][s][0] - AS_TRAINED_PED[part][s][1] for s in seeds]
        res['ped'].update(term=tpt, mean=mean(tpt))
        r, per, w = share_word(tp, tpt)
        res['ped'].update(r=r, r_per_seed=per, share_word=w)
    return res


def read_control(vals, targets, with_seeds):
    """Parts C (+ S): per target, the control as scored here, under AdaBN, d = AdaBN - as scored, and the gap rows."""
    out = {}
    for t in targets:
        seeds = [666] + ([667, 668] if with_seeds.get(t) else [])
        none = {s: vals[('C' if s == 666 else 'S', 'ctl_' + t, s, 'none')] for s in seeds}
        ada = {s: vals[('C' if s == 666 else 'S', 'ctl_' + t, s, 'target')] for s in seeds}
        o = ORACLE[t]
        om_car, om_ped = mean([x[0] for x in o]), mean([x[1] for x in o])
        d = {s: ada[s]['car'][0] - none[s]['car'][0] for s in seeds}
        r = dict(seeds=seeds, none={s: none[s]['car'] for s in seeds}, ada={s: ada[s]['car'] for s in seeds},
                 ada_ped={s: ada[s]['ped'] for s in seeds}, none_ped={s: none[s]['ped'] for s in seeds},
                 ada_car05={s: ada[s]['car05'] for s in seeds}, d=d,
                 gap_printed=om_car - CONTROL[t][666][0], gap_ada_s666=om_car - ada[666]['car'][0],
                 gap_ped_printed=om_ped - CONTROL[t][666][1], gap_ped_ada_s666=om_ped - ada[666]['ped'][0])
        if len(seeds) == 3:
            dd = list(d.values())
            one = all(x > 0 for x in dd) or all(x < 0 for x in dd)
            r.update(mean_d=mean(dd), range_d=max(dd) - min(dd),
                     word=('detectable (%s)' % ('+' if mean(dd) > 0 else '-')) if abs(mean(dd)) >= RULE and one
                     else 'not detectable',
                     gap_three_seeds=om_car - mean([none[s]['car'][0] for s in seeds]),
                     gap_ada_three_seeds=om_car - mean([ada[s]['car'][0] for s in seeds]))
        else:
            r['word'] = 'one seed: no word'
        out[t] = r
    return out


def records_kitti_waymo():
    out = {}
    for t in ('kitti', 'waymo'):
        o = ORACLE[t]
        om_car, om_ped = mean([x[0] for x in o]), mean([x[1] for x in o])
        c, a = CONTROL[t], CONTROL_ADA_RECORD[t]
        out[t] = dict(control_mean=mean([v[0] for v in c.values()]), control_ada_mean=mean([v[0] for v in a.values()]),
                      gap_printed=om_car - mean([v[0] for v in c.values()]),
                      gap_ada=om_car - mean([v[0] for v in a.values()]),
                      gap_ped_printed=om_ped - mean([v[1] for v in c.values()]),
                      gap_ped_ada=om_ped - mean([v[1] for v in a.values()]))
    return out


def word_spread(spread, full_spread):
    """Items 33d / 33e / 42a': the seeds on their own training clouds."""
    if spread <= SPREAD:
        return 'the seeds agree on their own clouds: the full-val spread is extrapolation, as R1 / R3'
    if spread >= full_spread / 2:
        return 'the seeds already differ on their own clouds'
    return 'reported as is, no verdict'


def read_thinned(vals, which):
    seeds = [666, 667, 668]
    v = [vals[('T', which, s, 'none')]['car'][0] for s in seeds]
    full = [FULL_VAL[which][s] for s in seeds]
    fs = max(full) - min(full)
    res = dict(own=v, own_3d=[vals[('T', which, s, 'none')]['car'][1] for s in seeds],
               own_ped=[vals[('T', which, s, 'none')]['ped'][0] for s in seeds], spread=max(v) - min(v), full=full,
               full_spread=fs, word=word_spread(max(v) - min(v), fs))
    if which == 'P':
        res['control_on_same_val'] = [CTL_ON_P_PATTERN[s] for s in seeds]
    return res


def groups():
    """Read units: name -> (rows, extra rows whose checks it needs)."""
    g = {}
    for part in ('K', 'W', 'P', 'G'):
        g[part] = [r for r in R.ROWS if r[0] == part]
    for t in R.TARGETS:
        c = [r for r in R.ROWS if r[0] == 'C' and r[1] == 'ctl_' + t]
        g['C_' + t] = c
        g['S_' + t] = c + [r for r in R.ROWS if r[0] == 'S' and r[1] == 'ctl_' + t]
        g['N_' + t] = [r for r in R.ROWS if r[0] == 'C' and r[1] == 'ctl_' + t and r[7] == 'none'] + \
            [r for r in R.ROWS if r[0] == 'N' and r[1] == 'ln_' + t]
    g['T_P'] = [r for r in R.ROWS if r[0] == 'T' and r[1] in ('ctlP', 'P')]
    g['T_L'] = [r for r in R.ROWS if r[0] == 'T' and r[1] == 'L']
    return g


def readings(status, logs, rule_a):
    present = {t.split('_')[1] for t in status}
    vals, probs = {}, {}
    for r in R.ROWS:
        t = R.tag(r[0], r[1], r[2], r[3], r[7])
        if t not in status:
            continue
        v, bad = row_values(r, logs, rule_a)
        if status[t] != 0:
            bad = ['%s: exit %d' % (t, status[t])] + bad
        probs[(r[0], r[1], r[2], r[7])] = bad
        if v is not None:
            vals[(r[0], r[1], r[2], r[7])] = v
    out = dict(parts_present=sorted(present), units={}, not_read={})
    for name, rows in groups().items():
        if name.split('_')[0] not in present:
            continue
        bad = []
        for r in rows:
            k = (r[0], r[1], r[2], r[7])
            if R.tag(*r[:4], r[7]) not in status:
                bad.append('%s: not run' % R.tag(*r[:4], r[7]))
            bad += probs.get(k, [])
        if bad:
            out['not_read'][name] = bad
    read = lambda n: n.split('_')[0] in present and n not in out['not_read']  # noqa: E731
    for part in ('K', 'W', 'P', 'G'):
        if read(part):
            out['units'][part] = read_intensity(part, vals)
    ok = [t for t in R.TARGETS if read('C_' + t)]
    if ok:
        out['units']['C'] = read_control(vals, ok, {t: read('S_' + t) for t in ok})
    out['units']['C_records'] = records_kitti_waymo()
    for t in R.TARGETS:
        if read('N_' + t):
            v = [vals[('N', 'ln_' + t, s, 'none')] for s in sorted(R.LN_JOBS)]
            out['units']['N_' + t] = dict(car=[x['car'] for x in v], ped=[x['ped'] for x in v],
                                          mean_car=mean([x['car'][0] for x in v]),
                                          spread_car=max(x['car'][0] for x in v) - min(x['car'][0] for x in v))
    for which in ('P', 'L'):
        if read('T_' + which):
            out['units']['T_' + which] = read_thinned(vals, which)
    out['problems'] = {'%s_%s_s%d_%s' % k: v for k, v in probs.items() if v}
    return out


def fmt(x, d=2):
    return 'NA' if x is None else ('%+.*f' % (d, x))


def report(res):
    L = ['item 113: the referees\' evaluation-only requests (T05 §5 item 113). ANALYSIS: target labels score only.',
         'parts on disk: %s' % ' '.join(res['parts_present'])]
    for name, bad in sorted(res['not_read'].items()):
        L.append('NOT READ %s:' % name)
        L += ['  - ' + b for b in bad]
    for part in ('K', 'W', 'P', 'G'):
        u = res['units'].get(part)
        if not u:
            continue
        c, p = u['car'], u['ped']
        L.append('[%s] intensity term O^i - IM, seeds %s' % (part, u['seeds']))
        L.append('  Car BEV @0.7 as trained %s mean %+.2f (%s)' % (' / '.join(fmt(x) for x in c['term']), c['mean'],
                                                                   c['word_as_trained']))
        L.append('  Car BEV @0.7 under AdaBN: O^i %s, IM %s -> term %s, mean %+.2f, spread %.2f: %s' % (
            ' / '.join('%.2f' % x for x in c['oi_ada']), ' / '.join('%.2f' % x for x in c['im_ada']),
            ' / '.join(fmt(x) for x in c['term_ada']), c['mean_ada'], c['spread_ada'], c['word_ada']))
        if 'r' in c:
            L.append('  share left r = %.3f (per seed %s): %s; AdaBN removes %.0f %%' % (
                c['r'], ' / '.join('%.3f' % x for x in c['r_per_seed']), c['share_word'], 100 * c['removed']))
        else:
            L.append('  share: %s' % c['share_word'])
        L.append('  oracle change under AdaBN %s%s' % (' / '.join(fmt(x) for x in c['oracle_change']),
                                                      ' FLAGGED (> 1 AP)' if any(c['oracle_flag']) else ''))
        L.append('  beside: 3D @0.7 term %s; BEV @0.5 term %s' % (
            ' / '.join(fmt(x) for x in c['term_ada_3d']), ' / '.join(fmt(x) for x in c.get('term_ada_iou05', [])) or 'NA'))
        L.append('  Pedestrian BEV @0.5 under AdaBN: term %s, mean %+.2f, floor %.2f: %s%s' % (
            ' / '.join(fmt(x) for x in p['term_ada']), p['mean_ada'], p['floor'], p['word_ada'],
            '' if 'r' not in p else '; as trained %s, r = %.3f: %s' % (' / '.join(fmt(x) for x in p['term']), p['r'],
                                                                     p['share_word'])))
    c = res['units'].get('C')
    rec = res['units']['C_records']
    L.append('[C] the source-only control under AdaBN, and the gap row (oracle seed mean - control)')
    for t in ('kitti', 'waymo'):
        r = rec[t]
        L.append('  %-30s on record: control %.2f -> AdaBN %.2f (three seeds); gap %.2f -> %.2f; Ped gap %.2f -> %.2f'
                 % (t, r['control_mean'], r['control_ada_mean'], r['gap_printed'], r['gap_ada'], r['gap_ped_printed'],
                    r['gap_ped_ada']))
    for t in R.TARGETS:
        if not c or t not in c:
            continue
        r = c[t]
        L.append('  %-30s s666: %.2f -> AdaBN %.2f / %.2f (3D), d %+.2f; gap %.2f -> %.2f; Ped %.2f -> %.2f, Ped gap %.2f '
                 '-> %.2f; %s' % (R.TARGET_NAME[t], r['none'][666][0], r['ada'][666][0], r['ada'][666][1], r['d'][666],
                                 r['gap_printed'], r['gap_ada_s666'], r['none_ped'][666][0], r['ada_ped'][666][0],
                                 r['gap_ped_printed'], r['gap_ped_ada_s666'], r['word']))
        if len(r['seeds']) == 3:
            L.append('    three seeds: d %s, mean %+.2f, range %.2f: %s; gap (three-seed control) %.2f -> %.2f' % (
                ' / '.join(fmt(r['d'][s]) for s in r['seeds']), r['mean_d'], r['range_d'], r['word'],
                r['gap_three_seeds'], r['gap_ada_three_seeds']))
    for t in R.TARGETS:
        u = res['units'].get('N_' + t)
        if u:
            L.append('[N] LN source-only on %s: Car BEV %s (mean %.2f, spread %.2f); Ped BEV %s' % (
                R.TARGET_NAME[t], ' / '.join('%.2f' % x[0] for x in u['car']), u['mean_car'], u['spread_car'],
                ' / '.join('%.2f' % x[0] for x in u['ped'])))
    for which, name in (('P', 'lattice detector P_K (h^lat)'), ('L', 'equal-density detector L_K (h^eq)')):
        u = res['units'].get('T_' + which)
        if u:
            L.append('[T] %s on val thinned as trained: %s, spread %.2f (full val %s, spread %.2f): %s' % (
                name, ' / '.join('%.2f' % x for x in u['own']), u['spread'], ' / '.join('%.2f' % x for x in u['full']),
                u['full_spread'], u['word']))
            if which == 'P':
                L.append('    beside: the control on the same lattice val %s' % ' / '.join(
                    '%.2f' % x for x in u['control_on_same_val']))
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='/home/koyama/data/item113')
    p.add_argument('--json', default=None)
    a = p.parse_args()
    res = readings(*load(a.out))
    print(report(res))
    jp = a.json or str(Path(a.out) / 'item113_readings.json')
    Path(jp).write_text(json.dumps(res, indent=1, default=str))
    sys.exit(1 if res['not_read'] else 0)


if __name__ == '__main__':
    main()
