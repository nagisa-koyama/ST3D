"""experiments_md T05 §5 item 146 reader, part 1 (W->L_40, the user's choice of 2026-12-22 ~02:45 JST): the Waymo oracle O2 on
Lyft-40, as trained and under full AdaBN, and the direction check (readings fixed in T05 before any score). Reads the adabn_eval
logs and the direction JSON only.

R1, the direction: item 137's criterion on the pair W->L_40 (analysis/item146_direction.py): "denser" if one Waymo frame
reaches Lyft-40 in all 13 bins of 5 m from 5 to 70 m, else "sparser" with the parity depth N* and the cap N_cap; NOT READ
unless the run's procedure check and its validation (the six existing pairs) pass.
R2, per seed: a = as trained (`none`), b = AdaBN (`target`), d = b - a; gap g = O_L40 - a with the Lyft-40 oracle by seed
(31978 / 32128: 76.6002 (in-run on rtx8000) / 76.6579); share = mean d / mean g. Item 135's words, unchanged:
  helps            d >= 2 at both seeds
  recovers most    helps and share >= 0.5   (the paper session's R2: half the gap or more, at least 2 AP at every seed)
  hurts            d <= -2 at both seeds
  does not help    |mean d| < 2 and the seeds' d within 3 of each other
  provisional      anything else (per-seed values printed)
Checks, or the rows they cover are not read: 1. the three procedure checks within 0.05 of their logged values (O2 s666 on
nuScenes, 26.5782; O_L40 s667 on its own val, 76.6579; O_L40 s666 under AdaBN on Lyft-64, 66.6991); 2. every row has a Car
block with three equal difficulty columns, `target` rows log 1,000 TRAIN frames, `none` rows log no statistics.
R3 (the method minus the source-only detector under AdaBN) is read when the method rows exist.

    python3 analysis/item146_read.py <eval job id> [ROOT]     # writes ROOT/read_item146.{json,txt}; ROOT /home/koyama/data/item146
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import make_item146_configs as m146  # noqa: E402
from item42_collect import read_log  # noqa: E402

ROOT = Path('/home/koyama/data/item146')
SEEDS = (666, 667)
ORACLE = {666: 76.6002, 667: 76.6579}      # Lyft-40 oracle O_L40 31978 / 32128 on Lyft-40 val, epoch 30, in-run (T05 item 135)
TOL = 0.05


def outdir(tag, cfg, epoch):
    group, stem = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem
    return TOOLS.parent / 'output' / group / stem / tag / 'eval' / ('epoch_%d' % epoch) / tag


def wandb_ids(job):
    out = {}
    pat = re.compile(r'View run (i146[\w-]+?_s\d+_\d+) at: https://wandb\.ai/nagisa/st3d/runs/([a-z0-9]+)')
    for log in (TOOLS / 'logs').glob('output_%s_*.txt' % job):
        text = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text(errors='replace').replace('\r', '\n'))
        out.update({m.group(1): m.group(2) for m in pat.finditer(text)})
    return out


def word(d):
    if any(x is None for x in d):
        return 'not read (missing row)'
    mean = sum(d) / len(d)
    if all(x >= 2 for x in d):
        return 'helps'
    if all(x <= -2 for x in d):
        return 'hurts'
    if abs(mean) < 2 and abs(d[0] - d[1]) <= 3:
        return 'does not help'
    return 'provisional'


def row_ok(got, stats):
    if got is None or len(set(got['bev07_emh'])) != 1:
        return False
    if stats == 'target':
        return got['stats'] is not None and got['stats']['frames'] == '1000' and got['stats']['split'] == 'train'
    return got['stats'] is None


def r2(rows, checks_passed):
    tags = {(s, st): 'i146_%s_%s_s%d_%d' % (m146.NAME, st, s, m146.JOBS[i])
            for i, s in enumerate(SEEDS) for st in ('none', 'target')}
    blocked = [t for t in tags.values() if not rows[t]['ok']] + ([] if checks_passed else ['procedure checks'])
    a = [rows[tags[(s, 'none')]]['bev07'] for s in SEEDS]
    b = [rows[tags[(s, 'target')]]['bev07'] for s in SEEDS]
    d = [None if x is None or y is None else y - x for x, y in zip(a, b)]
    g = [None if x is None else ORACLE[s] - x for s, x in zip(SEEDS, a)]
    share = None if None in d or None in g else (sum(d) / 2) / (sum(g) / 2)
    w = word(d)
    if w == 'helps' and share is not None and share >= 0.5:
        w = 'recovers most of the loss (helps, share >= 0.5)'
    return dict(as_trained=a, adabn=b, d=d, gap=g, share=share, oracle=[ORACLE[s] for s in SEEDS],
                as_trained_3d=[rows[tags[(s, 'none')]]['d307'] for s in SEEDS],
                adabn_3d=[rows[tags[(s, 'target')]]['d307'] for s in SEEDS],
                word=w if not blocked else 'NOT READ: ' + ', '.join(blocked),
                wandb={'%d %s' % k: rows[t]['wandb'] for k, t in tags.items()})


def r1(root):
    p = Path(root) / 'direction' / 'item137_direction.json'
    if not p.exists():
        return dict(word='NOT READ: no direction output')
    res = json.load(open(p))
    name = next((k for k in res['pairs'] if k.startswith('W->L_40')), None)
    if name is None:
        return dict(word='NOT READ: no W->L_40 pair in the output')
    c = res['pairs'][name]
    pc = res['procedure_check']
    ok = bool(pc) and all(v.get('passed', False) for v in pc.values()) and res['validation'].get('passed', False)
    r = c['rows'][0]
    out = dict(pair=name, cls=c['cls'], N_star=c.get('N_star'), N_star20=c.get('N_star20'), N_cap=c.get('N_cap'),
               ratio_N1=r['ratio'], bins_ok=r['bins_ok'], min_ratio=r['min_ratio'],
               procedure_check=res['procedure_check'], validation=res['validation'])
    if not ok:
        out['word'] = 'NOT READ: procedure check or validation failed'
    elif c['cls'] == 'denser':
        out['word'] = 'denser: lattice thinning to Lyft-40\'s lattice, with the equal-density control'
    elif c['N_star'] is None:
        out['word'] = 'sparser, parity not reached within the accumulation grid: the depth goes to the user'
    else:
        out['word'] = 'sparser: accumulation at min(N*, N_cap) = %d' % min(c['N_star'], c['N_cap'])
    return out


def main(job, root=ROOT):
    root = Path(root)
    ids = wandb_ids(job)
    rows = {}
    for tag, cfg, tjob, epoch, stats in m146.rows():
        got = read_log((outdir(tag, cfg, epoch), 'log_adabn_*.txt', None))
        rows[tag] = dict(cfg=cfg, train_job=tjob, stats=stats, wandb=ids.get(tag), ok=row_ok(got, stats),
                         bev07=got['bev07'] if got else None, d307=got['d307'] if got else None,
                         emh=got['bev07_emh'] if got else None, stat_line=got['stats'] if got else None)
    checks = []
    for tag, _, _, _, stats, logged in m146.CHECKS:
        v = rows[tag]['bev07']
        checks.append(dict(tag=tag, value=v, logged=logged, passed=rows[tag]['ok'] and v is not None and abs(v - logged) <= TOL))
    passed = all(c['passed'] for c in checks)
    out = dict(eval_job=job, checks=checks, rows=rows, R1=r1(root), R2=r2(rows, passed))
    json.dump(out, open(root / 'read_item146.json', 'w'), indent=1, default=str)
    f = lambda v: '--' if v is None else '%.2f' % v  # noqa: E731
    R1, R2 = out['R1'], out['R2']
    lines = ['item 146 part 1, eval job %s: O2 (31624 / 31811, epoch 7) on Lyft-40 val, Car BEV AP_R40 IoU 0.7 (3D beside)' % job,
             '', 'checks:'] + ['  %s: %s (logged %.4f) -> %s' % (c['tag'], f(c['value']), c['logged'], c['passed']) for c in checks]
    lines += ['', 'R1, direction (%s): %s' % (R1.get('pair', 'W->L_40'), R1['word'])]
    if 'ratio_N1' in R1:
        lines.append('  N = 1 bins >= 1: %d / 13, minimum %.2f; N* %s, N*_20 %s, N_cap %s; ratios %s' % (
            R1['bins_ok'], R1['min_ratio'], R1['N_star'], R1['N_star20'], R1['N_cap'],
            ' '.join('%.2f' % x for x in R1['ratio_N1'])))
    lines += ['', 'R2, AdaBN on the source-only detector:',
              '  as trained %s / %s, AdaBN %s / %s, d %s / %s (mean %s)' % (
                  f(R2['as_trained'][0]), f(R2['as_trained'][1]), f(R2['adabn'][0]), f(R2['adabn'][1]), f(R2['d'][0]),
                  f(R2['d'][1]), f(None if None in R2['d'] else sum(R2['d']) / 2)),
              '  3D: as trained %s / %s, AdaBN %s / %s' % tuple(f(v) for v in R2['as_trained_3d'] + R2['adabn_3d']),
              '  oracle %s / %s, gap %s / %s, share %s' % (f(R2['oracle'][0]), f(R2['oracle'][1]), f(R2['gap'][0]),
                                                          f(R2['gap'][1]), f(R2['share'])),
              '  word: %s' % R2['word'], '  W&B: %s' % R2['wandb']]
    (root / 'read_item146.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    missing = [t for t, r in rows.items() if r['wandb'] is None]
    if missing:
        print('no W&B ID for %d rows: %s' % (len(missing), missing))
    return 0 if passed and not missing and not R2['word'].startswith('NOT READ') else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ROOT))
