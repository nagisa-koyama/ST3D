"""analysis/item145_read.py (experiments_md T05 §5 item 145): checks c0-c4 on synthetic runner outputs, and the readings."""
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item145_read as R  # noqa: E402

N_TRAIN = {'W': 31617, 'K': 3712, 'L40': 15498, 'L64': 9000, 'P64': 4880, 'PGT': 4880}


def log_text(t, row, stats, ckpt, workers='0', seed='1024', fixed=True, n=None, layers=(31, 4)):
    a = dict(cfg_file=R.CFG[(t, row)], ckpt=ckpt, stats=stats, stats_frames='1000', mix='1.0', workers=workers,
             layers='None', bev_mask='none', stats_point_crop='none', eval_seed=seed)
    s = ''.join('[2026-12-22 01:00:00,000  adabn_eval.py 150  INFO]  %-16s %s\n' % (k, v) for k, v in a.items())
    if stats == 'target':
        s += '[x INFO]  [adabn] statistics from 1000 of %d train frames of D (stride 3), eval-mode view, no labels\n' \
             % (n or N_TRAIN[t])
        for mod, k in zip(('backbone_3d', 'point_head'), layers):
            s += '[x INFO]  [adabn] BN gap %-14s layers=%3d mean_shift=0.061 |log sd ratio|=0.068 max=0.87\n' % (mod, k)
    if fixed:
        s += '[x INFO]  [adabn] eval draw fixed: numpy, random and torch seeded %s before the evaluation pass, workers %s\n' \
             % (seed, workers)
    return s


def default_ap(t, seed, row):
    """none = recorded; target = none - 1 for P and C1, - 0.5 for O and L (so each term rises by 0.5 under AdaBN)."""
    n = R.RECORDED[(t, seed)][row]
    return n, n - (1.0 if row in ('P', 'C1') else 0.5)


def build(root, ap=default_ap, logs=None, as_scored_shift=0.0, smoke='c0 PASS: none 67.4889 / 51.4413', skip=(),
          as_scored_shift_3d=0.0):
    root = Path(root)
    (root / 'smoke').mkdir(parents=True)
    (root / 'smoke' / 'summary.txt').write_text('# item 145 K seed 666\n' + ('# %s\n' % smoke if smoke else ''))
    json.dump({t: dict(c1={'pass': True}, c2={'pass': True}, n_train=N_TRAIN[t]) for t in R.ORDER},
              open(root / 'checks.json', 'w'))
    for t in R.ORDER:
        for seed in (666, 667):
            d = root / ('%s_s%d' % (t, seed))
            d.mkdir()
            summ, car = ['# item 145 %s seed %d' % (t, seed)], []
            for row in R.ROWS[t]:
                if (t, seed, row) in skip:
                    summ.append('# row %s (job x): SKIPPED: no checkpoint' % row)
                    continue
                j = R.JOBS[(t, seed)][row]
                ck = '/home/koyama/data/wandb/run-x-%s/files/ckpt/checkpoint_epoch_%d.pth' % (j, R.EPOCH[t])
                summ.append('# ckpt %s %d %s cfg %s' % (row, j, ck, R.CFG[(t, row)]))
                vals = ap(t, seed, row)
                for s, v in zip(('none', 'target'), vals):
                    lab = R.label(row, s, j)
                    logged = v if t not in R.RULE_A else v + 10       # rule A differs from as-scored on PandaSet
                    summ.append('%s %.4f %.4f 40.0 30.0 0 w%s %s' % (lab, logged, logged - 15, j,
                                                                       '1000_of_N_train' if s == 'target' else 'no_reestimation'))
                    text = (logs or {}).get((t, seed, row, s)) or log_text(t, row, s, ck)
                    (d / (lab + '.log')).write_text(text)
                    car.append('%-50s %6.2f / %6.2f  %6.2f / %6.2f' % (lab, logged + as_scored_shift,
                                                                       logged - 15 + as_scored_shift_3d, v, v - 15))
            (d / 'summary.txt').write_text('\n'.join(summ) + '\n')
            if t in R.RULE_A:
                (d / 'protocols_Car_1.txt').write_text('Pandar64 header\n' + '\n'.join(car) + '\n')
    return root


def test_words():
    assert R.word118([4.5, 3.0]) == 'above, provisional'      # mean 3.75
    assert R.word118([5.0, 3.0]) == 'above'                    # mean 4.0: no longer provisional
    assert R.word118([9.0, 4.5]) == 'above, sign only'
    assert R.word118([1.0, 2.5]) == 'within 2 AP'
    assert R.word118([-5.0, -6.0]) == 'below'
    assert R.word118([6.0, -1.0]) == 'not interpreted'
    assert R.word99([-3.0, -2.5]) == 'AdaBN lowers the term'
    assert R.word99([-5.0, 0.5]) == 'within resolution'
    assert R.word99([2.5, 2.0]) == 'AdaBN raises the term'


def test_end_to_end_passes(tmp_path):
    root = build(tmp_path)
    assert R.report(root) == 0
    res = json.load(open(root / 'item145_read.json'))
    w = res['targets']['W']['terms']
    e = w['lattice']['per_seed']['666']
    assert e['d_N'] == pytest.approx(58.59 - 49.87) and e['D'] == pytest.approx(0.5)
    assert w['lattice']['R2'] == 'within resolution' and w['lattice']['R1'].startswith('above')
    assert 'lattice' not in res['targets']['L64']['terms'] and 'density' in res['targets']['L64']['terms']
    # PandaSet values are rule A, not the as-scored AP
    pgt = res['targets']['PGT']['rows']['666']['O']['none']
    assert pgt['bev'] == pytest.approx(82.15) and pgt['as_scored'][0] == pytest.approx(92.15)


def test_adabn_that_removes_the_term_is_lowers(tmp_path):
    def ap(t, seed, row):
        n = R.RECORDED[(t, seed)][row]
        return n, (n if row in ('P', 'C1') else n - 6.0)   # L and O drop 6 under AdaBN: each term falls by 6
    root = build(tmp_path, ap=ap)
    assert R.report(root) == 0
    r = json.load(open(root / 'item145_read.json'))['targets']['P64']['terms']['lattice']
    assert r['R2'] == 'AdaBN lowers the term'
    assert r['per_seed']['666']['share'] == pytest.approx(6.0 / (74.58 - 60.24))


@pytest.mark.parametrize('bad,needle', [
    (dict(workers='4'), 'workers 4'),
    (dict(fixed=False), 'no fixed-draw line'),
    (dict(seed='7'), 'eval_seed 7'),
    (dict(n=3000), 'statistics line'),
    (dict(layers=(30, 4)), '34 BN layers'),
])
def test_c3_catches_a_bad_target_log(tmp_path, bad, needle):
    ck = '/home/koyama/data/wandb/run-x-%s/files/ckpt/checkpoint_epoch_152.pth' % 38538
    logs = {('K', 666, 'P', 'target'): log_text('K', 'P', 'target', ck, **bad)}
    root = build(tmp_path, logs=logs)
    assert R.report(root) == 1
    res = json.load(open(root / 'item145_read.json'))
    assert any(needle in p for p in res['problems']['K s666 P'])
    assert res['targets']['K']['terms']['lattice']['R1'].startswith('not read')
    assert res['targets']['K']['terms']['density']['R1'] != ''            # the density term is still read


def test_c3_none_must_not_reestimate(tmp_path):
    ck = '/home/koyama/data/wandb/run-x-%s/files/ckpt/checkpoint_epoch_7.pth' % 38380
    text = log_text('W', 'O', 'none', ck) + '[x INFO]  [adabn] BN gap backbone_3d    layers= 31 mean_shift=0.1\n'
    root = build(tmp_path, logs={('W', 666, 'O', 'none'): text})
    assert R.report(root) == 1
    assert any('re-estimated' in p for p in json.load(open(root / 'item145_read.json'))['problems']['W s666 O'])


def test_c3_wrong_config_and_checkpoint(tmp_path):
    ck_wrong = '/home/koyama/data/wandb/run-x-y/files/ckpt/checkpoint_epoch_29.pth'
    logs = {('L40', 667, 'C1', 'none'): log_text('L40', 'O', 'none', ck_wrong)}
    root = build(tmp_path, logs=logs)
    assert R.report(root) == 1
    p = json.load(open(root / 'item145_read.json'))['problems']['L40 s667 C1']
    assert any(x.startswith('C1_none_39789: cfg_file') for x in p) and any('ckpt' in x for x in p)


def test_c4_none_far_from_the_record(tmp_path):
    def ap(t, seed, row):
        n, g = default_ap(t, seed, row)
        return (n + 1.6, g) if (t, seed, row) == ('L64', 667, 'O') else (n, g)
    root = build(tmp_path, ap=ap)
    assert R.report(root) == 1
    res = json.load(open(root / 'item145_read.json'))
    assert any(p.startswith('c4:') for p in res['problems']['L64 s667 O'])
    assert res['targets']['L64']['terms']['density']['R1'].startswith('not read')


def test_c4_within_tolerance_passes(tmp_path):
    def ap(t, seed, row):
        n, g = default_ap(t, seed, row)
        return (n + 1.4, g) if (t, seed, row) == ('K', 666, 'P') else (n, g)
    assert R.report(build(tmp_path, ap=ap)) == 0


def test_collapse_gives_no_word(tmp_path):
    def ap(t, seed, row):
        n, g = default_ap(t, seed, row)
        return (n, 0.4 * n) if (t, row) == ('K', 'O') else (n, g)
    root = build(tmp_path, ap=ap)
    assert R.report(root) == 0                       # a collapse is a reading, not a failed check
    res = json.load(open(root / 'item145_read.json'))
    d = res['targets']['K']['terms']['density']
    assert d['R1'].startswith('not read') and 'collapses O' in d['R1']
    assert d['per_seed']['666']['share'] is None
    assert res['targets']['K']['terms']['lattice']['R1'] != d['R1']
    assert 'COLLAPSES' in (Path(root) / 'item145_read.txt').read_text()


def test_rule_a_as_scored_must_match_the_log(tmp_path):
    root = build(tmp_path, as_scored_shift=0.05)
    assert R.report(root) == 1
    assert any('as-scored' in p for p in json.load(open(root / 'item145_read.json'))['problems']['PGT s666 O'])


def test_missing_smoke_or_skipped_row(tmp_path):
    root = build(tmp_path, smoke=None, skip={('P64', 667, 'L')})
    assert R.report(root) == 1
    res = json.load(open(root / 'item145_read.json'))
    assert 'c0' in res['problems'] and 'P64 s667 L' in res['problems']
    assert res['targets']['P64']['terms']['lattice']['R1'].startswith('not read')
    assert not res['targets']['P64']['terms']['density']['R1'].startswith('not read')


def test_tables_cover_every_row():
    for t in R.ORDER:
        for seed in (666, 667):
            assert set(R.JOBS[(t, seed)]) == set(R.ROWS[t]) == set(R.RECORDED[(t, seed)])
        for r in R.ROWS[t]:
            assert (t, r) in R.CFG
    jobs = [j for v in R.JOBS.values() for j in v.values()]
    assert len(jobs) == len(set(jobs)) == 44


def test_rule_a_as_scored_within_the_cpu_kernel_gap(tmp_path):
    """Reader run 41709 refused 8 PandaSet scorings at 0.01-0.06 (BEV 0.02 once) under a 0.01 tolerance: a two-decimal
    rounding step plus the CPU rotated-IoU kernel's documented gap. Those pass now; a larger gap still fails."""
    assert R.report(build(tmp_path / 'a', as_scored_shift=0.02, as_scored_shift_3d=0.06)) == 0
    assert R.report(build(tmp_path / 'b', as_scored_shift_3d=0.15)) == 1
    assert R.as_scored_ok((26.96, 20.98), dict(bev=26.96, d3=20.97))      # 41709's L_target_38611
    assert R.as_scored_ok((25.31, 21.17), dict(bev=25.31, d3=21.11))      # O_target_38488, the largest
    assert R.as_scored_ok((21.69, 15.96), dict(bev=21.67, d3=15.96))      # P_none_38581, the BEV one
    assert not R.as_scored_ok((21.75, 15.96), dict(bev=21.67, d3=15.96))
