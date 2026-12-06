"""Item 99, D3 follow-up (experiments_md 20261003_05 §5 item 99; the paper session's request of 2026-12-07 ~04:50 JST):
item 82's frame bootstrap of the Waymo AdaBN density term on RS, RS_A - C1_A, in place of O_A - C1_A (O2-based). ANALYSIS:
target labels score only. CPU only, from stored result.pkl. In the container, from ST3D/tools:

    python3 analysis/item99_rs_adabn_bootstrap.py rows [OUTDIR]
    python3 analysis/item99_rs_adabn_bootstrap.py read [OUTDIR]

`rows` runs item 82's own `cmd_rows` (capture, FrameSteps, gates, draws B = 1000, seed 20261202) on seven Waymo rows, all
captured in one run so that item 82's frame-list check covers every one of them:
- A:RS 666 / 667: 38526's RS under AdaBN (31618, 31951, epoch 7);
- A:C1 666 / 667 and A:O 666 / 667: item 42a's AdaBN scorings (32386's result.pkl), recaptured; their draws must equal item
  82's stored rows exactly (the procedure check);
- A:Ochk 666: 38526's re-scoring of O2 31624 (beside).
`read` prints RS_A - C1_A per seed and for the two-seed mean (frame and sequence intervals, as item 82's cells), and
O_A - C1_A recomputed from the recaptured rows beside item 82's stored cell. It gives or changes no word.
"""
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (str(TOOLS), str(TOOLS / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import item82_bootstrap as b  # noqa: E402  (imports _init_path)

OUT = '/home/koyama/data/item99/rs_adabn_boot'
OUT82 = '/home/koyama/data/item82/out'
RES = '/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-sourceonly-waymo2waymo/%s/eval/epoch_7/%s/result.pkl'
# (key, seed, eval tag, recorded Car BEV @0.7 from the scoring job's log, job)
ROWS = [
    ('RS', 666, 'i99_W_RS_s666_31618', 65.8611, 38526),
    ('RS', 667, 'i99_W_RS_s667_31951', 65.6780, 38526),
    ('C1', 666, 'i42a_W_C1_s666_27850', 62.3301, 32386),
    ('C1', 667, 'i42a_W_C1_s667_28278', 62.1541, 32386),
    ('O', 666, 'i42a_W_O_s666_31624', 65.7583, 32386),
    ('O', 667, 'i42a_W_O_s667_31811', 65.8499, 32386),
    ('Ochk', 666, 'i99_W_O_s666_check_31624', 65.7566, 38526),
]
CELLS = [
    ('rest', 'AdaBN density RS - C1', ['Waymo'], 'A:RS', 'A:C1'),
    ('rest', 'AdaBN density O - C1', ['Waymo'], 'A:O', 'A:C1'),
    ('rest', 'AdaBN check Ochk - C1', ['Waymo'], 'A:Ochk', 'A:C1'),
]
REPRODUCED = [('Waymo', 'A:C1', 666), ('Waymo', 'A:C1', 667), ('Waymo', 'A:O', 666), ('Waymo', 'A:O', 667)]


def manifest():
    return dict(entries=[dict(target='Waymo', key=k, group='adabn', seed=s, row='%s_%s' % (k, tag), job=job,
                              result_pkl=RES % (tag, tag), recorded_car_bev=rec) for k, s, tag, rec, job in ROWS])


def same_draws(outdir, out82, keys=REPRODUCED):
    """{key: True/False/None}: a recaptured row's full value and its 1,000 frame and sequence draws equal item 82's."""
    res = {}
    for k in keys:
        a, r = b.load_row(outdir, k), b.load_row(out82, k)
        if a is None or r is None or 'ap_f' not in a or 'ap_f' not in r:
            res['%s|%s|%d' % k] = None
            continue
        res['%s|%s|%d' % k] = bool(a['meta']['full'] == r['meta']['full'] and np.array_equal(a['ap_f'], r['ap_f'])
                                   and np.array_equal(a['ap_s'], r['ap_s']))
    return res


def cmd_rows(outdir):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    m = Path(outdir) / 'manifest.json'
    m.write_text(json.dumps(manifest(), indent=1))
    b.CELLS = CELLS   # needed() reads the module's cell list: only these rows are scored
    return b.cmd_rows(outdir, [str(m)], item73=False, only='Waymo')


def cmd_read(outdir, out82=OUT82):
    b.CELLS = CELLS
    lines, res = [], {}
    rep = same_draws(outdir, out82)
    res['reproduces_item82'] = rep
    lines.append('item 99: item 82\'s bootstrap on Waymo under AdaBN, Car BEV AP_R40 @0.7, B = %d, seed %d; 95%% '
                 'percentile intervals' % (b.B, b.SEED))
    lines.append('recaptured rows equal item 82\'s (full value and every draw): %s' % rep)
    for _, label, _, a, bb in CELLS:
        c = b.cell(outdir, 'Waymo', a, bb)
        res[label] = c
        per = ', '.join('s%d %+.4f' % (s, v) for s, v in sorted(c['per'].items()))
        fr = ', '.join('s%d %s' % (s, b.fmt_iv(v)) for s, v in sorted(c['frame'].items()))
        sq = ', '.join('s%d %s' % (s, b.fmt_iv(v)) for s, v in sorted(c['seq'].items()))
        lines.append('%s: %s | frame %s | sequence %s' % (label, per, fr, sq))
        if 'mean' in c:
            lines.append('  two-seed mean %+.4f, frame %s, sequence %s' % (
                c['mean'], b.fmt_iv(c['mean_frame']), b.fmt_iv(c['mean_seq']) if 'mean_seq' in c else '-'))
        for n in c['notes']:
            lines.append('  note: %s' % n)
    stored = [x for x in json.load(open(Path(out82) / 'item82_cells.json'))
              if x.get('label') == 'AdaBN density O - C1' and x.get('target') == 'Waymo']
    if stored:
        s = stored[0]
        lines.append('item 82 stored O - C1: mean %+.4f, frame %s, sequence %s' % (
            s['mean'], b.fmt_iv(tuple(s['mean_frame'])), b.fmt_iv(tuple(s['mean_seq']))))
        res['item82_stored_O_C1'] = s
    txt = '\n'.join(lines)
    print(txt)
    (Path(outdir) / 'item99_rs_adabn_boot.txt').write_text(txt + '\n')
    (Path(outdir) / 'item99_rs_adabn_boot.json').write_text(json.dumps(res, indent=1, default=float))
    return 0 if all(v is True for v in rep.values()) else 1


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ''
    outdir = argv[2] if len(argv) > 2 else OUT
    if cmd == 'rows':
        return cmd_rows(outdir)
    if cmd == 'read':
        return cmd_read(outdir)
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
