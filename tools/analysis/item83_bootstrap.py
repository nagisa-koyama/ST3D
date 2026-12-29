"""Item 83's frame bootstrap (experiments_md 20261003_05 §5 item 83, design fixed 2026-12-02 before any number: "Descriptive,
CPU, after the rows: item 82's frame bootstrap (B = 1000) for each LN term and for t_BN - t_LN, paired by seed. It adds no
word."). ANALYSIS: target labels score only. CPU only, from stored result.pkl. In the container, from ST3D/tools:

    python analysis/item83_bootstrap.py rows OUTDIR      # the 16 LN rows (KITTI, Pandar64) into OUTDIR/rows
    python analysis/item83_bootstrap.py read OUTDIR [ITEM82_OUTDIR]

`rows` scores each LN row with item 82's machinery (`item82_bootstrap`: the same capture, FrameSteps, gates and draws) and
checks that its evaluation frames are the frames of item 82's BN rows of the same target (frame keys of BN O s666,
recaptured). `read` prints, per target and term (lattice L - P, density O - C1), Car BEV AP_R40 at IoU 0.7:
- the LN term per seed with its frame interval (and sequence interval where the target has sequences), and the two-seed
  mean's interval;
- t_BN - t_LN (BN as trained, item 82's rows), paired by seed and by draw: every row of a target shares the draws, which
  depend only on the evaluation set (`item82_bootstrap.frame_weights`);
- beside, not in the design: t_A - t_LN (BN under AdaBN, item 82's 'A:' rows).
Nothing here gives or changes a word.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (str(TOOLS), str(TOOLS / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import item82_bootstrap as b  # noqa: E402  (imports _init_path)

ITEM82_OUT = '/home/koyama/data/item82/out'
DATA = '/home/koyama/data/item83'
OUT = TOOLS.parent / 'output/da-ieee-access-analysis/item83'
TARGETS = ('KITTI', 'Pandar64')
KEYS = ('O', 'P', 'L', 'C1')
SEEDS = (666, 667)
TERMS = [('lattice L - P', 'L', 'P'), ('density O - C1', 'O', 'C1')]


def entries(data=DATA, out=OUT):
    """{(target, 'LN:<key>', seed): entry} from item 83's successors' outputs (recorded value: their reading)."""
    E = {}
    pandar_rows = {r[0]: r[1] for r in json.load(open(Path(data) / 'pandar64' / 'rows.json'))}
    for t, sub in (('KITTI', 'kitti'), ('Pandar64', 'pandar64')):
        rec = json.load(open(Path(data) / sub / 'item83_readings.json'))['rows']
        for k in KEYS:
            for s in SEEDS:
                lab = '%s_s%d' % (k, s)
                if t == 'KITTI':
                    pkl = out / ('centerpoint-item83-kitti-%s-ln' % k.lower()) / '20261202_item83/eval/epoch_152/val' / (
                        'i83_kitti_%s' % lab) / 'result.pkl'
                else:
                    pkl = pandar_rows[lab]
                E[(t, 'LN:' + k, s)] = dict(target=t, key='LN:' + k, seed=s, row=lab, result_pkl=str(pkl),
                                            recorded_car_bev=rec[lab]['bev'])
    return E


def row_file(outdir, k):
    return b.row_file(outdir, k)


def keys_hash(fkeys):
    return hashlib.sha1('\n'.join(map(str, fkeys)).encode()).hexdigest()


def capture(e, cache, official):
    if e['target'] in b.RULE_A:
        return b.capture_rule_a_row(e, cache, official)
    return b.capture_dataset_row(e, cache)


def cmd_rows(outdir, item82_out=ITEM82_OUT):
    from kitti_eval_cpu import load_official_eval
    official = load_official_eval()
    (Path(outdir) / 'rows').mkdir(parents=True, exist_ok=True)
    cache, ref, status = {}, {}, {}
    for t in TARGETS:   # the BN rows' frames: recapture item 82's BN O s666 of the target
        meta = json.loads(str(np.load(b.row_file(item82_out, (t, 'O', 666)))['meta']))
        e = dict(target=t, result_pkl=meta['result_pkl'])
        if t not in b.RULE_A:
            e['eval_cfg'] = meta['how']
        g, _, fkeys, _, _ = capture(e, cache, official)
        ref[t] = (keys_hash(fkeys), len(g), meta['n_frames'])
        print('%-9s BN O s666 (item 82): %d frames, keys %s' % (t, len(g), ref[t][0][:12]), flush=True)
        assert len(g) == meta['n_frames'], (t, len(g), meta['n_frames'])
    for k, e in sorted(entries().items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        meta = dict(target=k[0], key=k[1], seed=k[2], row=e['row'], result_pkl=e['result_pkl'],
                    recorded=e['recorded_car_bev'], source='item83')
        f = row_file(outdir, k)
        try:
            g, d, fkeys, seq, how = capture(e, cache, official)
            fs = b.FrameSteps(g, d, official)
            full = fs.ap()
            off = b.official_ap(g, d, official)
            meta.update(how=how, full=full, official=off, n_frames=fs.n, n_gt=int(fs.n_valid.sum()))
            meta['status'], meta['flag'] = b.gate_status(full, off, meta['recorded'])
            if meta['status'] == 'ok' and keys_hash(fkeys) != ref[k[0]][0]:
                meta['status'] = 'frame list differs from item 82\'s BN O s666 of %s' % k[0]
            if meta['status'] == 'ok':
                ws = b.sequence_weights(seq)
                ap_f = np.array([fs.ap(w) for w in b.frame_weights(fs.n)])
                ap_s = np.array([fs.ap(w) for w in ws]) if ws is not None else np.zeros(0)
                meta['n_seq'] = len(set(seq)) if seq is not None else None
                np.savez(f, ap_f=ap_f, ap_s=ap_s, meta=json.dumps(meta))
            else:
                np.savez(f, ap_f=np.zeros(0), ap_s=np.zeros(0), meta=json.dumps(meta))
        except Exception as exc:  # noqa: BLE001  (listed, not fatal)
            meta['status'] = 'ERROR %s: %s' % (type(exc).__name__, exc)
            np.savez(f, ap_f=np.zeros(0), ap_s=np.zeros(0), meta=json.dumps(meta))
        status['%s|%s|%d' % k] = meta['status']
        print('%-9s %-6s s%d %s %s%s' % (k[0], k[1], k[2], ('%.2f' % meta['full']) if 'full' in meta else '-',
                                         meta['status'], ' (flag %+.4f)' % meta['flag'] if meta.get('flag') else ''),
              flush=True)
    (Path(outdir) / 'rows_status.json').write_text(json.dumps(status, indent=1))
    return 0 if all(v == 'ok' for v in status.values()) else 1


def _row(outdir, k):
    r = b.load_row(outdir, k)
    if r is None or 'ap_f' not in r:
        return None
    return r


def term(rows, a, bk, seeds=SEEDS):
    """rows: {(key, seed): row}. Per seed the full-set term and its draws (frame, sequence); None if a row is missing."""
    out = {}
    for s in seeds:
        A, B_ = rows.get((a, s)), rows.get((bk, s))
        if A is None or B_ is None:
            return None
        out[s] = dict(full=A['meta']['full'] - B_['meta']['full'], f=A['ap_f'] - B_['ap_f'],
                      s=(A['ap_s'] - B_['ap_s']) if len(A['ap_s']) and len(B_['ap_s']) else None)
    return out


def diff(t1, t2):
    """t1 - t2 per seed, draw by draw (the draws are shared, so index i is the same resample in both)."""
    out = {}
    for s in t1:
        assert len(t1[s]['f']) == len(t2[s]['f'])
        out[s] = dict(full=t1[s]['full'] - t2[s]['full'], f=t1[s]['f'] - t2[s]['f'],
                      s=(t1[s]['s'] - t2[s]['s']) if t1[s]['s'] is not None and t2[s]['s'] is not None else None)
    return out


def summary(t):
    res = dict(per={str(s): v['full'] for s, v in t.items()}, frame={str(s): b.interval(v['f']) for s, v in t.items()},
               mean=sum(v['full'] for v in t.values()) / len(t),
               mean_frame=b.interval(sum(v['f'] for v in t.values()) / len(t)))
    if all(v['s'] is not None for v in t.values()):
        res['seq'] = {str(s): b.interval(v['s']) for s, v in t.items()}
        res['mean_seq'] = b.interval(sum(v['s'] for v in t.values()) / len(t))
    return res


def _fmt(label, r):
    parts = []
    for s in r['per']:
        p = 's%s %+.2f frame %s' % (s, r['per'][s], b.fmt_iv(r['frame'][s]))
        if 'seq' in r:
            p += ' | seq %s' % b.fmt_iv(r['seq'][s])
        parts.append(p)
    fz, ft = b.words(*r['mean_frame'])
    p = 'mean %+.2f frame %s %s, %s' % (r['mean'], b.fmt_iv(r['mean_frame']), fz, ft)
    if 'mean_seq' in r:
        sz, st = b.words(*r['mean_seq'])
        p += ' | seq %s %s, %s' % (b.fmt_iv(r['mean_seq']), sz, st)
    return ['  %s' % label] + ['      ' + x for x in parts + [p]]


def cmd_read(outdir, item82_out=ITEM82_OUT):
    L = ['item 83: frame bootstrap of the LN terms and of t_BN - t_LN (item 82\'s method; B = %d, seed %d; 95%% '
         'percentile intervals; Car BEV AP_R40 @0.7). Descriptive: no word.' % (b.B, b.SEED)]
    res, problems, notes = [], [], []   # notes: item 82's flags (CPU vs recorded > 0.01, inside the 0.10 gate); not problems
    for t in TARGETS:
        rows = {}
        for k in KEYS:
            for s in SEEDS:
                for pre, src in (('LN:', outdir), ('', item82_out), ('A:', item82_out)):
                    r = _row(src, (t, pre + k, s))
                    if r is None:
                        problems.append('%s %s%s s%d not read' % (t, pre, k, s))
                    else:
                        rows[(pre + k, s)] = r
                        if r['meta'].get('flag'):
                            notes.append('flag: %s %s%s s%d CPU %.2f vs recorded %s' % (
                                t, pre, k, s, r['meta']['full'], r['meta']['recorded']))
        n = {r['meta']['n_frames'] for r in rows.values()}
        if len(n) != 1:
            problems.append('%s: rows on different frame counts %s' % (t, sorted(n)))
            continue
        L += ['', '== %s (%d frames)' % (t, n.pop())]
        for label, a, bk in TERMS:
            ln, bn, ad = term(rows, 'LN:' + a, 'LN:' + bk), term(rows, a, bk), term(rows, 'A:' + a, 'A:' + bk)
            if ln is None or bn is None or ad is None:
                problems.append('%s %s: a row is missing' % (t, label))
                continue
            block = dict(target=t, term=label, LN=summary(ln), BN=summary(bn), AdaBN=summary(ad),
                         BN_minus_LN=summary(diff(bn, ln)), AdaBN_minus_LN=summary(diff(ad, ln)))
            res.append(block)
            L += ['%s' % label]
            L += _fmt('t_LN', block['LN'])
            L += _fmt('t_BN - t_LN (declared)', block['BN_minus_LN'])
            L += _fmt('t_A - t_LN (beside, not in the design)', block['AdaBN_minus_LN'])
            L += ['  for reference: t_BN mean %+.2f, t_A mean %+.2f (item 82 rows, full set)' % (
                block['BN']['mean'], block['AdaBN']['mean'])]
    if notes:
        L += ['', 'notes (item 82\'s flag: read, CPU value more than 0.01 from the recorded one):'] + ['    ' + p for p in notes]
    if problems:
        L += ['', 'problems:'] + ['    ' + p for p in problems]
    text = '\n'.join(L) + '\n'
    (Path(outdir) / 'item83_bootstrap.txt').write_text(text)
    (Path(outdir) / 'item83_bootstrap.json').write_text(json.dumps(dict(blocks=res, problems=problems, notes=notes), indent=1))
    print(text, end='')
    return 1 if problems else 0


def main(argv):
    if len(argv) >= 3 and argv[1] == 'rows':
        return cmd_rows(argv[2], *argv[3:4])
    if len(argv) >= 3 and argv[1] == 'read':
        return cmd_read(argv[2], *argv[3:4])
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
