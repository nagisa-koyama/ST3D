"""Item 99 parts (b) and (c) (experiments_md 20261003_05 §5 item 99; the paper session's request 2026-12-05): Table S1's
factor-swap terms at IoU 0.5 beside IoU 0.7. ANALYSIS: target labels score only; nothing is selected. CPU only, from the
predictions item 82 already scored (its rows: the same result.pkl, the same captured annos, the same protocol).

    python analysis/iou05_table_s1.py rows OUTDIR [--only TARGET] [--item82 DIR[,DIR]]
    python analysis/iou05_table_s1.py read OUTDIR

`rows`: for every row item 82 read ('ok' in its own file), recapture the evaluated annos with item 82's functions and
compute Car AP_R40 with the official evaluator at IoU 0.7 and at IoU 0.5 (BEV and 3D; the moderate column, which equals
the others outside KITTI). Gate: BEV at IoU 0.7 must equal item 82's stored full-set value within 1e-6; a row that fails is
not read.
`read`: for every cell of item 82 (Table S1's terms, as trained and under AdaBN), the per-seed terms at both IoUs, Table
S1's word on the seed-666 / 667 terms at each (two seeds: |mean| >= 2 with one sign; 'sign only' if the seeds differ by
more than 3), and whether the word at IoU 0.5 equals the one at IoU 0.7. A seed-668 row (item 82's out668) is printed
beside and does not enter the word, as in Table S1.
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

ITEM82 = '/home/koyama/data/item82/out,/home/koyama/data/item82/out668'
METRICS = {'bev': 1, '3d': 2}
IOUS = (0.7, 0.5)


def ap(g, d, official, metric, overlap):
    """Official eval_class + get_mAP_R40 for Car at one IoU threshold (item 82's official_ap, with the overlap free)."""
    mo = np.full((1, 3, b.CAR + 1), overlap)
    ret = official.eval_class(g, d, [b.CAR], [b.DIFFICULTY], metric, mo, num_parts=len(g))
    return float(official.get_mAP_R40(ret['precision'])[0, 0, 0])


def source_rows(dirs):
    """{(target, key, seed): (npz path, meta)} of item 82's rows with status 'ok'; the first directory wins."""
    out = {}
    for d in dirs:
        for f in sorted((Path(d) / 'rows').glob('*.npz')):
            meta = json.loads(str(np.load(f)['meta']))
            k = (meta['target'], meta['key'], int(meta['seed']))
            if meta.get('status') == 'ok' and k not in out:
                out[k] = (str(f), meta)
    return out


def out_file(outdir, k):
    return Path(outdir) / 'rows' / ('%s__%s__%d.json' % (k[0], k[1].replace(':', '_'), k[2]))


def cmd_rows(outdir, dirs, only=None):
    from kitti_eval_cpu import load_official_eval
    official = load_official_eval()
    (Path(outdir) / 'rows').mkdir(parents=True, exist_ok=True)
    rows = source_rows(dirs)
    todo = sorted(k for k in rows if only is None or k[0] == only)
    todo.sort(key=lambda k: (k[0], rows[k][1].get('how') or '', k[1], k[2]))   # rows of one config share a dataset
    cache, bad = {}, 0
    for k in todo:
        f = out_file(outdir, k)
        if f.exists() and json.loads(f.read_text()).get('status') == 'ok':
            continue
        meta = rows[k][1]
        res = dict(target=k[0], key=k[1], seed=k[2], row=meta.get('row'), result_pkl=meta.get('result_pkl'),
                   item82_full=meta['full'], recorded=meta.get('recorded'), source=meta.get('source'))
        try:
            e = dict(target=k[0], result_pkl=meta['result_pkl'])
            if k[0] in b.RULE_A:
                g, d, _, _, how = b.capture_rule_a_row(e, cache, official)
            else:
                e['eval_cfg'] = meta['how']
                g, d, _, _, how = b.capture_dataset_row(e, cache)
            res['how'] = how
            for m, metric in METRICS.items():
                for iou in IOUS:
                    res['%s_%g' % (m, iou)] = ap(g, d, official, metric, iou)
            ok = abs(res['bev_0.7'] - meta['full']) <= 1e-6
            res['status'] = 'ok' if ok else 'GATE FAILED: BEV@0.7 %.6f vs item 82 %.6f' % (res['bev_0.7'], meta['full'])
        except Exception as exc:  # noqa: BLE001  (listed, not fatal)
            res['status'] = 'ERROR %s: %s' % (type(exc).__name__, exc)
        bad += res['status'] != 'ok'
        f.write_text(json.dumps(res, indent=1))
        print('%-9s %-6s s%d %s %s' % (k[0], k[1], k[2], ' '.join(
            '%s %.2f' % (x, res[x]) for x in ('bev_0.7', 'bev_0.5', '3d_0.7', '3d_0.5') if x in res), res['status']),
            flush=True)
    return 1 if bad else 0


def load(outdir):
    out = {}
    for f in sorted((Path(outdir) / 'rows').glob('*.json')):
        r = json.loads(f.read_text())
        if r.get('status') == 'ok':
            out[(r['target'], r['key'], int(r['seed']))] = r
    return out


def cell(rows, t, a, bk, seeds=(666, 667, 668)):
    """Per seed, the term at each metric and IoU (A - B), for seeds where both rows were read."""
    per = {}
    for s in seeds:
        A, B_ = rows.get((t, a, s)), rows.get((t, bk, s))
        if A is not None and B_ is not None:
            per[s] = {x: A[x] - B_[x] for x in ('bev_0.7', 'bev_0.5', '3d_0.7', '3d_0.5')}
    return per


def word(per, x, seeds=(666, 667)):
    return b.table_word({s: per[s][x] for s in seeds if s in per}) if all(s in per for s in seeds) else 'not read'


def cmd_read(outdir):
    rows = load(outdir)
    L = ['item 99 (b, c): Table S1 terms at IoU 0.7 and 0.5, Car AP_R40 (BEV / 3D), item 82\'s rows; word = Table S1\'s '
         'rule on seeds 666 / 667 (BEV); s668 beside', '']
    res = []
    for order, label, targets, a, bk in b.CELLS:
        for t in targets:
            per = cell(rows, t, a, bk)
            if not per:
                continue
            w7, w5 = word(per, 'bev_0.7'), word(per, 'bev_0.5')
            w3_7, w3_5 = word(per, '3d_0.7'), word(per, '3d_0.5')
            dropped = (label, t) in b.DROPPED
            same = 'holds' if w7 == w5 else 'CHANGES'
            m = {x: np.mean([per[s][x] for s in (666, 667) if s in per]) for x in ('bev_0.7', 'bev_0.5', '3d_0.7', '3d_0.5')}
            L.append('[%s] %s | %s%s | BEV word 0.7 %s -> 0.5 %s: %s | 3D word 0.7 %s -> 0.5 %s' % (
                order, label, t, ' (dropped by the matched cut)' if dropped else '', w7, w5, same, w3_7, w3_5))
            L.append('    ' + '; '.join('s%d BEV %+.2f -> %+.2f, 3D %+.2f -> %+.2f' % (
                s, v['bev_0.7'], v['bev_0.5'], v['3d_0.7'], v['3d_0.5']) for s, v in sorted(per.items())))
            L.append('    mean (666 / 667) BEV %+.2f -> %+.2f, 3D %+.2f -> %+.2f' % (
                m['bev_0.7'], m['bev_0.5'], m['3d_0.7'], m['3d_0.5']))
            res.append(dict(order=order, label=label, target=t, dropped=dropped, word_bev_07=w7, word_bev_05=w5,
                            word_3d_07=w3_7, word_3d_05=w3_5, holds=w7 == w5, mean=m,
                            per={str(s): v for s, v in per.items()}))
    ch = [r for r in res if not r['holds'] and not r['dropped']]
    L += ['', 'BEV words that change at IoU 0.5 (cells not dropped): %d of %d' % (
        len(ch), sum(not r['dropped'] for r in res))] + ['    %s | %s: %s -> %s' % (
            r['label'], r['target'], r['word_bev_07'], r['word_bev_05']) for r in ch]
    text = '\n'.join(L) + '\n'
    (Path(outdir) / 'iou05_table_s1.txt').write_text(text)
    (Path(outdir) / 'iou05_table_s1.json').write_text(json.dumps(res, indent=1))
    print(text, end='')
    return 0


def main(argv):
    if len(argv) >= 3 and argv[1] == 'rows':
        a = argv[3:]
        only = a[a.index('--only') + 1] if '--only' in a else None
        dirs = (a[a.index('--item82') + 1] if '--item82' in a else ITEM82).split(',')
        return cmd_rows(argv[2], dirs, only)
    if len(argv) == 3 and argv[1] == 'read':
        return cmd_read(argv[2])
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
