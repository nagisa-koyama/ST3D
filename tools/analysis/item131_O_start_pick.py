"""Item 131 (O): pick the self-training start from the (O) start row's in-run scorings on KITTI val.

ANALYSIS (experiments_md T05 item 131 (O)). The release takes the best epoch on KITTI val as the start of
self-training (its GETTING_STARTED.md:154), so target labels choose it; nothing here is a method value.

    pick --log LOG --epochs N --out_dir DIR
        parse every Car AP_R40 block of the training log (one in-run scoring per epoch; if an epoch was scored
        twice, the later scoring counts); refuse unless epochs 1..N are all there; choose the highest Car
        moderate BEV (earliest epoch on ties); copy that epoch's checkpoint (the path the log loaded, /storage
        read as /home/koyama/data) to DIR/start_best.pth; write DIR/start_epochs.tsv and DIR/start_best.txt.

Stdlib only (runs on the host or in the container).
"""
import argparse
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from item131_d2_epochs import parse_scored, summarize  # noqa: E402

_LOAD = re.compile(r'Loading parameters from checkpoint (\S+?checkpoint_epoch_(\d+)\.pth)')


def host_path(p):
    return '/home/koyama/data/' + p[len('/storage/'):] if p.startswith('/storage/') else p


def scored_epochs(text, n_epochs):
    """{epoch: block} for epochs 1..n_epochs, the later scoring winning; raises on a missing epoch."""
    by_epoch = {}
    for ep, blk in parse_scored(text):
        if ep is not None:
            by_epoch[ep] = blk
    missing = [e for e in range(1, n_epochs + 1) if e not in by_epoch]
    if missing:
        raise ValueError('epochs without a Car AP_R40 scoring: %s' % missing)
    return {e: by_epoch[e] for e in range(1, n_epochs + 1)}


def checkpoint_paths(text):
    """{epoch: host path} from the log's checkpoint loads (the last load of an epoch wins)."""
    return {int(m.group(2)): host_path(m.group(1)) for m in _LOAD.finditer(text)}


def pick(text, n_epochs):
    """(best epoch, summary, rows) with rows = [(epoch, bev_mod, 3d_mod)]."""
    blocks = scored_epochs(text, n_epochs)
    rows = [(e, blocks[e]['bev'][1], blocks[e]['3d'][1]) for e in sorted(blocks)]
    s = summarize(rows)
    return s['best_bev_epoch'], s, rows, blocks


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pick')
    p.add_argument('--log', required=True)
    p.add_argument('--epochs', type=int, required=True)
    p.add_argument('--out_dir', required=True)
    a = ap.parse_args(argv)

    text = open(a.log, errors='replace').read()
    if 'Traceback' in text:
        print('WARNING: a Traceback is in %s' % a.log)
    best, s, rows, blocks = pick(text, a.epochs)
    paths = checkpoint_paths(text)
    src = paths.get(best)
    if src is None or not os.path.exists(src):
        raise FileNotFoundError('epoch %d checkpoint not found (log path %r)' % (best, src))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, 'start_epochs.tsv'), 'w') as f:
        f.write('epoch\tbev_easy\tbev_mod\tbev_hard\t3d_easy\t3d_mod\t3d_hard\tbev05_mod\t3d05_mod\n')
        for e in sorted(blocks):
            b = blocks[e]
            f.write('%d\t%s\t%s\t%.4f\t%.4f\n' % (e, '\t'.join('%.4f' % v for v in b['bev']),
                                                  '\t'.join('%.4f' % v for v in b['3d']),
                                                  b['bev05'][1], b['3d05'][1]))
    dst = os.path.join(a.out_dir, 'start_best.pth')
    shutil.copyfile(src, dst)
    lines = ['best_epoch\t%d' % best, 'source\t%s' % src, 'copied_to\t%s' % dst]
    lines += ['%s\t%s' % (k, ('%.4f' % v) if isinstance(v, float) else v) for k, v in s.items()]
    open(os.path.join(a.out_dir, 'start_best.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
