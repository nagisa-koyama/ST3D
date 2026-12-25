"""The declared readings of experiments_md episodes/20261210_01 parts A and C: the intensity gain and the S3 terms as
trained and under AdaBN, per seed, in points of cone mIoU over the 16 declared classes (pcseg_s3_readings.cone16).

    python3 analysis/pcseg_adabn_readings.py --write_list <list.tsv>    the 39 checkpoints to score (part C)
    python3 analysis/pcseg_adabn_readings.py --out <json>               the readings; a missing score is reported missing
CPU only, from <worktree>/tools. ANALYSIS, except the source-only rows and their AdaBN / mapped versions.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pcseg_s3_readings as S3  # noqa: E402

ROOT = S3.ROOT
SEEDS = S3.SEEDS
# model -> the vals it is scored on ('gt' PandarGT, '64' Pandar64)
MODELS = {'o64': ('gt', '64'), 'ogt': ('gt', '64'), 'a1': ('gt',), 'a2': ('gt', '64'), 'a3': ('64',), 'a4': ('gt', '64'),
          'b0': ('gt',), 'b1': ('gt',), 'v1': ('gt',), 'b0d': ('gt',)}
TERMS = {'a1 density': ('ogt', 'a1', 'gt'), 'a2 intensity': ('ogt', 'a2', 'gt'), 'b1 lines': ('b0', 'b1', 'gt'),
         'v1 viewpoint': ('b0', 'v1', 'gt'), 'a3 cone': ('o64', 'a3', '64'), 'a4 intensity': ('o64', 'a4', '64'),
         # the two parts of 'b1 lines' (20261226_02): density inside the render, and the scan pattern at one density
         'b0d density in render': ('b0', 'b0d', 'gt'), 'b1 at one density': ('b0d', 'b1', 'gt')}
OWN_CHECK = 1.0


def trained_dir(model, seed, val):
    if model in ('o64', 'ogt'):
        return S3.cross_dir(seed, model[1:], val)
    if model in ('x64', 'xgt'):
        return os.path.join(ROOT, 'xyz_%s_s%d' % (model[1:], seed), S3.VAL[val] + '-xyz')
    return S3.arm_dir(model, seed, S3.VAL[val])


def adabn_dir(model, seed, val):
    xyz = '-xyz' if model in ('x64', 'xgt') else ''
    return os.path.join(ROOT, 'adabn_%s_s%d' % (model, seed), S3.VAL[val] + xyz)


def write_list(path):
    rows = []
    for m, vals in MODELS.items():
        for s in SEEDS:
            for v in vals:
                t = S3.load_test_seg(trained_dir(m, s, v))
                if t is None:
                    raise FileNotFoundError(trained_dir(m, s, v))
                if not os.path.isfile(t['ckpt']):
                    raise FileNotFoundError(t['ckpt'])
                rows.append('\t'.join([t['ckpt'], 'cfgs/pcseg/%s.yaml' % S3.VAL[v], adabn_dir(m, s, v)]))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    open(path, 'w').write('\n'.join(rows) + '\n')
    print('%d scorings of %d checkpoints -> %s' % (len(rows), len({r.split('\t')[0] for r in rows}), path))


def delta(scores, a, b):
    """Seed-paired scores[a] - scores[b] in points."""
    none = [None] * len(SEEDS)
    return S3.summary([S3.diff(x, y) for x, y in zip(scores.get(a, none), scores.get(b, none))])


def gains(scores, raw, mapped, val):
    t, a = 'as_trained', 'adabn'
    return {'map': delta(scores, (t, mapped, val), (t, raw, val)), 'adabn': delta(scores, (a, raw, val), (t, raw, val)),
            'map_after_adabn': delta(scores, (a, mapped, val), (a, raw, val)),
            'adabn_after_map': delta(scores, (a, mapped, val), (t, mapped, val)),
            'both': delta(scores, (a, mapped, val), (t, raw, val))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write_list')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.write_list:
        return write_list(a.write_list)
    names = S3.class_names('cfgs/pcseg/spunet-pandasetgt.yaml')
    scores, per_class, gap = {}, {}, {}
    for m, vals in {**MODELS, 'x64': ('gt', '64'), 'xgt': ('gt', '64')}.items():
        for v in vals:
            for how, where in (('as_trained', trained_dir), ('adabn', adabn_dir)):
                got = [S3.load_test_seg(where(m, s, v)) for s in SEEDS]
                scores[(how, m, v)] = [None if t is None else S3.cone16(t['cone'], names) for t in got]
                per_class['%s/%s/%s' % (how, m, v)] = [None if t is None else S3.per_class(t['cone'], names) for t in got]
                if how == 'adabn':
                    for s, t in zip(SEEDS, got):
                        if t is not None:
                            d = json.load(open(os.path.join(t['dir'], 'shard_000_of_001.json')))['adabn']
                            gap['%s/%s/s%d' % (m, v, s)] = {k: d[k] for k in ('frames', 'mean_shift', 'abs_log_sd_ratio')}
    own = {m: delta(scores, ('adabn', m, v), ('as_trained', m, v)) for m, v in (('o64', '64'), ('ogt', 'gt'))}
    done = [x for o in own.values() for x in o['values'] if x is not None]
    out = {'scores': {'/'.join(k): v for k, v in scores.items()},
           'own_sensor_check': {'delta': own, 'limit': OWN_CHECK,
                                'pass': len(done) == 6 and all(abs(x) <= OWN_CHECK for x in done)},
           'gains': {'64_to_gt': gains(scores, 'o64', 'a4', 'gt'), 'gt_to_64': gains(scores, 'ogt', 'a2', '64')},
           'terms': {n: {h: delta(scores, (h, x, v), (h, y, v)) for h in ('as_trained', 'adabn')}
                     for n, (x, y, v) in TERMS.items()},
           'bn_gap': gap, 'per_class': per_class}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    for k, v in scores.items():
        print('%-12s %-4s on %-3s %s' % (k + ([None if x is None else round(100 * x, 2) for x in v],)))
    print(json.dumps({k: out[k] for k in ('own_sensor_check', 'gains', 'terms')}, indent=1))


if __name__ == '__main__':
    main()
