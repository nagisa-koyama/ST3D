"""Does more than half of each factor's cost remain with the target sensor's normalization statistics on the second
network as well? (experiments_md 20261226_01 §2-§3, fixed before any value under AdaBN). Standard library only.

    python3 analysis/pcseg_seg_twin_adabn_read.py [--dir /home/koyama/data/pcseg/xtask/segonly_adabn_s666] --out X.json
One seed: the words give a direction, they do not settle a claim.
"""
import argparse
import json
import os

ROWS = {'R_gt': 'p1x-gt-segonly', 'a1': 'p1x-gt-a1-density-segonly', 'a2': 'p1x-gt-a2-intensity-segonly',
        'b0': 'p1x-gt-b0-identity-segonly', 'b1': 'p1x-gt-b1-lines-segonly', 'R_64': 'p1x-64-segonly',
        'a3': 'p1x-64-a3-cone-segonly', 'a4': 'p1x-64-a4-intensity-segonly'}
REF = {'a1': 'R_gt', 'a2': 'R_gt', 'b1': 'b0', 'a3': 'R_64', 'a4': 'R_64'}
DEVICE = {r: 1 if r in ('R_gt', 'a1', 'a2', 'b0', 'b1') else 0 for r in ROWS}
VALUES = {'mean': 'seg_cone/miou', 'Pedestrian': 'seg_cone/iou/pedestrian', 'Car': 'seg_cone/iou/car'}
SPUNET = {'a1': 0.84, 'a2': 0.80, 'b1': 0.92, 'a3': 1.05, 'a4': 0.55}       # 20261210_01 §8, three-seed means
IN_RUN = '/home/koyama/data/pcseg/xtask/joint_s666/reading_s666.json'
SAME, OWN = 0.05, 1.0                                  # procedure checks, IoU points
MOST, LEAST = 0.6, 0.4


def word(share):
    return ('more than half remains' if share >= MOST else 'less than half remains' if share <= LEAST
            else 'one seed cannot tell')


def terms(v):
    """v[row] = value -> {factor: reference - factor's row}."""
    return {f: v[r] - v[f] for f, r in REF.items()}


def load(folder, row, arm):
    with open(os.path.join(folder, row, arm, 'arm.json')) as f:
        info = json.load(f)
    want = {'arm': arm, 'cfg': ROWS[row], 'epoch': 115, 'subset': False, 'device': DEVICE[row]}
    bad = {k: info.get(k) for k in want if info.get(k) != want[k]}
    if bad or (info['adabn'] is not None) != (arm == 'target_adabn'):
        raise RuntimeError('%s/%s is another evaluation: %s' % (row, arm, bad))
    with open(os.path.join(folder, row, arm, 'metrics.json')) as f:
        m = json.load(f)
    return info, {k: 100 * m[n] for k, n in VALUES.items()}, m['seg_cone/points']


def read(folder, in_run):
    info, val, pts = {}, {'target': {}, 'target_adabn': {}}, {}
    for row in ROWS:
        for arm in val:
            i, val[arm][row], n = load(folder, row, arm)
            info.setdefault(row, {})[arm] = i
            pts.setdefault(DEVICE[row], set()).add(n)
    drift = {r: max(abs(val['target'][r][k] - in_run[r]['seg'][k]) for k in VALUES) for r in ROWS}
    own = {r: val['target_adabn'][r]['mean'] - val['target'][r]['mean'] for r in ('R_gt', 'R_64')}
    layers = {info[r]['target_adabn']['adabn']['layers'] for r in ROWS}
    frames = {info[r]['target_adabn']['adabn']['frames'] for r in ROWS}
    checks = {'drift_from_in_run': drift, 'adabn_on_own_sensor': own, 'layers': sorted(layers), 'frames': sorted(frames),
              'scored_points': {k: sorted(v) for k, v in pts.items()}}
    checks['passed'] = (max(drift.values()) <= SAME and max(map(abs, own.values())) <= OWN and len(layers) == 1
                        and frames == {1200} and all(len(v) == 1 for v in pts.values()))
    out = {'checks': checks, 'values': val,
           'gap': {r: info[r]['target_adabn']['adabn']['gap'] for r in ROWS}}
    if not checks['passed']:
        return out
    out['terms'] = {}
    for k in VALUES:
        t0, t1 = (terms({r: val[a][r][k] for r in ROWS}) for a in ('target', 'target_adabn'))
        out['terms'][k] = {f: {'as_trained': t0[f], 'adabn': t1[f], 'share': t1[f] / t0[f] if t0[f] >= 2 else None}
                           for f in REF}
    out['readings'] = {f: word(x['share']) if x['share'] is not None else 'no term as trained'
                       for f, x in out['terms']['mean'].items()}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', default='/home/koyama/data/pcseg/xtask/segonly_adabn_s666')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        raise SystemExit('%s exists' % a.out)
    with open(IN_RUN) as f:
        out = read(a.dir, json.load(f)['rows']['S'])
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('checks', json.dumps(out['checks']))
    if not out['checks']['passed']:
        raise SystemExit('a check failed: nothing is read')
    for r in ROWS:
        print('%-5s as trained %6.2f  AdaBN %6.2f' % (r, out['values']['target'][r]['mean'],
                                                      out['values']['target_adabn'][r]['mean']))
    for f in REF:
        x = out['terms']['mean'][f]
        print('%s as trained %+.2f AdaBN %+.2f share %s (SpUNet %.2f) -> %s' % (
            f, x['as_trained'], x['adabn'], '%.2f' % x['share'] if x['share'] is not None else '-', SPUNET[f],
            out['readings'][f]))
        for k in ('Pedestrian', 'Car'):
            y = out['terms'][k][f]
            print('     %-10s as trained %+.2f AdaBN %+.2f (listed)' % (k, y['as_trained'], y['adabn']))


if __name__ == '__main__':
    main()
