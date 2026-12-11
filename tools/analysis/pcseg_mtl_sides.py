"""Joint training's gain on the source, on the target and under AdaBN, per class (experiments_md episodes/20261211_01 §7;
ANALYSIS, reads labels). Input: the folders of analysis/pcseg_mtl_eval.py, one per row.

    python3 analysis/pcseg_mtl_sides.py --row det_xyz <dir> --row det_map <dir> --row joint_xyz <dir> --row joint_map <dir> \
        --inrun <rows_s666.json of pcseg_mtl_read.py> --out <json>              # the four rows and the declared readings
    python3 analysis/pcseg_mtl_sides.py --dir <label> <dir> [...] --out <json>  # AP only
Every AP is rule A in PandarGT's 60 deg cone. BOTH sensors are scored on the SAME objects, those with at least one
PandarGT point, so source AP - target AP is the sensor's doing alone; the source on its own objects is listed beside.
CPU only, from <worktree>/tools.
"""
import argparse
import json
import os
import pickle
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
import _init_path  # noqa: F401,E402

from pcseg_mtl_eval import ARMS  # noqa: E402
from pcseg_mtl_read import BAR, CLASSES, ROWS, check_config  # noqa: E402

GT = '/home/koyama/code/ST3D/output/analysis/pandaset_val_gt_points_dev%d.pkl'
SAME = 0.05                  # AP; a rescore on the same GPU generation


def side_word(target, source):
    """Joint training's gain on the target against its gain on the source, one class and one input."""
    if target <= -BAR:
        return 'costs on the target'
    if target < BAR:
        if source < BAR:
            return 'no gain'
        return 'source only' if source - target >= BAR else 'unclear'
    if target - source >= BAR:
        return 'larger on the target: the sensor gap shrinks'
    return 'smaller on the target than on the source' if source - target >= BAR else 'the same on both sensors'


def adabn_word(plain, adapted):
    """Joint training's gain on the target, before and after AdaBN of both models."""
    if abs(plain - adapted) < BAR and (plain >= BAR) != (adapted >= BAR):
        return 'unclear'
    return {(True, True): 'stays after AdaBN', (True, False): 'gone after AdaBN',
            (False, True): 'only after AdaBN', (False, False): 'no gain either way'}[plain >= BAR, adapted >= BAR]


def effect_word(x):
    return 'helps' if x >= BAR else 'costs' if x <= -BAR else 'no sign'


def readings(bev):
    """bev: row -> arm -> class -> BEV AP."""
    out = {}
    for inp in ('xyz', 'map'):
        d, j = bev['det_' + inp], bev['joint_' + inp]
        for c in CLASSES:
            g = {a: j[a][c] - d[a][c] for a in ARMS}
            out['%s %s' % (inp, c)] = {
                'gain': g, 'sides': side_word(g['target'], g['source']),
                'after_adabn': adabn_word(g['target'], g['target_adabn_cone']),
                'sensor_gap': {'det': d['source'][c] - d['target'][c], 'joint': j['source'][c] - j['target'][c]}}
    out['adabn_effect'] = {r: {c: {a: {'delta': bev[r][a][c] - bev[r]['target'][c],
                                       'word': effect_word(bev[r][a][c] - bev[r]['target'][c])}
                                   for a in ('target_adabn', 'target_adabn_cone')} for c in CLASSES} for r in ROWS}
    return out


def check_arm(path, arm, row=None):
    info = json.load(open(os.path.join(path, arm, 'arm.json')))
    if info['arm'] != arm or info['device'] != (0 if arm == 'source' else 1) or info['subset']:
        raise RuntimeError('%s/%s is not a full %s evaluation: %s' % (path, arm, arm, info))
    if (info['adabn'] is not None) != ('adabn' in arm) or (info['adabn'] and info['adabn']['cone'] != arm.endswith('cone')):
        raise RuntimeError('%s/%s: statistics %s' % (path, arm, info['adabn']))
    if row is not None:
        if info['cfg'] != ROWS[row] or info['epoch'] != 115:
            raise RuntimeError('row %s is %s at epoch 115, %s holds %s at %s' % (row, ROWS[row], path, info['cfg'],
                                                                               info['epoch']))
        check_config(row, info['ckpt'].split('/ckpt/')[0].replace('/storage/', '/home/koyama/data/'))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', nargs=2, action='append', default=[], metavar=('ROW', 'DIR'))
    ap.add_argument('--dir', nargs=2, action='append', default=[], metavar=('LABEL', 'DIR'))
    ap.add_argument('--inrun', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if bool(a.row) == bool(a.dir) or (a.row and (sorted(r for r, _ in a.row) != sorted(ROWS) or not a.inrun)):
        raise SystemExit('give --dir, or --inrun and --row for each of %s' % ', '.join(ROWS))
    items = [(r, os.path.abspath(d)) for r, d in a.row or a.dir]
    infos = {r: {arm: check_arm(d, arm, r if a.row else None) for arm in ARMS} for r, d in items}
    if len({i['target']['ckpt'] for i in infos.values()}) != len(items) or \
            any(len({i[arm]['ckpt'] for arm in ARMS}) != 1 for i in infos.values()):
        raise RuntimeError('checkpoints are mixed up: %s' % infos)
    os.chdir(TOOLS)
    import pandaset_eval_protocols as P
    from kitti_eval_cpu import load_official_eval
    gts = {d: pickle.load(open(GT % d, 'rb')) for d in (0, 1)}
    official = load_official_eval()
    out = {'rows': {}}
    for r, path in items:
        row = {'dir': path, 'ckpt': infos[r]['target']['ckpt'], 'ap': {}, 'seg': {}, 'adabn': {}}
        for arm in ARMS:
            dets = pickle.load(open(os.path.join(path, arm, 'result.pkl'), 'rb'))
            m = json.load(open(os.path.join(path, arm, 'metrics.json')))
            row['seg'][arm] = {k: v for k, v in m.items() if k.startswith('seg_')}
            row['adabn'][arm] = infos[r][arm]['adabn']
            for name, dev in [(arm, 1)] + ([('source_own', 0)] if arm == 'source' else []):
                row['ap'][name] = {c: [float(x) for x in P.score(gts[dev], dets, True, 'rule_A', official, c)]
                                   for c in CLASSES}
                print('%-10s %-18s' % (r, name), '  '.join('%s %6.2f / %6.2f' % (c, *row['ap'][name][c]) for c in CLASSES),
                      ' mIoU %.4f' % m['seg_cone/miou'] if 'seg_cone/miou' in m else '', flush=True)
        out['rows'][r] = row
    ok = True
    if a.row:
        inrun = json.load(open(a.inrun))['rows']
        out['procedure'] = {r: {c: out['rows'][r]['ap']['target'][c][0] - inrun[r]['ap'][c][0] for c in CLASSES}
                            for r in ROWS}
        ok = all(abs(x) <= SAME for v in out['procedure'].values() for x in v.values())
        print('target arm - in-run evaluation, BEV:', json.dumps(out['procedure']))
        if ok:
            out['readings'] = readings({r: {arm: {c: out['rows'][r]['ap'][arm][c][0] for c in CLASSES} for arm in ARMS}
                                        for r in ROWS})
            for k, v in out['readings'].items():
                print(k, json.dumps(v))
    json.dump(out, open(a.out, 'w'), indent=1)
    if not ok:
        raise SystemExit('the rescore does not reproduce the in-run evaluation: not read')


if __name__ == '__main__':
    main()
