"""O_x (detection + shape-only occupancy) against D_x and J_x, per class (experiments_md episodes/20261211_03 §5, §8;
ANALYSIS of a finished row, reads labels).

    python3 analysis/pcseg_mtl_occ_read.py --job <O_x training job> --dir <O_x folder of pcseg_mtl_eval.py> \
        --base /home/koyama/data/pcseg/mtl/sides_s666.json --inrun_base /home/koyama/data/pcseg/mtl/rows_s666.json \
        --out <json>
O_x's folder is scored as pcseg_mtl_sides.py scores the four rows: rule A in PandarGT's 60 deg cone, both sensors on the
same objects. D_x and J_x are read from that script's output for the four rows (--base) and their late gradients from
pcseg_mtl_read.py's (--inrun_base). The target arm must repeat O_x's in-run evaluation within 0.05 BEV, as for the four
rows, or nothing is read.
CPU only, from <worktree>/tools.
"""
import argparse
import glob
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
from pcseg_mtl_read import BAR, CLASSES, late_cosine, run_dir  # noqa: E402
from pcseg_mtl_sides import GT, SAME, adabn_word, check_arm, effect_word, side_word  # noqa: E402

CFG = 'p64-gt-occ-xyz'
PULL = 0.5                   # O_x's late gradient ratio below this share of J_x's: "neither" is not read as no effect


def occ_reading(g_o, g_j):
    """20261211_03 §5: g_O = O_x - D_x, g_J = J_x - D_x, BEV AP of one class on the target. Rows in the table's order."""
    if g_o >= BAR and abs(g_j - g_o) < BAR:
        return 'shape alone gives what the point labels give'
    if g_o >= BAR and g_o - g_j >= BAR:
        return 'shape helps, and more than the point labels'
    if g_j >= BAR and g_j - g_o >= BAR:
        return 'the classes add what shape does not'
    if -BAR < g_o < BAR and -BAR < g_j < BAR:
        return 'neither'
    if g_o <= -BAR:
        return 'occupancy costs'
    return 'unclear'


def pull(late, aux):
    """Late gradient ratio of the second task to detection (means over epochs 58-115 of each norm)."""
    return late['grad/norm_' + aux] / late['grad/norm_det']


def readings(bev, ratio_o, ratio_j):
    """bev: row (det_xyz, joint_xyz, occ_xyz) -> arm -> class -> BEV AP."""
    d, j, o = bev['det_xyz'], bev['joint_xyz'], bev['occ_xyz']
    weak = ratio_o < PULL * ratio_j
    out = {'pull': {'occ': ratio_o, 'seg': ratio_j, 'below_half': weak}}
    for c in CLASSES:
        g_o = {a: o[a][c] - d[a][c] for a in ARMS}
        g_j = {a: j[a][c] - d[a][c] for a in ARMS}
        word = occ_reading(g_o['target'], g_j['target'])
        if word == 'neither' and weak:
            word = 'neither, and occupancy not tested at the pull of segmentation'
        out[c] = {'g_O': g_o, 'g_J': g_j, 'reading': word,
                  'sides': side_word(g_o['target'], g_o['source']),
                  'after_adabn': adabn_word(g_o['target'], g_o['target_adabn_cone']),
                  'sensor_gap': {'det': d['source'][c] - d['target'][c], 'occ': o['source'][c] - o['target'][c]}}
    out['adabn_effect'] = {c: {a: {'delta': o[a][c] - o['target'][c], 'word': effect_word(o[a][c] - o['target'][c])}
                               for a in ('target_adabn', 'target_adabn_cone')} for c in CLASSES}
    return out


def check_folder(path, src):
    """Every arm of O_x's folder: a full evaluation of the training run `src` (host path of its files/) at epoch 115."""
    infos = {arm: check_arm(path, arm) for arm in ARMS}
    for arm, info in infos.items():
        run = info['ckpt'].split('/ckpt/')[0].replace('/storage/', '/home/koyama/data/')
        if info['cfg'] != CFG or info['epoch'] != 115 or run != src:
            raise RuntimeError('%s/%s holds %s at %s from %s, not %s at 115 from %s' % (
                path, arm, info['cfg'], info['epoch'], run, CFG, src))
    if len({i['ckpt'] for i in infos.values()}) != 1:
        raise RuntimeError('%s: arms of different checkpoints' % path)
    return infos


def check_base(base):
    """The four rows' scores, read only if their own procedure check passed."""
    if 'readings' not in base or any(abs(x) > SAME for v in base['procedure'].values() for x in v.values()):
        raise RuntimeError('the four rows were not read: no base')
    return {r: {a: {c: base['rows'][r]['ap'][a][c][0] for c in CLASSES} for a in ARMS} for r in ('det_xyz', 'joint_xyz')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True)
    ap.add_argument('--dir', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--inrun_base', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    path = os.path.abspath(a.dir)
    src = run_dir(a.job)
    if sorted(os.path.basename(f)[:-5] for f in glob.glob(src + '/p64-gt-*.yaml')) != [CFG]:
        raise RuntimeError('job %s did not train %s' % (a.job, CFG))
    found = glob.glob(src + '/eval/epoch_*/result.pkl')
    summary = json.load(open(src + '/train_summary.json'))
    if len(found) != 1 or not found[0].endswith('epoch_115/result.pkl') or len(summary['epochs']) != 115:
        raise RuntimeError('%s is not a full row' % src)
    check_folder(path, src)
    bev = check_base(json.load(open(a.base)))
    late = late_cosine(summary['epochs'])
    late_j = json.load(open(a.inrun_base))['rows']['joint_xyz']['late_gradients']
    os.chdir(TOOLS)
    import pandaset_eval_protocols as P
    from kitti_eval_cpu import load_official_eval
    gts = {d: pickle.load(open(GT % d, 'rb')) for d in (0, 1)}
    official = load_official_eval()
    row = {'source': src, 'dir': path, 'job': a.job, 'late_gradients': late,
           'train_gpu_h': summary['train_s'] * summary['gpus'] / 3600,
           'occ_right': {k: v for k, v in summary['epochs'][-1].items() if k.startswith('occ_right')}, 'ap': {}}
    for arm in ARMS:
        dets = pickle.load(open(os.path.join(path, arm, 'result.pkl'), 'rb'))
        for name, dev in [(arm, 1)] + ([('source_own', 0)] if arm == 'source' else []):
            row['ap'][name] = {c: [float(x) for x in P.score(gts[dev], dets, True, 'rule_A', official, c)] for c in CLASSES}
            print('occ_xyz    %-18s' % name, '  '.join('%s %6.2f / %6.2f' % (c, *row['ap'][name][c]) for c in CLASSES),
                  flush=True)
    inrun = pickle.load(open(found[0], 'rb'))
    row['ap_inrun'] = {c: [float(x) for x in P.score(gts[1], inrun, True, 'rule_A', official, c)] for c in CLASSES}
    out = {'row': row, 'procedure': {c: row['ap']['target'][c][0] - row['ap_inrun'][c][0] for c in CLASSES}}
    print('target arm - in-run evaluation, BEV:', json.dumps(out['procedure']))
    print('late gradients:', json.dumps(late), ' GPU h %.1f' % row['train_gpu_h'])
    ok = all(abs(x) <= SAME for x in out['procedure'].values())
    if ok:
        bev['occ_xyz'] = {arm: {c: row['ap'][arm][c][0] for c in CLASSES} for arm in ARMS}
        out['readings'] = readings(bev, pull(late, 'occ'), pull(late_j, 'seg'))
        for k, v in out['readings'].items():
            print(k, json.dumps(v))
    json.dump(out, open(a.out, 'w'), indent=1)
    if not ok:
        raise SystemExit('the rescore does not reproduce the in-run evaluation: not read')


if __name__ == '__main__':
    main()
