"""Item 89's check on the PandarGT control (experiments_md 20261003_05 §5 item 89). Its reading gave 25743 Car 0.04 BEV on
PandarGT in the cone (7.28 on Pandar64). Before that number is reported, this asks whether it is a pipeline fault.
ANALYSIS (target labels score only). CPU; a Slurm job from ST3D/tools inside the container with the /root/ST3D bind.

    python analysis/item89_pred_check.py

  1. CONFIG: the item 89 twin's resolved DATA_CONFIG_TAR against flash2flash's (the flash oracle's protocol) and
     spin2flash's (the P_s->P_f control 26389, which scores 72 on the same val in the cone). Differences are printed.
  2. PREDICTIONS, per result.pkl: names; Car boxes per frame at score >= 0.1 / 0.3, in the 60-deg cone and outside it;
     score quantiles; median box l, w, h and centre z; range of the in-cone boxes.
  3. CENTRES: rule A's in-cone Car GT (within 75 m, >= 1 point of the target sensor). Share with a predicted Car centre
     (score >= 0.1) within 2 m / 4 m in BEV; for the matched pairs the median |yaw difference| (mod pi) and the
     predicted / GT length and width.
Rows: 25743 on PandarGT (item 89), 25743 on Pandar64 (item 89's spin check, cone and 360), 26389 on PandarGT (item 84).
"""
import copy
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent)); sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: F401,E402
import pickle  # noqa: E402

import item89_read as i89  # noqa: E402

TWIN = 'cfgs/da-ieee-access-analysis/item89/centerpoint-item89-evalonly-nuscenes-oracle-on-pandargt.yaml'
REFS = {'flash2flash': 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml',
        'spin2flash': 'cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml'}
PF_26389 = ('/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-pandaset-spin2flash/20261202_item84/eval/epoch_115/'
            'val/i84_pf_none_26389/result.pkl')
ROWS = (('25743 on PandarGT, cone', i89.GT_PKL, 1, True), ('25743 on Pandar64, cone', i89.SPIN_PKL, 0, True),
        ('25743 on Pandar64, 360', i89.SPIN_PKL, 0, False), ('26389 on PandarGT, cone', PF_26389, 1, True))


def flat(d, p=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p + k + '.'))
        else:
            out[p + k] = v
    return out


def config_check():
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    import contextlib
    import io
    def tar(path):
        c = EasyDict()
        with contextlib.redirect_stdout(io.StringIO()):
            cfg_from_yaml_file(path, c)
        t = flat(copy.deepcopy(c.DATA_CONFIG_TAR)); t.pop('_BASE_CONFIG_', None)
        return t
    a = tar(TWIN)
    print('== 1. DATA_CONFIG_TAR of the item 89 twin against the flash rows')
    for name, path in REFS.items():
        b = tar(path)
        diff = sorted(k for k in set(a) | set(b) if a.get(k, '<absent>') != b.get(k, '<absent>'))
        print('  against %s: %s' % (name, 'identical' if not diff else '%d key(s) differ' % len(diff)))
        for k in diff:
            print('    %s: twin %r, %s %r' % (k, a.get(k, '<absent>'), name, b.get(k, '<absent>')))


def car_mask(names):
    return np.array([i89_map(n) == 'Car' for n in names], bool)


def i89_map(n):
    import pandaset_eval_protocols as pep
    return pep.MAP.get(n, n)


def describe(label, pkl, device, cone, gt):
    from pcdet.datasets.pandaset.pandaset_dataset import fov_mask
    import pandaset_eval_protocols as pep
    dets = pickle.load(open(pkl, 'rb'))
    names = sorted({str(n) for d in dets for n in d['name']})
    print('\n== %s: %d frames; predicted names %s' % (label, len(dets), names))
    cnt = {(t, c): [] for t in (0.1, 0.3) for c in ('in', 'out')}
    sc, lwh, z, rng = [], [], [], []
    hit2 = hit4 = n_gt = 0
    yaw, rl, rw = [], [], []
    for f, d in zip(gt, dets):
        assert d['frame_id'] == f['frame_idx']
        m = car_mask(d['name']); b, s = d['boxes_lidar'][m], d['score'][m]
        inc = fov_mask(b, 60.0, 0.0) if (cone and len(b)) else np.ones(len(b), bool)
        for t in (0.1, 0.3):
            cnt[(t, 'in')].append(int(((s >= t) & inc).sum())); cnt[(t, 'out')].append(int(((s >= t) & ~inc).sum()))
        k = (s >= 0.1) & inc
        sc.append(s[inc]); lwh.append(b[k, 3:6]); z.append(b[k, 2]); rng.append(np.hypot(b[k, 0], b[k, 1]))
        g = f['gt_boxes'][(f['gt_names'] == 'Car')]
        n = f['n_pts'][(f['gt_names'] == 'Car')]
        keep = (np.hypot(g[:, 0], g[:, 1]) <= pep.RADIUS) & (n >= 1) if len(g) else np.zeros(0, bool)
        g = g[keep]
        if cone and len(g):
            g = g[fov_mask(g, 60.0, 0.0)]
        n_gt += len(g)
        p = b[k]
        if len(g) and len(p):
            dist = np.hypot(g[:, None, 0] - p[None, :, 0], g[:, None, 1] - p[None, :, 1])
            j = dist.argmin(1); dm = dist.min(1)
            hit2 += int((dm <= 2).sum()); hit4 += int((dm <= 4).sum())
            mm = dm <= 2
            dy = np.abs((p[j[mm], 6] - g[mm, 6] + np.pi / 2) % np.pi - np.pi / 2)
            yaw.append(dy); rl.append(p[j[mm], 3] / g[mm, 3]); rw.append(p[j[mm], 4] / g[mm, 4])
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)  # noqa: E731
    for t in (0.1, 0.3):
        print('  Car boxes per frame, score >= %.1f: %s %.2f%s' % (
            t, 'in the cone' if cone else '360', np.mean(cnt[(t, 'in')]),
            ('   outside the cone %.2f' % np.mean(cnt[(t, 'out')])) if cone else ''))
    s = cat(sc)
    if len(s):
        print('  Car scores (%s): n %d, quantiles 50/90/99/max %.3f / %.3f / %.3f / %.3f' % (
            'in the cone' if cone else '360', len(s), *np.quantile(s, [0.5, 0.9, 0.99, 1.0])))
    L = np.concatenate(lwh) if lwh and sum(len(x) for x in lwh) else np.zeros((0, 3))
    if len(L):
        print('  score >= 0.1: median l, w, h %.2f, %.2f, %.2f; median centre z %.2f; range median %.1f m (max %.1f)' % (
            *np.median(L, 0), np.median(cat(z)), np.median(cat(rng)), cat(rng).max()))
    print('  rule A Car GT %s: %d; a predicted Car centre within 2 m: %.1f%%, within 4 m: %.1f%%' % (
        'in the cone' if cone else '360', n_gt, 100 * hit2 / max(n_gt, 1), 100 * hit4 / max(n_gt, 1)))
    y = cat(yaw)
    if len(y):
        print('  matched within 2 m (%d): median |yaw diff| %.1f deg (share > 45 deg %.1f%%); pred / GT length %.2f, width %.2f'
              % (len(y), np.degrees(np.median(y)), 100 * (y > np.pi / 4).mean(), np.median(cat(rl)), np.median(cat(rw))))


def main():
    import os
    os.chdir(TOOLS)
    import pandaset_eval_protocols as pep
    config_check()
    gts = {dev: pep.gt_with_counts(dev) for dev in (0, 1)}
    for label, pkl, dev, cone in ROWS:
        describe(label, pkl, dev, cone, gts[dev])
    return 0


if __name__ == '__main__':
    sys.exit(main())
