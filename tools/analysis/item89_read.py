"""Item 89 (experiments_md 20261003_05 §5 item 89; paper session's request 2026-12-02: Fig. 1's gap line on every panel,
6 targets x Car / Pedestrian): the nuScenes source-only control's Car and Pedestrian AP on every target, each in its
oracle's protocol, and gap = oracle - control. ANALYSIS (target labels score only). CPU, from stored logs and predictions.

    python3 analysis/item89_read.py OUTDIR [GT_PKL SPIN_PKL]   # in the container with the /root/ST3D bind, from ST3D/tools

Controls (Car BEV / 3D at 0.7, Pedestrian BEV / 3D at 0.5; item 77's parser and rule-A scorer, unchanged):
  KITTI     25743 / 31818 / 32207 (seeds 666 / 667 / 668): item 77's rows (gated there), camera-FOV moderate.
  Waymo     25743: 27178's log (gate: Car BEV 2.2001 within 0.01); 31818 / 32207: item 84's unadapted logs
            (/home/koyama/data/item84/n2w_none_<job>.log), read only if item 84's own 25743 log reproduces 27178 within 0.05.
  Pandar64  25743: rule A on item 34's E1 result.pkl (31983; recorded 7.28).
  Lyft-64 / Lyft-40  25743: item 34's E2 log (31985; recorded 8.82 / 12.23).
  PandarGT  25743: rule A in the cone on item 89's own evaluation (GT_PKL, or argv); procedure check: the
            same job's rescore of 25743 on Pandar64 val reproduces the E1 result.pkl's rule-A Car BEV within 0.05.
Oracles: item 77's rows (O per target and seed; Waymo's O_1x6 27179 beside). Gap (Car BEV, Pedestrian BEV): oracle seed
666 - control seed 666, and the two-seed oracle mean - control seed 666 beside; the control's seed mean beside where more
than one control seed exists. Descriptive: no word, nothing selects a method.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item77_pedestrian as i77  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
LOGS = TOOLS / 'logs'
I77_ROWS = Path('/home/koyama/data/item77/item77_rows.json')
I84 = Path('/home/koyama/data/item84')
O = '/home/koyama/code/ST3D/output/da-ieee-access-analysis/'
XT = '20261202_item89'  # eval_checkpoint.sh extra_tag of scripts/_item89_eval_20261202.sh
GT_PKL = O + 'item89/centerpoint-item89-evalonly-nuscenes-oracle-on-pandargt/%s/eval/epoch_20/val/i89_gt_25743/result.pkl' % XT
SPIN_PKL = (O + 'factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-nuscenes-oracle-on-pandaset/%s/eval/epoch_20/val/'
            'i89_spin_25743/result.pkl' % XT)
E1_PKL = ('/home/koyama/code/ST3D/output/da-ieee-access-analysis/factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-'
          'nuscenes-oracle-on-pandaset/20261106_fs34/eval/epoch_20/val/fs34_ctl_25743/result.pkl')
TARGETS = ('KITTI', 'Waymo', 'Pandar64', 'Lyft-64', 'Lyft-40', 'PandarGT')
SEEDS = {25743: 666, 31818: 667, 32207: 668}
PC_TOL = 0.05


def logs_of(job):
    return sorted(str(p) for p in LOGS.glob('error_%d_*.txt' % job)) + sorted(str(p) for p in LOGS.glob('output_%d_*.txt' % job))


def log_entry(target, job, eval_job, recorded, result_dir_tail, epoch='20'):
    return dict(target=target, row='control %d' % job, seed=SEEDS[job], train_job=str(job), eval_job=str(eval_job),
                regime='as_scored', log_files=logs_of(eval_job), recorded_car_bev=recorded,
                eval_id=dict(epoch=epoch, result_dir=result_dir_tail))


def pkl_entry(target, recorded, pkl):
    return dict(target=target, row='control 25743', seed=666, train_job='25743', regime='rule_A', recorded_car_bev=recorded,
                result_pkl=pkl)


def one_log(path):
    """The single evaluation in an eval_checkpoint.sh log (item 84's per-checkpoint logs)."""
    if not Path(path).exists():
        return None
    ev = [e for e in i77.evaluations(i77.read_lines([str(path)])) if e['car']]
    return ev[-1] if len(ev) == 1 else None


def oracles(rows77):
    o = {}
    for r in rows77:
        if r.get('group') == 'oracle' and r.get('status') == 'ok' and r['key'] in ('O', 'O_1x6'):
            o.setdefault((r['target'], r['key']), {})[int(r['seed'])] = (r['car'], r['ped'])
    return o


def controls(cache, pandargt_pkl, spin_pkl):
    """{target: {seed: dict(car, ped, how)}}, problems."""
    rows77 = json.load(open(I77_ROWS))['rows']
    out, probs = {t: {} for t in TARGETS}, []
    for r in rows77:                                            # KITTI: item 77's gated rows
        if r['target'] == 'KITTI' and r['key'] == 'NK_ctrl':
            if r['status'] == 'ok':
                out['KITTI'][int(r['seed'])] = dict(car=r['car'], ped=r['ped'], how='item 77 row, eval %s' % r['eval_job'])
            else:
                probs.append('KITTI control s%s: item 77 status %s' % (r['seed'], r['status']))
    entries = [log_entry('Waymo', 25743, 27178, 2.2001, None),
               log_entry('Lyft-64', 25743, 31985, 8.82, None), log_entry('Lyft-40', 25743, 31985, 12.23, None),
               pkl_entry('Pandar64', 7.28, E1_PKL)]
    # E2 holds two evaluations of 25743 (Lyft-64, Lyft-40): pick each by its result directory's config name
    for e in entries:
        if e['target'] in ('Lyft-64', 'Lyft-40'):
            name = 'lyft64' if e['target'] == 'Lyft-64' else 'lyft40'
            evs = i77.evaluations(i77.read_lines(e['log_files']))
            hits = [x for x in evs if x['result_dir'] and 'nuscenes-oracle-on-%s/' % name in x['result_dir']]
            e['eval_id']['result_dir'] = hits[-1]['result_dir'] if len(hits) == 1 else None
            if len(hits) != 1:
                probs.append('%s control: %d evaluations of 25743 in 31985' % (e['target'], len(hits)))
                continue
        r = i77.read_entry(e, cache)
        if r['status'] != 'ok':
            probs.append('%s control s666: %s (car %s, recorded %s)' % (e['target'], r['status'], r.get('car'), e['recorded_car_bev']))
            continue
        out[e['target']][666] = dict(car=r['car'], ped=r['ped'], how=r.get('how'))
    # Waymo seeds 667 / 668 from item 84's unadapted logs, gated by item 84's own 25743 log against 27178
    w0 = one_log(I84 / 'n2w_none_25743.log')
    if w0 is None or 666 not in out['Waymo']:
        probs.append('Waymo seeds 667 / 668: item 84 not available (n2w_none_25743.log %s)' % ('missing' if w0 is None else 'present'))
    elif abs(w0['car'][0] - out['Waymo'][666]['car'][0]) > PC_TOL:
        probs.append('Waymo: item 84 25743 log %.4f against 27178 %.4f' % (w0['car'][0], out['Waymo'][666]['car'][0]))
    else:
        for job in (31818, 32207):
            e = one_log(I84 / ('n2w_none_%d.log' % job))
            if e is None:
                probs.append('Waymo control %d: item 84 log not available' % job)
            else:
                out['Waymo'][SEEDS[job]] = dict(car=e['car'], ped=e['ped'], how='item 84 n2w_none_%d.log' % job)
    # PandarGT: item 89's evaluation, after its procedure check on Pandar64 val
    if not (pandargt_pkl and Path(pandargt_pkl).exists() and spin_pkl and Path(spin_pkl).exists()):
        probs.append('PandarGT control: item 89 evaluation not available')
    else:
        ref = i77.rule_a(dict(target='Pandar64', result_pkl=E1_PKL), cache)['Car'][0]
        new = i77.rule_a(dict(target='Pandar64', result_pkl=spin_pkl), cache)['Car'][0]
        if abs(new - ref) > PC_TOL:
            probs.append('PandarGT procedure check: 25743 on Pandar64 val %.4f against E1 %.4f' % (new, ref))
        else:
            r = i77.rule_a(dict(target='PandarGT', result_pkl=pandargt_pkl), cache)
            out['PandarGT'][666] = dict(car=r['Car'], ped=r['Pedestrian'], how='item 89, rule A in the cone; check %.4f / %.4f'
                                        % (new, ref))
    return out, probs


def gaps(ctrl, orc):
    res = {}
    for t in TARGETS:
        o = orc.get((t, 'O'), {})
        c = ctrl.get(t, {})
        g = dict(control=c, oracle={s: v for s, v in o.items()})
        if 666 in c and 666 in o:
            for i, cls in ((0, 'car'), (1, 'ped')):
                ob = {s: v[i][0] for s, v in o.items() if v[i]}
                cb = c[666][cls][0] if c[666][cls] else None
                if cb is None or 666 not in ob:
                    continue
                g['gap_%s' % cls] = ob[666] - cb
                if len(ob) > 1:
                    g['gap_%s_oracle_mean' % cls] = sum(ob.values()) / len(ob) - cb
                if len(c) > 1:
                    g['control_%s_seed_mean' % cls] = sum(v[cls][0] for v in c.values()) / len(c)
        res[t] = g
    w = orc.get(('Waymo', 'O_1x6'), {})
    if w and 666 in ctrl.get('Waymo', {}):
        res['Waymo']['beside_O_1x6'] = {cls: w[666][i][0] - ctrl['Waymo'][666][cls][0] for i, cls in ((0, 'car'), (1, 'ped'))}
    return res


def report(res, probs):
    f2 = lambda v: '%.2f / %.2f' % tuple(v[:2]) if v else 'NA'  # noqa: E731
    L = ['item 89: nuScenes source-only control on every target, in its oracle\'s protocol; gap = oracle - control (BEV)']
    if probs:
        L.append('not read: ' + '; '.join(probs))
    for t in TARGETS:
        g = res[t]
        L.append('%s' % t)
        for s, v in sorted(g['control'].items()):
            L.append('  control s%d  Car %s   Ped %s   (%s)' % (s, f2(v['car']), f2(v['ped']), v['how']))
        for s, v in sorted(g['oracle'].items()):
            L.append('  oracle  s%d  Car %s   Ped %s' % (s, f2(v[0]), f2(v[1])))
        for cls, name in (('car', 'Car'), ('ped', 'Ped')):
            if 'gap_%s' % cls in g:
                extra = ''
                if 'gap_%s_oracle_mean' % cls in g:
                    extra += ', oracle two-seed mean - control s666 %.2f' % g['gap_%s_oracle_mean' % cls]
                if 'control_%s_seed_mean' % cls in g:
                    extra += ', control seed mean %.2f' % g['control_%s_seed_mean' % cls]
                L.append('  gap %s BEV: oracle s666 - control s666 = %.2f%s' % (name, g['gap_%s' % cls], extra))
        if 'beside_O_1x6' in g:
            L.append('  beside: O_1x6 27179 - control: Car %.2f, Ped %.2f' % (g['beside_O_1x6']['car'], g['beside_O_1x6']['ped']))
    return '\n'.join(L)


def main(argv):
    if len(argv) not in (2, 4):
        print(__doc__)
        return 2
    outdir = Path(argv[1]); outdir.mkdir(parents=True, exist_ok=True)
    gt = argv[2] if len(argv) == 4 else GT_PKL
    spin = argv[3] if len(argv) == 4 else SPIN_PKL
    sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
    import _init_path  # noqa: F401
    cache = {}
    ctrl, probs = controls(cache, gt, spin)
    res = gaps(ctrl, oracles(json.load(open(I77_ROWS))['rows']))
    (outdir / 'item89.json').write_text(json.dumps(dict(result=res, problems=probs), indent=1, default=str))
    text = report(res, probs)
    (outdir / 'item89_read.txt').write_text(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
