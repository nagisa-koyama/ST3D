"""Audit every accumulation row against the parity-depth rule as the manuscript states it (ANALYSIS, label-free).

User request 2026-12-20 ~02:30 JST: 「これまでの蓄積行についても同様に可視化とルールからの逸脱をチェックして欲しい」.

The rule (draft_en.tex app:rules, "Parity depth" and l. 577; supplement sec:s-rules, "Accumulation"):
  R1 depth per source platform = the smallest N at which every 5-m bin to 70 m reaches the target's points per frame
     (unlabelled target TRAIN clouds), capped at the largest N at which <= 10 % of 100 source frames exceed 150,000
     occupied voxels;
  R2 the detector takes at most 150,000 voxels in training;
  R3 sweeps aligned by ego motion, source objects by per-object motion compensation (all classes, source only);
  R4 the network takes x, y, z without a time channel;
  R5 every target is scored on single sweeps.
Each row is read from its OWN W&B config.yaml (the resolved config of that run) and wandb-metadata.json (its commit),
never from HEAD. The rule's depth comes from the stored V1 computation of 2026-10-17
(/home/koyama/data/depth_sensitivity_20261017/summary.json; 20261017_10 §3), which is the rule as written.

Run (master, reads small files only):
  singularity exec <sif> python3 analysis/accum_rule_audit.py --out /home/koyama/data/accum_rule_audit
"""
import argparse
import glob
import json
import os

import yaml

SUMMARY = '/home/koyama/data/depth_sensitivity_20261017/summary.json'
WANDB_DIRS = ['/home/koyama/data/wandb', '/home/koyama/code/ST3D/tools/wandb']
STATED_CAP = 150000

# (label, job, W&B id, pair key in summary.json or None, role)
ROWS = [
    ('N->K / N->W teacher, seed 666', 29354, 'dladrdz3', 'nuscenes', 'tab:main N->K teacher; N->W teacher; tab:prior'),
    ('N->K / N->W teacher, seed 667', 38469, '2ryzffgo', 'nuscenes', 'tab:main N->K teacher; N->W teacher; tab:prior'),
    ('N->K student, seed 666', 38624, 'lc2fy66o', 'nuscenes2kitti', 'tab:main N->K pseudo-labeling (item 105)'),
    ('N->K student, seed 667', 38627, 'gljflfql', 'nuscenes2kitti', 'tab:main N->K pseudo-labeling (item 105)'),
    ('N->W student, seed 666', 29511, 'emkcgj5y', 'nuscenes2waymo', 'tab:main N->W (A4 stage 3)'),
    ('N->W student, seed 667', 38759, 'm7k26nsq', 'nuscenes2waymo', 'tab:main N->W'),
    ('P_s->P_f, seed 666', 29327, 'otxal8b8', 'spin2flash', 'tab:main P_s->P_f'),
    ('P_s->P_f, seed 667', 29602, '78s0mgmi', 'spin2flash', 'tab:main P_s->P_f'),
    ('IA-SSD N->K R1, seed 666', 39920, '2yw27sxc', 'nuscenes2kitti', 'tab:iassd (item 123)'),
    ('IA-SSD N->K R2, seed 667', 39922, 'u5nmytn9', 'nuscenes2kitti', 'tab:iassd (item 123)'),
    ('LN N->K T_acc R3, seed 666', 39918, 'bjf9g1np', 'nuscenes2kitti', 'tab:lnstack (item 123)'),
    # superseded at 15 / 10 (kept for the record; replaced by the rows above)
    ('[superseded] N->K teacher 15/10, seed 666', 27468, 'o3l96a3p', 'nuscenes2kitti', 'replaced by 29354 (item 105)'),
    ('[superseded] IA-SSD A2 15/10, seed 666', 30427, 'wha2czbn', 'nuscenes2kitti', 'replaced by R1 (item 123)'),
    ('[superseded] IA-SSD A2 15/10, seed 667', 30515, 'wtfz4jnt', 'nuscenes2kitti', 'replaced by R2 (item 123)'),
    ('[superseded] LN T_acc 15/10, seed 666', 38154, '7wl5xsne', 'nuscenes2kitti', 'replaced by R3 (item 123)'),
]
PLATFORM = {'NUSCENES_N008': 'n008', 'NUSCENES_N015': 'n015'}


def run_dir(rid):
    for base in WANDB_DIRS:
        hits = sorted(glob.glob(os.path.join(base, 'run-*-%s' % rid)))
        if hits:
            return hits[-1]
    return None


def cfg_from_log(d):
    """Fallback when a run has no files/config.yaml: the resolved config that train.py prints (cfg.A.B: value)."""
    import ast
    logs = sorted(glob.glob(os.path.join(d, 'files', 'log_train_*.txt')))
    if not logs:
        return None
    root = {}
    for line in open(logs[0], errors='replace'):
        i = line.find('cfg.')
        if i < 0 or ': ' not in line[i:]:
            continue
        path, _, v = line[i + 4:].rstrip('\n').partition(': ')
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        node = root
        keys = path.split('.')
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                break
        else:
            node[keys[-1]] = v
    return root


def val(d, k):
    v = d.get(k)
    return v.get('value') if isinstance(v, dict) and 'value' in v else v


def processor(block, name):
    for p in (block.get('DATA_PROCESSOR') or []):
        if p.get('NAME') == name:
            return p
    return None


def source_blocks(dc):
    blocks = [(PLATFORM[k], dc[k]) for k in PLATFORM if isinstance(dc.get(k), dict)]
    return blocks or [('pandar64' if dc.get('DATASET') == 'PandasetDataset' else 'single', dc)]


def block_facts(b):
    vox = processor(b, 'transform_points_to_voxels')
    feat = b.get('POINT_FEATURE_ENCODING') or {}
    info = b.get('INFO_PATH') or {}
    return {
        'dataset': b.get('DATASET'),
        'max_sweeps': b.get('MAX_SWEEPS'),
        'lidar_device': b.get('LIDAR_DEVICE'),
        'motion_comp': b.get('GT_BOXES_MOTION_COMPENSATION'),
        'max_voxels_train': (vox or {}).get('MAX_NUMBER_OF_VOXELS', {}).get('train') if vox else None,
        'used_features': feat.get('used_feature_list'),
        'info_train': info.get('train'),
    }


def rule_depth(summary, pair, platform, cap_key=''):
    key = '%s/%s/V1%s' % (pair, platform, cap_key)
    c = summary.get(key)
    if c is None:
        return None
    n_star, n_cap = c.get('N_star'), c.get('N_cap')
    rule = n_cap if n_star is None else min(n_star, n_cap)
    return {'key': key, 'N_star': n_star, 'N_star20': c.get('N_star20'), 'N_cap': n_cap, 'rule': rule}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = json.load(open(SUMMARY))
    out, lines = [], []
    for label, job, rid, pair, role in ROWS:
        d = run_dir(rid)
        rec = {'label': label, 'job': job, 'wandb': rid, 'role': role, 'run_dir': d}
        if d is None:
            rec['error'] = 'no W&B run dir'
            out.append(rec)
            lines.append('%-44s %6d %s  NO RUN DIR' % (label, job, rid))
            continue
        cfg_p = os.path.join(d, 'files', 'config.yaml')
        if os.path.exists(cfg_p):
            cfg, rec['config_from'] = yaml.safe_load(open(cfg_p)), 'W&B config.yaml'
        else:
            cfg, rec['config_from'] = cfg_from_log(d), 'printed config in log_train'
        if not cfg:
            rec['error'] = 'no config'
            out.append(rec)
            lines.append('%-44s %6d %s  NO CONFIG' % (label, job, rid))
            continue
        meta_p = os.path.join(d, 'files', 'wandb-metadata.json')
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        rec['commit'] = (meta.get('git') or {}).get('commit', '')[:7]
        rec['model'] = (val(cfg, 'MODEL') or {}).get('NAME')
        dc, dt = val(cfg, 'DATA_CONFIGS') or val(cfg, 'DATA_CONFIG') or {}, val(cfg, 'DATA_CONFIG_TAR') or {}
        rec['source'] = {plat: block_facts(b) for plat, b in source_blocks(dc)}
        rec['target'] = block_facts(dt) if dt else None
        dev = []
        pairs = (['nuscenes2kitti', 'nuscenes2waymo'] if pair == 'nuscenes' else [pair])
        rec['rule'] = {}
        for plat, f in rec['source'].items():
            for p in pairs:
                caps = [('', 'config cap')] + ([('/cap150k', 'stated 150,000')] if p == 'spin2flash' else [])
                for ck, what in caps:
                    r = rule_depth(summary, p, plat, ck)
                    if r is None:
                        continue
                    rec['rule']['%s/%s %s' % (p, plat, what)] = r
                    if f['max_sweeps'] != r['rule']:
                        dev.append('R1 depth %s: trained %s, rule as written %s (%s; N* %s, N*_20 %s, N_cap %s)' % (
                            plat, f['max_sweeps'], r['rule'], what, r['N_star'], r['N_star20'], r['N_cap']))
            if f['max_voxels_train'] != STATED_CAP:
                dev.append('R2 voxel cap %s: %s in training, stated %s' % (plat, f['max_voxels_train'], STATED_CAP))
            if f['motion_comp'] is not True:
                dev.append('R3 per-object compensation %s: %s' % (plat, f['motion_comp']))
            if f['used_features'] and list(f['used_features']) != ['x', 'y', 'z']:
                dev.append('R4 features %s: %s' % (plat, f['used_features']))
            infos = ' '.join(f['info_train'] or [])
            if (f['max_sweeps'] or 1) > 10 and '200sweeps' not in infos:
                dev.append('sweep infos %s: MAX_SWEEPS %s with %s (fewer stored sweeps than asked)' % (
                    plat, f['max_sweeps'], infos))
        if rec['target'] and (rec['target']['max_sweeps'] or 1) != 1:
            dev.append('R5 target MAX_SWEEPS %s' % rec['target']['max_sweeps'])
        rec['deviations'] = dev
        out.append(rec)
        src = ', '.join('%s %s sw / %s vox / comp %s' % (p, f['max_sweeps'], f['max_voxels_train'], f['motion_comp'])
                        for p, f in rec['source'].items())
        lines.append('%-44s %6d %s %s %-11s %s%s' % (label, job, rid, rec['commit'], rec['model'], src,
                                                     '' if rec['config_from'].startswith('W&B') else '  [config from log]'))
        for x in dev:
            lines.append('      - ' + x)
    # the cap shares the supplement quotes (sec:s-rules): Boston 4 % at 22, 12 % at 24; Singapore 10 % at 17, 12 % at 18
    shares = {}
    for p in ('nuscenes2kitti', 'nuscenes2waymo'):
        for plat, ns in (('n008', (22, 24)), ('n015', (17, 18))):
            rows = {r['N']: r for r in summary['%s/%s/V1' % (p, plat)]['rows']}
            shares['%s/%s' % (p, plat)] = {n: round(rows[n]['cap_share'], 3) for n in ns if n in rows}
    for k, cs in (('spin2flash/pandar64/V1', 'config 250,000'), ('spin2flash/pandar64/V1/cap150k', '150,000')):
        rows = {r['N']: r for r in summary[k]['rows']}
        shares['%s (%s)' % (k, cs)] = {n: round(rows[n]['cap_share'], 3) for n in (2, 3, 4, 5, 6) if n in rows}
    lines.append('')
    lines.append('share of 100 source frames above the cap, by depth (the supplement quotes 4 % / 12 % at 22 / 24, '
                 '10 % / 12 % at 17 / 18):')
    for k, v in shares.items():
        lines.append('  %-50s %s' % (k, v))
    json.dump({'rows': out, 'cap_shares': shares}, open(os.path.join(a.out, 'accum_rule_audit.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'accum_rule_audit.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
